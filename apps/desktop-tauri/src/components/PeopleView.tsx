import { useCallback, useEffect, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  Eye,
  Heart,
  Lock,
  Pencil,
  Plus,
  RefreshCw,
  Search,
  ShieldAlert,
  ShieldCheck,
  Tag,
  Trash2,
  Unlink,
  User,
  UserCheck,
  UserPlus,
  Users,
  X,
} from "lucide-react";
import { coreApi } from "../api";
import { ConfirmDialog } from "./ConfirmDialog";
import { SpeakerBadge } from "./SpeakerBadge";
import type { PersonItem, RelationshipOption, SpeakerView } from "../types";

interface Props {
  speaker?: SpeakerView | null;
  onConfirmOwner?: () => void;
  confirmingOwner?: boolean;
  memoryRevision?: number;
}

interface PersonFormState {
  mode: "create" | "edit";
  personId?: string;
  isOwner?: boolean;
  hasProfile?: boolean;
  canonical_name: string;
  preferred_reference: string;
  aliasesText: string;
  relationship_to_user: string;
  relationship_status: string;
  disambiguator: string;
  factsText: string;
  memory_enabled: boolean;
  allow_self_delete: boolean;
  is_active: boolean;
}

const DEFAULT_REL_OPTIONS: RelationshipOption[] = [
  { value: "partner", label: "Pasangan / Pacar" },
  { value: "ex_partner", label: "Mantan Pasangan" },
  { value: "mother", label: "Ibu" },
  { value: "father", label: "Ayah" },
  { value: "parent", label: "Orang Tua" },
  { value: "sibling", label: "Saudara" },
  { value: "family", label: "Keluarga" },
  { value: "best_friend", label: "Sahabat" },
  { value: "friend", label: "Teman" },
  { value: "classmate", label: "Teman Kampus / Kuliah" },
  { value: "colleague", label: "Rekan Kerja" },
  { value: "lecturer", label: "Dosen" },
  { value: "mentor", label: "Mentor" },
  { value: "acquaintance", label: "Kenalan" },
  { value: "other", label: "Lainnya" },
];

export function PeopleView({ speaker = null, onConfirmOwner, confirmingOwner = false, memoryRevision = 0 }: Props) {
  const [people, setPeople] = useState<PersonItem[]>([]);
  const [relOptions, setRelOptions] = useState<RelationshipOption[]>(DEFAULT_REL_OPTIONS);
  const [restricted, setRestricted] = useState(false);
  const [restrictedReason, setRestrictedReason] = useState<string | null>(null);
  const [viewSpeaker, setViewSpeaker] = useState<SpeakerView | null>(speaker);
  const [search, setSearch] = useState("");
  const [loading, setLoading] = useState(false);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [formModal, setFormModal] = useState<PersonFormState | null>(null);
  const [detailPerson, setDetailPerson] = useState<PersonItem | null>(null);
  const [aliasDrafts, setAliasDrafts] = useState<Record<string, string>>({});
  const [confirmModal, setConfirmModal] = useState<{
    title: string;
    description: string;
    confirmLabel: string;
    danger: boolean;
    onConfirm: () => Promise<void>;
  } | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await coreApi.listPeople();
      setRestricted(Boolean(res.restricted));
      setRestrictedReason(res.reason ?? null);
      if (res.speaker) setViewSpeaker(res.speaker);
      setPeople(res.people ?? []);
      if (res.relationship_options?.length) {
        setRelOptions(res.relationship_options);
      }
    } catch (err) {
      setError(String(err));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load, speaker?.active_profile_id, speaker?.can_administer, memoryRevision]);

  const activeSpeaker = viewSpeaker ?? speaker;

  const openCreateModal = () => {
    setFormModal({
      mode: "create",
      canonical_name: "",
      preferred_reference: "",
      aliasesText: "",
      relationship_to_user: "friend",
      relationship_status: "active",
      disambiguator: "",
      factsText: "",
      memory_enabled: true,
      allow_self_delete: true,
      is_active: true,
    });
  };

  const openEditModal = (p: PersonItem) => {
    setFormModal({
      mode: "edit",
      personId: p.person_id,
      isOwner: p.is_owner,
      hasProfile: Boolean(p.profile_id),
      canonical_name: p.canonical_name,
      preferred_reference: p.preferred_reference ?? "",
      aliasesText: p.aliases.join(", "),
      relationship_to_user: p.relationship_to_user && p.relationship_to_user !== "owner" ? p.relationship_to_user : "acquaintance",
      relationship_status: p.relationship_status || "active",
      disambiguator: p.disambiguator ?? "",
      factsText: p.facts.map((f) => f.text || (f.fact_key ? `${f.fact_key}: ${f.fact_value ?? ""}` : "")).filter(Boolean).join("\n"),
      memory_enabled: p.memory_enabled ?? true,
      allow_self_delete: p.allow_self_delete ?? true,
      is_active: p.is_active ?? true,
    });
  };

  const handleSaveForm = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!formModal || busy) return;
    if (!formModal.canonical_name.trim()) {
      setError("Nama utama wajib diisi.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const aliases = formModal.aliasesText
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);
      const facts = formModal.factsText
        .split("\n")
        .map((s) => s.trim())
        .filter(Boolean);

      if (formModal.mode === "create") {
        await coreApi.createPerson({
          canonical_name: formModal.canonical_name.trim(),
          preferred_reference: formModal.preferred_reference.trim() || undefined,
          aliases,
          relationship_to_user: formModal.relationship_to_user,
          relationship_status: formModal.relationship_status,
          disambiguator: formModal.disambiguator.trim() || undefined,
          facts,
        });
        setNotice(`Profil "${formModal.canonical_name.trim()}" berhasil ditambahkan.`);
      } else if (formModal.personId) {
        await coreApi.updatePerson(formModal.personId, {
          canonical_name: formModal.canonical_name.trim(),
          preferred_reference: formModal.preferred_reference.trim(),
          aliases: formModal.isOwner ? undefined : aliases,
          relationship_to_user: formModal.isOwner ? undefined : formModal.relationship_to_user,
          relationship_status: formModal.isOwner ? undefined : formModal.relationship_status,
          disambiguator: formModal.isOwner ? undefined : formModal.disambiguator.trim(),
          facts: formModal.isOwner ? undefined : facts,
          ...(formModal.hasProfile && !formModal.isOwner
            ? {
                memory_enabled: formModal.memory_enabled,
                allow_self_delete: formModal.allow_self_delete,
                is_active: formModal.is_active,
              }
            : {}),
        });
        setNotice(`Profil "${formModal.canonical_name.trim()}" diperbarui.`);
      }
      setFormModal(null);
      await load();
      if (detailPerson && formModal.personId && detailPerson.person_id === formModal.personId) {
        const refreshed = await coreApi.getPersonDetail(formModal.personId);
        setDetailPerson(refreshed.person);
      }
    } catch (err) {
      setError(String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleOpenDetail = async (p: PersonItem) => {
    setError(null);
    try {
      const res = await coreApi.getPersonDetail(p.person_id);
      setDetailPerson(res.person);
    } catch (err) {
      setError(String(err));
    }
  };

  const handleAddAlias = async (p: PersonItem) => {
    const val = (aliasDrafts[p.person_id] || "").trim();
    if (!val || busy) return;
    setBusy(true);
    setError(null);
    try {
      await coreApi.addPersonAlias(p.person_id, val, false);
      setAliasDrafts((prev) => ({ ...prev, [p.person_id]: "" }));
      setNotice(`Alias "${val}" ditambahkan untuk ${p.canonical_name}.`);
      await load();
    } catch (err) {
      setError(String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleRemoveAlias = (p: PersonItem, alias: string) => {
    setConfirmModal({
      title: "Hapus Alias",
      description: `Hapus alias "${alias}" dari profil ${p.canonical_name}?`,
      confirmLabel: "Hapus Alias",
      danger: true,
      onConfirm: async () => {
        await coreApi.removePersonAlias(p.person_id, alias);
        setNotice(`Alias "${alias}" dihapus.`);
        await load();
      },
    });
  };

  const handleConfirmRelationship = async (p: PersonItem, relationship: string) => {
    setBusy(true);
    setError(null);
    try {
      await coreApi.confirmPerson(p.person_id, {
        action: "confirm",
        relationship_to_user: relationship,
      });
      setNotice(`Hubungan dengan ${p.canonical_name} dikonfirmasi oleh pemilik.`);
      await load();
    } catch (err) {
      setError(String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleSeparateIdentity = (p: PersonItem) => {
    setConfirmModal({
      title: "Pisahkan Identitas Pembicara",
      description: `Nyatakan bahwa pengunjung "${p.display_name}" BUKAN orang "${p.canonical_name}" dari catatanmu? Keduanya akan dipisahkan agar tidak saling tertukar.`,
      confirmLabel: "Pisahkan",
      danger: false,
      onConfirm: async () => {
        await coreApi.confirmPerson(p.person_id, { action: "separate" });
        setNotice(`Identitas "${p.display_name}" berhasil dipisahkan.`);
        await load();
      },
    });
  };

  const handleDeletePerson = (p: PersonItem) => {
    setConfirmModal({
      title: `Hapus "${p.canonical_name}"?`,
      description:
        "Profil orang ini, relasi, dan ruang memori pembicaranya (jika ada) akan dihapus dari database lokal. Tindakan ini tidak dapat dibatalkan.",
      confirmLabel: "Hapus Permanen",
      danger: true,
      onConfirm: async () => {
        await coreApi.deletePerson(p.person_id, "delete");
        setNotice(`"${p.canonical_name}" telah dihapus dari daftar orang.`);
        if (detailPerson?.person_id === p.person_id) setDetailPerson(null);
        await load();
      },
    });
  };

  const handleEraseSpeakerData = (p: PersonItem) => {
    setConfirmModal({
      title: `Kosongkan Memori ${p.display_name}?`,
      description: `Semua memori yang disimpan khusus dari obrolan ${p.display_name} akan dihapus, sementara profil dasarnya tetap ada.`,
      confirmLabel: "Kosongkan Memori",
      danger: true,
      onConfirm: async () => {
        await coreApi.deletePerson(p.person_id, "erase_data");
        setNotice(`Memori pembicara ${p.display_name} telah dikosongkan.`);
        await load();
      },
    });
  };

  const filtered = people.filter((p) => {
    const q = search.trim().toLowerCase();
    if (!q) return true;
    return (
      p.canonical_name.toLowerCase().includes(q) ||
      (p.preferred_reference ?? "").toLowerCase().includes(q) ||
      p.aliases.some((a) => a.toLowerCase().includes(q)) ||
      (p.relationship_label ?? "").toLowerCase().includes(q)
    );
  });

  const verificationBadgeClass = (status: string) => {
    if (status === "OWNER_CONFIRMED" || status === "OWNER_CORRECTED") {
      return "bg-emerald-500/15 text-emerald-600 dark:text-emerald-400";
    }
    if (status === "SELF_CLAIMED") {
      return "bg-amber-500/15 text-amber-600 dark:text-amber-300";
    }
    if (status === "DISPUTED") {
      return "bg-rose-500/15 text-rose-600 dark:text-rose-400";
    }
    return "bg-slate-500/15 text-slate-600 dark:text-slate-300";
  };

  const identityBadgeClass = (status: string) => {
    if (status === "DEVICE_OWNER" || status === "OWNER_LINKED") {
      return "bg-sky-500/15 text-sky-600 dark:text-sky-300";
    }
    if (status === "SELF_CLAIMED_TEXT" || status === "UNLINKED_VISITOR") {
      return "bg-amber-500/15 text-amber-600 dark:text-amber-300";
    }
    return "bg-slate-200 dark:bg-slate-800 text-slate-600 dark:text-slate-300";
  };

  return (
    <div className="flex h-full flex-col overflow-hidden">
      <SpeakerBadge
        speaker={activeSpeaker}
        onConfirmOwner={onConfirmOwner}
        confirming={confirmingOwner}
      />

      <div className="flex-1 flex flex-col overflow-hidden p-6 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h1 className="text-lg font-semibold text-slate-900 dark:text-slate-50">
              Orang yang Dikenal
            </h1>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Person Registry terpadu — memisahkan secara tegas status identitas pembicara, status verifikasi hubungan, dan fakta terstruktur.
            </p>
          </div>
          <div className="flex items-center gap-2">
            {!restricted && (
              <button
                onClick={openCreateModal}
                className="inline-flex items-center gap-1.5 rounded-lg bg-brand-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-brand-500 transition"
              >
                <UserPlus className="h-3.5 w-3.5" />
                Tambah Orang
              </button>
            )}
            <button
              onClick={load}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 dark:border-slate-800 px-3 py-1.5 text-xs hover:bg-slate-100 dark:hover:bg-slate-800 transition"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
              Muat Ulang
            </button>
          </div>
        </div>

        {notice && (
          <div className="flex items-center justify-between gap-2 rounded-xl border border-emerald-500/35 bg-emerald-500/10 px-3 py-2 text-xs text-emerald-700 dark:text-emerald-300">
            <span className="flex items-center gap-1.5">
              <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
              {notice}
            </span>
            <button onClick={() => setNotice(null)}>
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        )}
        {error && (
          <div className="flex items-center justify-between gap-2 rounded-xl border border-rose-500/35 bg-rose-500/10 px-3 py-2 text-xs text-rose-700 dark:text-rose-300">
            <span className="flex items-center gap-1.5">
              <AlertCircle className="h-3.5 w-3.5 shrink-0" />
              {error}
            </span>
            <button onClick={() => setError(null)}>
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        )}

        {restricted ? (
          <div className="flex-1 flex flex-col items-center justify-center rounded-2xl border border-amber-500/35 bg-amber-500/5 p-10 text-center space-y-3">
            <Lock className="h-9 w-9 text-amber-500" />
            <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              Akses Khusus Pemilik Perangkat
            </h2>
            <p className="max-w-md text-xs text-slate-500 dark:text-slate-400">
              {restrictedReason || "Daftar orang yang dikenal hanya dapat dilihat dan dikelola oleh pemilik perangkat."}
            </p>
            {activeSpeaker?.confirm_owner_label && onConfirmOwner && (
              <button
                onClick={onConfirmOwner}
                disabled={confirmingOwner}
                className="inline-flex items-center gap-1.5 rounded-xl bg-brand-600 px-4 py-2 text-xs font-semibold text-white hover:bg-brand-500 transition"
              >
                <UserCheck className="h-3.5 w-3.5" />
                {activeSpeaker.confirm_owner_label}
              </button>
            )}
          </div>
        ) : (
          <>
            <div className="relative max-w-md">
              <Search className="absolute left-3 top-2.5 h-3.5 w-3.5 text-slate-400" />
              <input
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Cari nama, panggilan, alias, atau hubungan..."
                className="w-full rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 pl-8 pr-3 py-2 text-xs focus:border-brand-500 focus:outline-none"
              />
            </div>

            <div className="flex-1 overflow-y-auto grid grid-cols-1 xl:grid-cols-2 gap-4 content-start pr-1">
              {filtered.map((p) => (
                <div
                  key={p.person_key}
                  className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/70 p-4 space-y-3 shadow-sm"
                >
                  {/* Header row */}
                  <div className="flex items-start justify-between gap-3">
                    <div className="flex items-center gap-3 min-w-0">
                      <div
                        className={`flex h-10 w-10 shrink-0 items-center justify-center rounded-xl ${
                          p.is_owner
                            ? "bg-emerald-500/15 text-emerald-500"
                            : p.has_talked_directly
                              ? "bg-sky-500/15 text-sky-500"
                              : "bg-brand-500/15 text-brand-500"
                        }`}
                      >
                        <User className="h-5 w-5" />
                      </div>
                      <div className="min-w-0">
                        <div className="flex items-center gap-1.5 flex-wrap">
                          <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100 truncate">
                            {p.canonical_name}
                          </h2>
                          {p.preferred_reference && p.preferred_reference !== p.canonical_name && (
                            <span className="rounded bg-slate-100 dark:bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-600 dark:text-slate-300">
                              dipanggil {p.preferred_reference}
                            </span>
                          )}
                        </div>
                        {p.disambiguator && (
                          <div className="text-[11px] text-slate-400">Catatan pembeda: {p.disambiguator}</div>
                        )}
                      </div>
                    </div>

                    {/* Action buttons */}
                    <div className="flex items-center gap-1 shrink-0">
                      <button
                        onClick={() => handleOpenDetail(p)}
                        title="Lihat detail, kunjungan & riwayat relasi"
                        className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800 hover:text-brand-500"
                      >
                        <Eye className="h-3.5 w-3.5" />
                      </button>
                      <button
                        onClick={() => openEditModal(p)}
                        title="Edit profil orang"
                        className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800 hover:text-brand-500"
                      >
                        <Pencil className="h-3.5 w-3.5" />
                      </button>
                      {!p.is_owner && (
                        <button
                          onClick={() => handleDeletePerson(p)}
                          title="Hapus orang ini"
                          className="rounded-lg p-1.5 text-slate-400 hover:bg-rose-500/15 hover:text-rose-500"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      )}
                    </div>
                  </div>

                  {/* Strictly separated status pills: Relationship vs Relationship Verification vs Identity Status */}
                  <div className="flex flex-wrap gap-1.5 text-[10px]">
                    <span className="inline-flex items-center gap-1 rounded-full bg-rose-500/15 px-2.5 py-0.5 font-semibold text-rose-500">
                      <Heart className="h-2.5 w-2.5" />
                      Hubungan: {p.relationship_label}
                      {p.relationship_status && p.relationship_status !== "active" ? ` (${p.relationship_status})` : ""}
                    </span>
                    <span
                      className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 font-medium ${verificationBadgeClass(
                        p.verification_status,
                      )}`}
                      title="Status verifikasi hubungan"
                    >
                      {p.verification_status === "OWNER_CONFIRMED" || p.verification_status === "OWNER_CORRECTED" ? (
                        <ShieldCheck className="h-2.5 w-2.5" />
                      ) : (
                        <ShieldAlert className="h-2.5 w-2.5" />
                      )}
                      Verifikasi Relasi: {p.verification_label}
                    </span>
                    <span
                      className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 font-medium ${identityBadgeClass(
                        p.identity_verification_status,
                      )}`}
                      title="Status identitas pembicara (bukan verifikasi biometrik)"
                    >
                      Identitas: {p.identity_verification_label}
                    </span>
                  </div>

                  {/* Pending relationship claim banner */}
                  {!p.is_owner && p.claimed_relationship && p.verification_status !== "OWNER_CONFIRMED" && (
                    <div className="rounded-xl border border-amber-500/35 bg-amber-500/10 p-2.5 text-xs space-y-2">
                      <div className="text-amber-700 dark:text-amber-300">
                        Mengaku sebagai <strong>{p.claimed_relationship_label || p.claimed_relationship}</strong>
                        {p.claimed_relationship_statement ? ` ("${p.claimed_relationship_statement}")` : ""}. Belum dikonfirmasi pemilik.
                      </div>
                      <div className="flex flex-wrap gap-1.5">
                        <button
                          onClick={() => handleConfirmRelationship(p, p.claimed_relationship!)}
                          disabled={busy}
                          className="rounded-lg bg-emerald-600 px-2.5 py-1 text-[11px] font-medium text-white hover:bg-emerald-500"
                        >
                          Konfirmasi Benar
                        </button>
                        <button
                          onClick={() => openEditModal(p)}
                          className="rounded-lg border border-amber-500/40 px-2.5 py-1 text-[11px] font-medium text-amber-700 dark:text-amber-300 hover:bg-amber-500/15"
                        >
                          Koreksi Hubungan
                        </button>
                        {p.can_separate && (
                          <button
                            onClick={() => handleSeparateIdentity(p)}
                            className="inline-flex items-center gap-1 rounded-lg border border-rose-500/40 px-2.5 py-1 text-[11px] font-medium text-rose-600 dark:text-rose-400 hover:bg-rose-500/10"
                          >
                            <Unlink className="h-3 w-3" />
                            Bukan Orang yang Kukenal
                          </button>
                        )}
                      </div>
                    </div>
                  )}

                  {/* Separate identity option when linked by self-claim */}
                  {!p.is_owner && p.can_separate && p.identity_verification_status === "SELF_CLAIMED_TEXT" && !p.claimed_relationship && (
                    <div className="flex items-center justify-between gap-2 rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950/50 px-2.5 py-1.5 text-[11px]">
                      <span className="text-slate-500 dark:text-slate-400">
                        Terhubung dari pengakuan teks pembicara.
                      </span>
                      <div className="flex items-center gap-1.5">
                        <button
                          onClick={() =>
                            handleConfirmRelationship(
                              p,
                              p.relationship_to_user && p.relationship_to_user !== "owner"
                                ? p.relationship_to_user
                                : "acquaintance",
                            )
                          }
                          className="rounded bg-emerald-500/15 px-2 py-0.5 text-emerald-600 dark:text-emerald-400 hover:bg-emerald-500/25 font-medium"
                        >
                          Konfirmasi Orang Ini
                        </button>
                        <button
                          onClick={() => handleSeparateIdentity(p)}
                          className="rounded bg-rose-500/10 px-2 py-0.5 text-rose-600 dark:text-rose-400 hover:bg-rose-500/20 font-medium"
                        >
                          Pisahkan
                        </button>
                      </div>
                    </div>
                  )}

                  {/* Aliases section (with inline add/remove for contacts) */}
                  {!p.is_owner && (
                    <div className="space-y-1.5">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="inline-flex items-center gap-1 text-[10px] font-medium text-slate-400">
                          <Tag className="h-2.5 w-2.5" />
                          Alias:
                        </span>
                        {p.aliases.length === 0 ? (
                          <span className="text-[11px] text-slate-400">Belum ada alias</span>
                        ) : (
                          p.aliases.map((al) => (
                            <span
                              key={al}
                              className="inline-flex items-center gap-1 rounded-full bg-slate-100 dark:bg-slate-800 px-2 py-0.5 text-[11px] text-slate-700 dark:text-slate-200"
                            >
                              {al}
                              {p.known_person_id && (
                                <button
                                  type="button"
                                  onClick={() => handleRemoveAlias(p, al)}
                                  title={`Hapus alias ${al}`}
                                  className="text-slate-400 hover:text-rose-500"
                                >
                                  <X className="h-2.5 w-2.5" />
                                </button>
                              )}
                            </span>
                          ))
                        )}
                      </div>
                      {p.known_person_id && (
                        <div className="flex items-center gap-1.5">
                          <input
                            value={aliasDrafts[p.person_id] ?? ""}
                            onChange={(e) =>
                              setAliasDrafts((prev) => ({ ...prev, [p.person_id]: e.target.value }))
                            }
                            onKeyDown={(e) => e.key === "Enter" && handleAddAlias(p)}
                            placeholder="Tambah alias baru..."
                            className="flex-1 rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950 px-2.5 py-1 text-[11px] focus:border-brand-500 focus:outline-none"
                          />
                          <button
                            type="button"
                            onClick={() => handleAddAlias(p)}
                            disabled={busy || !(aliasDrafts[p.person_id] || "").trim()}
                            className="inline-flex items-center gap-1 rounded-lg border border-slate-200 dark:border-slate-700 px-2 py-1 text-[11px] hover:border-brand-500 hover:text-brand-500 disabled:opacity-40"
                          >
                            <Plus className="h-3 w-3" />
                            Alias
                          </button>
                        </div>
                      )}
                    </div>
                  )}

                  {/* Facts list */}
                  <div className="border-t border-slate-100 dark:border-slate-800 pt-2.5">
                    <div className="flex items-center justify-between text-[11px] text-slate-500 dark:text-slate-400 mb-1.5">
                      <span className="font-medium">Detail Fakta ({p.facts.length})</span>
                      {p.profile_id && !p.is_owner && (
                        <span className="text-[10px]">
                          Obrolan: {p.conversation_count} · Memori: {p.memory_count}
                        </span>
                      )}
                    </div>
                    {p.facts.length === 0 ? (
                      <p className="text-[11px] text-slate-400">
                        {p.is_owner
                          ? "Fakta pribadi pemilik dikelola di tab Memori Personal."
                          : "Belum ada fakta terstruktur tercatat."}
                      </p>
                    ) : (
                      <div className="space-y-1">
                        {p.facts.slice(0, 6).map((f, idx) => (
                          <div
                            key={idx}
                            className="flex items-start justify-between gap-2 rounded-lg bg-slate-50 dark:bg-slate-950/60 px-2.5 py-1.5 text-xs"
                          >
                            <div className="min-w-0">
                              {f.fact_key ? (
                                <>
                                  <span className="font-mono text-[10px] text-brand-500">{f.fact_key}</span>
                                  <span className="mx-1 text-slate-400">=</span>
                                  <span className="text-slate-800 dark:text-slate-100 font-medium">
                                    {f.fact_value || f.text}
                                  </span>
                                </>
                              ) : (
                                <span className="text-slate-800 dark:text-slate-100">{f.text}</span>
                              )}
                            </div>
                            <span className="shrink-0 text-[10px] text-slate-400">{f.source || "memory"}</span>
                          </div>
                        ))}
                        {p.facts.length > 6 && (
                          <button
                            onClick={() => handleOpenDetail(p)}
                            className="text-[11px] text-brand-500 hover:underline"
                          >
                            +{p.facts.length - 6} fakta lainnya...
                          </button>
                        )}
                      </div>
                    )}
                  </div>

                  {/* Secondary speaker quick actions */}
                  {p.profile_id && !p.is_owner && p.memory_count > 0 && (
                    <div className="flex justify-end pt-1">
                      <button
                        onClick={() => handleEraseSpeakerData(p)}
                        className="text-[11px] text-rose-500 hover:underline"
                      >
                        Kosongkan memori obrolan ({p.memory_count})
                      </button>
                    </div>
                  )}
                </div>
              ))}

              {filtered.length === 0 && !loading && (
                <div className="col-span-full flex flex-col items-center justify-center rounded-2xl border border-dashed border-slate-300 dark:border-slate-800 p-12 text-center space-y-2">
                  <Users className="h-8 w-8 text-slate-400" />
                  <p className="text-sm font-medium text-slate-600 dark:text-slate-300">
                    Tidak ada profil orang yang cocok.
                  </p>
                </div>
              )}
            </div>
          </>
        )}
      </div>

      {/* Add / Edit Person Modal */}
      {formModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/70 backdrop-blur-sm p-4">
          <form
            onSubmit={handleSaveForm}
            className="w-full max-w-lg max-h-[88vh] overflow-y-auto rounded-2xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 p-5 shadow-2xl space-y-3.5"
          >
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                {formModal.mode === "create" ? "Tambah Orang Baru" : `Edit Profil: ${formModal.canonical_name}`}
              </h3>
              <button
                type="button"
                onClick={() => setFormModal(null)}
                className="rounded-lg p-1 text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
              <label className="space-y-1">
                <span className="text-slate-500 dark:text-slate-400">Nama Lengkap / Utama *</span>
                <input
                  required
                  value={formModal.canonical_name}
                  onChange={(e) => setFormModal({ ...formModal, canonical_name: e.target.value })}
                  placeholder="cth: Cinta Dina Puspita"
                  className="w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2"
                />
              </label>
              <label className="space-y-1">
                <span className="text-slate-500 dark:text-slate-400">Nama Panggilan Pilihan</span>
                <input
                  value={formModal.preferred_reference}
                  onChange={(e) => setFormModal({ ...formModal, preferred_reference: e.target.value })}
                  placeholder="cth: Cici"
                  className="w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2"
                />
              </label>
            </div>

            {!formModal.isOwner && (
              <>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
                  <label className="space-y-1">
                    <span className="text-slate-500 dark:text-slate-400">Hubungan dengan Pemilik</span>
                    <select
                      value={formModal.relationship_to_user}
                      onChange={(e) => setFormModal({ ...formModal, relationship_to_user: e.target.value })}
                      className="w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2"
                    >
                      {relOptions.map((o) => (
                        <option key={o.value} value={o.value}>
                          {o.label}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label className="space-y-1">
                    <span className="text-slate-500 dark:text-slate-400">Status Relasi</span>
                    <select
                      value={formModal.relationship_status}
                      onChange={(e) => setFormModal({ ...formModal, relationship_status: e.target.value })}
                      className="w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2"
                    >
                      <option value="active">Aktif</option>
                      <option value="ended">Sudah Berakhir</option>
                    </select>
                  </label>
                </div>

                <label className="block space-y-1 text-xs">
                  <span className="text-slate-500 dark:text-slate-400">Alias (pisahkan dengan koma)</span>
                  <input
                    value={formModal.aliasesText}
                    onChange={(e) => setFormModal({ ...formModal, aliasesText: e.target.value })}
                    placeholder="cth: Cici, Cinta"
                    className="w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2"
                  />
                </label>

                <label className="block space-y-1 text-xs">
                  <span className="text-slate-500 dark:text-slate-400">Catatan Pembeda (opsional)</span>
                  <input
                    value={formModal.disambiguator}
                    onChange={(e) => setFormModal({ ...formModal, disambiguator: e.target.value })}
                    placeholder="cth: Teman kuliah UNNES"
                    className="w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2"
                  />
                </label>

                <label className="block space-y-1 text-xs">
                  <span className="text-slate-500 dark:text-slate-400">Detail Fakta (satu fakta per baris)</span>
                  <textarea
                    rows={4}
                    value={formModal.factsText}
                    onChange={(e) => setFormModal({ ...formModal, factsText: e.target.value })}
                    placeholder={"Kuliah di UNNES\nJurusan Kesehatan Masyarakat"}
                    className="w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2"
                  />
                </label>

                {formModal.hasProfile && (
                  <div className="rounded-xl border border-slate-200 dark:border-slate-800 p-3 space-y-2 text-xs">
                    <div className="font-medium text-slate-700 dark:text-slate-200">Izin Ruang Pembicara</div>
                    <label className="flex items-center gap-2 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={formModal.memory_enabled}
                        onChange={(e) => setFormModal({ ...formModal, memory_enabled: e.target.checked })}
                      />
                      <span>Boleh menyimpan memori pribadi saat orang ini mengobrol</span>
                    </label>
                    <label className="flex items-center gap-2 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={formModal.allow_self_delete}
                        onChange={(e) => setFormModal({ ...formModal, allow_self_delete: e.target.checked })}
                      />
                      <span>Boleh menghapus memorinya sendiri</span>
                    </label>
                    <label className="flex items-center gap-2 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={formModal.is_active}
                        onChange={(e) => setFormModal({ ...formModal, is_active: e.target.checked })}
                      />
                      <span>Profil pembicara aktif</span>
                    </label>
                  </div>
                )}
              </>
            )}

            <div className="flex justify-end gap-2 pt-2">
              <button
                type="button"
                onClick={() => setFormModal(null)}
                className="rounded-lg border border-slate-200 dark:border-slate-700 px-3.5 py-1.5 text-xs"
              >
                Batal
              </button>
              <button
                type="submit"
                disabled={busy}
                className="rounded-lg bg-brand-600 px-4 py-1.5 text-xs font-semibold text-white hover:bg-brand-500 disabled:opacity-50"
              >
                {busy ? "Menyimpan..." : "Simpan"}
              </button>
            </div>
          </form>
        </div>
      )}

      {/* Individual Person Detail Modal */}
      {detailPerson && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/70 backdrop-blur-sm p-4">
          <div className="w-full max-w-2xl max-h-[86vh] overflow-y-auto rounded-2xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 p-5 shadow-2xl space-y-4 text-xs">
            <div className="flex items-start justify-between gap-3">
              <div>
                <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100">
                  {detailPerson.canonical_name}
                </h3>
                <p className="text-slate-500 dark:text-slate-400">
                  {detailPerson.relationship_label} · {detailPerson.identity_verification_label} · {detailPerson.verification_label}
                </p>
              </div>
              <button
                onClick={() => setDetailPerson(null)}
                className="rounded-lg p-1 text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
              <div className="rounded-xl border border-slate-200 dark:border-slate-800 p-2.5">
                <div className="text-[10px] text-slate-400">Panggilan</div>
                <div className="font-semibold mt-0.5">{detailPerson.preferred_reference || "—"}</div>
              </div>
              <div className="rounded-xl border border-slate-200 dark:border-slate-800 p-2.5">
                <div className="text-[10px] text-slate-400">Sumber Relasi</div>
                <div className="font-semibold mt-0.5">{detailPerson.relationship_source}</div>
              </div>
              <div className="rounded-xl border border-slate-200 dark:border-slate-800 p-2.5">
                <div className="text-[10px] text-slate-400">Obrolan Langsung</div>
                <div className="font-semibold mt-0.5">
                  {detailPerson.has_talked_directly ? `${detailPerson.conversation_count} sesi (${detailPerson.interaction_count} pesan)` : "Belum pernah"}
                </div>
              </div>
              <div className="rounded-xl border border-slate-200 dark:border-slate-800 p-2.5">
                <div className="text-[10px] text-slate-400">Memori / Cerita</div>
                <div className="font-semibold mt-0.5">
                  {detailPerson.memory_count} / {detailPerson.episode_count}
                </div>
              </div>
            </div>

            <div>
              <h4 className="font-semibold text-slate-700 dark:text-slate-200 mb-1.5">
                Semua Fakta ({detailPerson.facts.length})
              </h4>
              {detailPerson.facts.length === 0 ? (
                <p className="text-slate-400">Belum ada fakta tercatat.</p>
              ) : (
                <div className="space-y-1.5">
                  {detailPerson.facts.map((f, idx) => (
                    <div key={idx} className="rounded-lg bg-slate-50 dark:bg-slate-950/60 px-3 py-2 flex justify-between gap-2">
                      <span>{f.fact_key ? `${f.fact_key} = ${f.fact_value || f.text}` : f.text}</span>
                      <span className="text-[10px] text-slate-400 shrink-0">{f.source || "memory"}</span>
                    </div>
                  ))}
                </div>
              )}
            </div>

            {(detailPerson.relationship_history?.length ?? 0) > 0 && (
              <div>
                <h4 className="font-semibold text-slate-700 dark:text-slate-200 mb-1.5">
                  Riwayat Status & Verifikasi Hubungan
                </h4>
                <div className="space-y-1.5">
                  {detailPerson.relationship_history!.map((h) => (
                    <div key={h.record_id} className="rounded-lg border border-slate-200 dark:border-slate-800 px-3 py-2">
                      <div className="flex justify-between gap-2 font-medium">
                        <span>
                          {h.relationship_label} ({h.source === "owner" ? "Dari pemilik" : "Pengakuan sendiri"})
                        </span>
                        <span className="text-[10px] text-brand-500">{h.status_label}</span>
                      </div>
                      {h.statement && <div className="text-slate-500 mt-0.5">"{h.statement}"</div>}
                      {h.note && <div className="text-[10px] text-slate-400 mt-0.5">{h.note}</div>}
                    </div>
                  ))}
                </div>
              </div>
            )}

            {(detailPerson.visits?.length ?? 0) > 0 && (
              <div>
                <h4 className="font-semibold text-slate-700 dark:text-slate-200 mb-1.5">
                  Riwayat Kunjungan Langsung
                </h4>
                <div className="space-y-1.5">
                  {detailPerson.visits!.map((v) => (
                    <div key={v.session_id} className="rounded-lg border border-slate-200 dark:border-slate-800 px-3 py-2">
                      <div className="font-medium">
                        {v.turn_count} pesan · {v.started_at.slice(0, 16).replace("T", " ")}
                      </div>
                      {v.topics.length > 0 && (
                        <div className="text-slate-500 mt-0.5">Topik: {v.topics.join(", ")}</div>
                      )}
                    </div>
                  ))}
                </div>
              </div>
            )}

            <div className="flex justify-end gap-2 pt-2">
              <button
                onClick={() => {
                  const target = detailPerson;
                  setDetailPerson(null);
                  openEditModal(target);
                }}
                className="rounded-lg border border-slate-200 dark:border-slate-700 px-3.5 py-1.5 text-xs hover:border-brand-500"
              >
                Edit Profil
              </button>
              <button
                onClick={() => setDetailPerson(null)}
                className="rounded-lg bg-brand-600 px-4 py-1.5 text-xs font-semibold text-white"
              >
                Tutup
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Confirmation Dialog for destructive / sensitive actions */}
      <ConfirmDialog
        open={Boolean(confirmModal)}
        title={confirmModal?.title ?? ""}
        description={confirmModal?.description ?? ""}
        confirmLabel={confirmModal?.confirmLabel ?? "Konfirmasi"}
        danger={confirmModal?.danger ?? true}
        busy={busy}
        onCancel={() => setConfirmModal(null)}
        onConfirm={async () => {
          if (!confirmModal) return;
          setBusy(true);
          setError(null);
          try {
            await confirmModal.onConfirm();
            setConfirmModal(null);
          } catch (err) {
            setError(String(err));
          } finally {
            setBusy(false);
          }
        }}
      />
    </div>
  );
}
