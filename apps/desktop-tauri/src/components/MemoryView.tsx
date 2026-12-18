import { useCallback, useEffect, useState } from "react";
import {
  AlertCircle,
  BookMarked,
  CheckCircle2,
  Lock,
  Pencil,
  Plus,
  RefreshCw,
  Search,
  ShieldCheck,
  Trash2,
  UserCheck,
  X,
} from "lucide-react";
import { coreApi } from "../api";
import { ConfirmDialog } from "./ConfirmDialog";
import { SpeakerBadge } from "./SpeakerBadge";
import type { EpisodeItem, InteractionRuleItem, MemoryItem, SpeakerView } from "../types";

interface Props {
  speaker?: SpeakerView | null;
  onConfirmOwner?: () => void;
  confirmingOwner?: boolean;
  memoryRevision?: number;
}

const CATEGORIES = ["profile", "education", "experience", "preference", "goal", "relationship", "health", "general"];

export function MemoryView({ speaker = null, onConfirmOwner, confirmingOwner = false, memoryRevision = 0 }: Props) {
  const [tab, setTab] = useState<"facts" | "episodes" | "rules">("facts");
  const [items, setItems] = useState<MemoryItem[]>([]);
  const [episodes, setEpisodes] = useState<EpisodeItem[]>([]);
  const [rules, setRules] = useState<InteractionRuleItem[]>([]);
  const [restricted, setRestricted] = useState(false);
  const [restrictedReason, setRestrictedReason] = useState<string | null>(null);
  const [viewSpeaker, setViewSpeaker] = useState<SpeakerView | null>(speaker);

  const [query, setQuery] = useState("");
  const [category, setCategory] = useState("all");
  const [loading, setLoading] = useState(false);
  const [busy, setBusy] = useState(false);

  // Add Fact form
  const [newCat, setNewCat] = useState("profile");
  const [newKey, setNewKey] = useState("");
  const [newVal, setNewVal] = useState("");
  const [newDetail, setNewDetail] = useState("");

  // Add Rule form
  const [newTrigger, setNewTrigger] = useState("");
  const [newResponse, setNewResponse] = useState("");

  // Edit modals
  const [editingFact, setEditingFact] = useState<{
    memory_id: string;
    memory_key: string;
    category: string;
    memory_value: string;
    detail: string;
    importance: number;
  } | null>(null);

  const [editingEpisode, setEditingEpisode] = useState<{
    episode_id: string;
    topic: string;
    summary: string;
    status: string;
    unresolved_context: string;
  } | null>(null);

  const [confirmModal, setConfirmModal] = useState<{
    title: string;
    description: string;
    onConfirm: () => Promise<void>;
  } | null>(null);

  const [feedback, setFeedback] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const loadAll = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [m, e, r] = await Promise.all([
        coreApi.listMemories(query, category),
        coreApi.listEpisodes(),
        coreApi.listRules(),
      ]);
      setRestricted(Boolean(m.restricted));
      setRestrictedReason(m.reason ?? null);
      if (m.speaker) setViewSpeaker(m.speaker);
      setItems(m.items ?? []);
      setEpisodes(e.episodes ?? []);
      setRules(r.rules ?? []);
    } catch (err) {
      setError(String(err));
    } finally {
      setLoading(false);
    }
  }, [query, category]);

  useEffect(() => {
    loadAll();
  }, [category, speaker?.active_profile_id, speaker?.can_open_memory, memoryRevision]);

  const activeSpeaker = viewSpeaker ?? speaker;

  const handleAddFact = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newKey.trim() || !newVal.trim() || busy) return;
    setBusy(true);
    setError(null);
    try {
      const res = await coreApi.addMemory({
        category: newCat,
        memory_key: newKey.trim(),
        memory_value: newVal.trim(),
        detail: newDetail.trim() || undefined,
        importance: 0.75,
      });
      setFeedback(`Fakta diproses (${res.action}): ${res.reason}`);
      setNewKey("");
      setNewVal("");
      setNewDetail("");
      await loadAll();
    } catch (err) {
      setError(String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleSaveEditFact = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!editingFact || busy) return;
    if (!editingFact.memory_value.trim()) {
      setError("Nilai memori tidak boleh kosong.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      await coreApi.updateMemory(editingFact.memory_id, {
        category: editingFact.category,
        memory_value: editingFact.memory_value.trim(),
        detail: editingFact.detail.trim(),
        importance: editingFact.importance,
        reason: "Diedit melalui UI Manajemen Memori",
      });
      setFeedback(`Memori "${editingFact.memory_key}" berhasil diperbarui.`);
      setEditingFact(null);
      await loadAll();
    } catch (err) {
      setError(String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleRequestDeleteFact = (m: MemoryItem) => {
    setConfirmModal({
      title: "Hapus Memori Personal?",
      description: `Hapus permanen memori "${m.memory_key}: ${m.memory_value}" dari ruang memori ${activeSpeaker?.name ?? "aktif"}?`,
      onConfirm: async () => {
        await coreApi.deleteMemory(m.memory_id);
        setFeedback(`Memori "${m.memory_key}" telah dihapus.`);
        await loadAll();
      },
    });
  };

  const handleSaveEditEpisode = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!editingEpisode || busy) return;
    setBusy(true);
    setError(null);
    try {
      await coreApi.updateEpisode(editingEpisode.episode_id, {
        topic: editingEpisode.topic.trim(),
        summary: editingEpisode.summary.trim(),
        status: editingEpisode.status,
        unresolved_context: editingEpisode.unresolved_context.trim(),
      });
      setFeedback(`Episode "${editingEpisode.topic}" diperbarui.`);
      setEditingEpisode(null);
      await loadAll();
    } catch (err) {
      setError(String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleRequestDeleteEpisode = (ep: EpisodeItem) => {
    setConfirmModal({
      title: "Hapus Cerita / Episode?",
      description: `Hapus cerita "${ep.topic}"? Ringkasan episodik ini akan dihapus dari memori jangka panjang.`,
      onConfirm: async () => {
        await coreApi.deleteEpisode(ep.episode_id);
        setFeedback(`Cerita "${ep.topic}" telah dihapus.`);
        await loadAll();
      },
    });
  };

  const handleAddRule = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newTrigger.trim() || !newResponse.trim() || busy) return;
    setBusy(true);
    setError(null);
    try {
      await coreApi.createRule(newTrigger.trim(), newResponse.trim(), true);
      setFeedback(`Aturan interaksi untuk "${newTrigger.trim()}" disimpan.`);
      setNewTrigger("");
      setNewResponse("");
      await loadAll();
    } catch (err) {
      setError(String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleToggleRule = async (r: InteractionRuleItem) => {
    setError(null);
    try {
      await coreApi.toggleRule(r.rule_id, !r.enabled);
      await loadAll();
    } catch (err) {
      setError(String(err));
    }
  };

  const handleRequestDeleteRule = (r: InteractionRuleItem) => {
    setConfirmModal({
      title: "Hapus Aturan Interaksi?",
      description: `Hapus permanen aturan "${r.trigger_text}" → "${r.response_text}"?`,
      onConfirm: async () => {
        await coreApi.deleteRule(r.rule_id);
        setFeedback(`Aturan "${r.trigger_text}" telah dihapus.`);
        await loadAll();
      },
    });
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
              Memori Personal {activeSpeaker?.name ? `· ${activeSpeaker.name}` : ""}
            </h1>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Terisolasi per pembicara pada <span className="font-mono">data/cassandra.db</span> dengan sumber, atribusi, dan kontrol CRUD penuh.
            </p>
          </div>
          <button
            onClick={loadAll}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 dark:border-slate-800 px-3 py-1.5 text-xs hover:bg-slate-100 dark:hover:bg-slate-800 transition"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
            Muat Ulang
          </button>
        </div>

        {feedback && (
          <div className="flex items-center justify-between gap-2 rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-3 py-2 text-xs text-emerald-600 dark:text-emerald-300">
            <span className="flex items-center gap-1.5">
              <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
              {feedback}
            </span>
            <button onClick={() => setFeedback(null)}>
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        )}
        {error && (
          <div className="flex items-center justify-between gap-2 rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-600 dark:text-rose-300">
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
              Ruang Memori Terkunci untuk Pembicara Saat Ini
            </h2>
            <p className="max-w-md text-xs text-slate-500 dark:text-slate-400">
              {restrictedReason || "Memori pemilik dilindungi dan tidak dapat dibuka saat pembicara belum dikenali atau belum memiliki ruang memori."}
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
            {/* Tabs */}
            <div className="flex items-center gap-2 border-b border-slate-200 dark:border-slate-800 pb-2">
              {(
                [
                  ["facts", `Fakta (${items.length})`],
                  ["episodes", `Cerita & Episode (${episodes.length})`],
                  ["rules", `Aturan Interaksi (${rules.length})`],
                ] as const
              ).map(([k, label]) => (
                <button
                  key={k}
                  onClick={() => setTab(k)}
                  className={`rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                    tab === k
                      ? "bg-brand-600 text-white"
                      : "text-slate-600 dark:text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800"
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>

            {tab === "facts" && (
              <div className="flex-1 flex flex-col min-h-0 space-y-3">
                <div className="flex flex-wrap gap-2">
                  <div className="relative flex-1 min-w-[200px]">
                    <Search className="absolute left-3 top-2.5 h-3.5 w-3.5 text-slate-400" />
                    <input
                      value={query}
                      onChange={(e) => setQuery(e.target.value)}
                      onKeyDown={(e) => e.key === "Enter" && loadAll()}
                      placeholder="Cari fakta, key, atau detail..."
                      className="w-full rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 pl-8 pr-3 py-2 text-xs focus:border-brand-500 focus:outline-none"
                    />
                  </div>
                  <select
                    value={category}
                    onChange={(e) => setCategory(e.target.value)}
                    className="rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 px-3 py-2 text-xs"
                  >
                    <option value="all">Semua Kategori</option>
                    {CATEGORIES.map((c) => (
                      <option key={c} value={c}>
                        {c}
                      </option>
                    ))}
                  </select>
                  <button
                    onClick={loadAll}
                    className="rounded-lg bg-slate-800 dark:bg-slate-700 px-3.5 py-2 text-xs font-medium text-white hover:bg-slate-700"
                  >
                    Cari
                  </button>
                </div>

                {/* Add manual memory */}
                <form
                  onSubmit={handleAddFact}
                  className="grid grid-cols-1 md:grid-cols-5 gap-2 rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-900/50 p-3"
                >
                  <select
                    value={newCat}
                    onChange={(e) => setNewCat(e.target.value)}
                    className="rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-950 px-2.5 py-1.5 text-xs"
                  >
                    {CATEGORIES.map((c) => (
                      <option key={c} value={c}>
                        {c}
                      </option>
                    ))}
                  </select>
                  <input
                    value={newKey}
                    onChange={(e) => setNewKey(e.target.value)}
                    placeholder="Key (cth: preference.coffee)"
                    className="rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-950 px-2.5 py-1.5 text-xs"
                  />
                  <input
                    value={newVal}
                    onChange={(e) => setNewVal(e.target.value)}
                    placeholder="Nilai fakta..."
                    className="rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-950 px-2.5 py-1.5 text-xs"
                  />
                  <input
                    value={newDetail}
                    onChange={(e) => setNewDetail(e.target.value)}
                    placeholder="Detail tambahan (opsional)"
                    className="rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-950 px-2.5 py-1.5 text-xs"
                  />
                  <button
                    type="submit"
                    disabled={busy}
                    className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-brand-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-brand-500 disabled:opacity-50"
                  >
                    <Plus className="h-3.5 w-3.5" />
                    Tambah Fakta
                  </button>
                </form>

                <div className="flex-1 overflow-y-auto rounded-xl border border-slate-200 dark:border-slate-800">
                  <table className="w-full text-left text-xs">
                    <thead className="sticky top-0 bg-slate-100 dark:bg-slate-900 text-slate-500 dark:text-slate-400">
                      <tr>
                        <th className="px-3 py-2.5 font-medium">Kategori</th>
                        <th className="px-3 py-2.5 font-medium">Key & Nilai</th>
                        <th className="px-3 py-2.5 font-medium">Orang Terkait</th>
                        <th className="px-3 py-2.5 font-medium">Sumber & Atribusi</th>
                        <th className="px-3 py-2.5 font-medium">Conf.</th>
                        <th className="px-3 py-2.5 font-medium text-right">Aksi</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-200 dark:divide-slate-800/80">
                      {items.map((m) => (
                        <tr key={m.memory_id} className="hover:bg-slate-50 dark:hover:bg-slate-900/40 align-top">
                          <td className="px-3 py-2.5">
                            <span className="rounded bg-brand-500/15 px-2 py-0.5 text-[10px] font-medium text-brand-600 dark:text-brand-300">
                              {m.category}
                            </span>
                          </td>
                          <td className="px-3 py-2.5 space-y-0.5">
                            <div className="font-mono text-[10px] text-slate-500 dark:text-slate-400">
                              {m.memory_key}
                            </div>
                            <div className="text-slate-900 dark:text-slate-100 font-medium">{m.memory_value}</div>
                            {m.detail && <div className="text-[11px] text-slate-500 dark:text-slate-400">{m.detail}</div>}
                          </td>
                          <td className="px-3 py-2.5 text-slate-600 dark:text-slate-300">
                            {m.associated_person || "—"}
                          </td>
                          <td className="px-3 py-2.5 space-y-0.5 text-[11px]">
                            <div className="text-slate-600 dark:text-slate-300">{m.source_label || m.extraction_method}</div>
                            {m.attribution?.note && (
                              <div className="text-[10px] text-amber-600 dark:text-amber-300">
                                {m.attribution.note}
                              </div>
                            )}
                            {m.attribution && (
                              <div className="text-[10px] text-slate-400">
                                {m.attribution.stance} · {m.attribution.basis}
                              </div>
                            )}
                          </td>
                          <td className="px-3 py-2.5 font-mono text-slate-500">
                            {Math.round(m.confidence * 100)}%
                          </td>
                          <td className="px-3 py-2.5 text-right whitespace-nowrap">
                            <button
                              onClick={() =>
                                setEditingFact({
                                  memory_id: m.memory_id,
                                  memory_key: m.memory_key,
                                  category: m.category,
                                  memory_value: m.memory_value,
                                  detail: m.detail ?? "",
                                  importance: m.importance ?? 0.7,
                                })
                              }
                              className="rounded p-1 text-slate-400 hover:bg-brand-500/15 hover:text-brand-500 mr-1"
                              title="Edit fakta"
                            >
                              <Pencil className="h-3.5 w-3.5" />
                            </button>
                            <button
                              onClick={() => handleRequestDeleteFact(m)}
                              className="rounded p-1 text-slate-400 hover:bg-rose-500/15 hover:text-rose-500"
                              title="Hapus fakta"
                            >
                              <Trash2 className="h-3.5 w-3.5" />
                            </button>
                          </td>
                        </tr>
                      ))}
                      {items.length === 0 && (
                        <tr>
                          <td colSpan={6} className="px-4 py-8 text-center text-slate-400">
                            Tidak ada item memori yang cocok.
                          </td>
                        </tr>
                      )}
                    </tbody>
                  </table>
                </div>
              </div>
            )}

            {tab === "episodes" && (
              <div className="flex-1 overflow-y-auto space-y-3 pr-1">
                {episodes.map((ep) => (
                  <div
                    key={ep.episode_id}
                    className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/60 p-4 space-y-2"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-brand-500">
                        <BookMarked className="h-3.5 w-3.5" />
                        {ep.topic}
                      </span>
                      <div className="flex items-center gap-1.5">
                        <span className="rounded bg-slate-100 dark:bg-slate-800 px-2 py-0.5 text-[10px] text-slate-500">
                          {ep.status}
                        </span>
                        <button
                          onClick={() =>
                            setEditingEpisode({
                              episode_id: ep.episode_id,
                              topic: ep.topic,
                              summary: ep.summary,
                              status: ep.status,
                              unresolved_context: ep.unresolved_context ?? "",
                            })
                          }
                          title="Edit episode"
                          className="rounded p-1 text-slate-400 hover:bg-brand-500/15 hover:text-brand-500"
                        >
                          <Pencil className="h-3.5 w-3.5" />
                        </button>
                        <button
                          onClick={() => handleRequestDeleteEpisode(ep)}
                          title="Hapus episode"
                          className="rounded p-1 text-slate-400 hover:bg-rose-500/15 hover:text-rose-500"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    </div>
                    <p className="text-xs leading-relaxed text-slate-700 dark:text-slate-200">{ep.summary}</p>
                    {ep.unresolved_context && (
                      <p className="text-[11px] text-amber-600 dark:text-amber-300">
                        Belum selesai: {ep.unresolved_context}
                      </p>
                    )}
                    <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                      <div className="flex flex-wrap gap-1">
                        {ep.people_names.map((p) => (
                          <span key={p} className="rounded-full bg-violet-500/15 px-2 py-0.5 text-[10px] text-violet-400">
                            {p}
                          </span>
                        ))}
                      </div>
                      <span className="text-[10px] text-slate-400">Sumber: {ep.source || "automatic"}</span>
                    </div>
                  </div>
                ))}
                {episodes.length === 0 && <p className="text-xs text-slate-400">Belum ada cerita episodik tersimpan.</p>}
              </div>
            )}

            {tab === "rules" && (
              <div className="flex-1 flex flex-col min-h-0 space-y-3">
                <form
                  onSubmit={handleAddRule}
                  className="grid grid-cols-1 md:grid-cols-3 gap-2 rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-900/50 p-3"
                >
                  <input
                    value={newTrigger}
                    onChange={(e) => setNewTrigger(e.target.value)}
                    placeholder="Pemicu (cth: Narutooo)"
                    className="rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-950 px-2.5 py-1.5 text-xs"
                  />
                  <input
                    value={newResponse}
                    onChange={(e) => setNewResponse(e.target.value)}
                    placeholder="Respons persis (cth: Saskeeeh)"
                    className="rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-950 px-2.5 py-1.5 text-xs"
                  />
                  <button
                    type="submit"
                    disabled={busy}
                    className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-brand-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-brand-500 disabled:opacity-50"
                  >
                    <Plus className="h-3.5 w-3.5" />
                    Tambah Aturan
                  </button>
                </form>

                <div className="flex-1 overflow-y-auto space-y-2.5 pr-1">
                  {rules.map((r) => (
                    <div
                      key={r.rule_id}
                      className="flex items-center justify-between gap-4 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/60 p-3.5"
                    >
                      <div className="min-w-0 space-y-1">
                        <div className="flex items-center gap-2 text-xs">
                          <ShieldCheck className="h-3.5 w-3.5 text-brand-500" />
                          <span className="font-mono font-semibold text-slate-800 dark:text-slate-100">
                            "{r.trigger_text}"
                          </span>
                          <span className="text-slate-400">→</span>
                          <span className="text-emerald-600 dark:text-emerald-400 font-medium">
                            "{r.response_text}"
                          </span>
                        </div>
                        <div className="text-[11px] text-slate-400">
                          Tipe: {r.rule_type} · Sumber: {r.source_provenance || "user"} · Dipicu {r.trigger_count}×
                        </div>
                      </div>
                      <div className="flex items-center gap-2">
                        <button
                          onClick={() => handleToggleRule(r)}
                          className={`rounded-lg px-2.5 py-1 text-[11px] font-medium transition ${
                            r.enabled
                              ? "bg-emerald-500/15 text-emerald-600 dark:text-emerald-400"
                              : "bg-slate-200 dark:bg-slate-800 text-slate-500"
                          }`}
                        >
                          {r.enabled ? "Aktif" : "Nonaktif"}
                        </button>
                        <button
                          onClick={() => handleRequestDeleteRule(r)}
                          className="rounded p-1.5 text-slate-400 hover:bg-rose-500/15 hover:text-rose-500"
                          title="Hapus aturan"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    </div>
                  ))}
                  {rules.length === 0 && (
                    <p className="text-xs text-slate-400">Belum ada aturan interaksi persisten.</p>
                  )}
                </div>
              </div>
            )}
          </>
        )}
      </div>

      {/* Edit Memory Fact Modal */}
      {editingFact && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/70 backdrop-blur-sm p-4">
          <form
            onSubmit={handleSaveEditFact}
            className="w-full max-w-md rounded-2xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 p-5 shadow-2xl space-y-3 text-xs"
          >
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold">Edit Memori: {editingFact.memory_key}</h3>
              <button
                type="button"
                onClick={() => setEditingFact(null)}
                className="rounded p-1 text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <label className="block space-y-1">
              <span className="text-slate-500">Kategori</span>
              <select
                value={editingFact.category}
                onChange={(e) => setEditingFact({ ...editingFact, category: e.target.value })}
                className="w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2"
              >
                {CATEGORIES.map((c) => (
                  <option key={c} value={c}>
                    {c}
                  </option>
                ))}
              </select>
            </label>
            <label className="block space-y-1">
              <span className="text-slate-500">Isi Memori *</span>
              <input
                required
                value={editingFact.memory_value}
                onChange={(e) => setEditingFact({ ...editingFact, memory_value: e.target.value })}
                className="w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2"
              />
            </label>
            <label className="block space-y-1">
              <span className="text-slate-500">Detail / Catatan (opsional)</span>
              <textarea
                rows={3}
                value={editingFact.detail}
                onChange={(e) => setEditingFact({ ...editingFact, detail: e.target.value })}
                className="w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2"
              />
            </label>
            <div className="flex justify-end gap-2 pt-2">
              <button
                type="button"
                onClick={() => setEditingFact(null)}
                className="rounded-lg border border-slate-200 dark:border-slate-700 px-3.5 py-1.5"
              >
                Batal
              </button>
              <button
                type="submit"
                disabled={busy}
                className="rounded-lg bg-brand-600 px-4 py-1.5 font-semibold text-white hover:bg-brand-500 disabled:opacity-50"
              >
                {busy ? "Menyimpan..." : "Simpan Perubahan"}
              </button>
            </div>
          </form>
        </div>
      )}

      {/* Edit Episode Modal */}
      {editingEpisode && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/70 backdrop-blur-sm p-4">
          <form
            onSubmit={handleSaveEditEpisode}
            className="w-full max-w-lg rounded-2xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 p-5 shadow-2xl space-y-3 text-xs"
          >
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold">Edit Cerita / Episode</h3>
              <button
                type="button"
                onClick={() => setEditingEpisode(null)}
                className="rounded p-1 text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <label className="block space-y-1">
              <span className="text-slate-500">Topik</span>
              <input
                required
                value={editingEpisode.topic}
                onChange={(e) => setEditingEpisode({ ...editingEpisode, topic: e.target.value })}
                className="w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2"
              />
            </label>
            <label className="block space-y-1">
              <span className="text-slate-500">Ringkasan Cerita</span>
              <textarea
                rows={4}
                required
                value={editingEpisode.summary}
                onChange={(e) => setEditingEpisode({ ...editingEpisode, summary: e.target.value })}
                className="w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2"
              />
            </label>
            <div className="grid grid-cols-2 gap-3">
              <label className="block space-y-1">
                <span className="text-slate-500">Status</span>
                <select
                  value={editingEpisode.status}
                  onChange={(e) => setEditingEpisode({ ...editingEpisode, status: e.target.value })}
                  className="w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2"
                >
                  <option value="active">active</option>
                  <option value="resolved">resolved</option>
                  <option value="archived">archived</option>
                </select>
              </label>
              <label className="block space-y-1">
                <span className="text-slate-500">Konteks Belum Selesai</span>
                <input
                  value={editingEpisode.unresolved_context}
                  onChange={(e) =>
                    setEditingEpisode({ ...editingEpisode, unresolved_context: e.target.value })
                  }
                  className="w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2"
                />
              </label>
            </div>
            <div className="flex justify-end gap-2 pt-2">
              <button
                type="button"
                onClick={() => setEditingEpisode(null)}
                className="rounded-lg border border-slate-200 dark:border-slate-700 px-3.5 py-1.5"
              >
                Batal
              </button>
              <button
                type="submit"
                disabled={busy}
                className="rounded-lg bg-brand-600 px-4 py-1.5 font-semibold text-white hover:bg-brand-500 disabled:opacity-50"
              >
                {busy ? "Menyimpan..." : "Simpan"}
              </button>
            </div>
          </form>
        </div>
      )}

      <ConfirmDialog
        open={Boolean(confirmModal)}
        title={confirmModal?.title ?? ""}
        description={confirmModal?.description ?? ""}
        confirmLabel="Hapus"
        danger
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
