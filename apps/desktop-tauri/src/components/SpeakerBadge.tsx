import { ShieldAlert, ShieldCheck, UserCheck } from "lucide-react";
import type { SpeakerView } from "../types";

interface Props {
  speaker: SpeakerView | null | undefined;
  onConfirmOwner?: () => void;
  confirming?: boolean;
  compact?: boolean;
}

export function SpeakerBadge({ speaker, onConfirmOwner, confirming = false, compact = false }: Props) {
  if (!speaker) return null;

  const isTrustedOwner = speaker.is_owner && speaker.can_administer && !speaker.is_uncertain;
  const initial = speaker.is_unknown
    ? "?"
    : (speaker.name.trim()[0] || "?").toUpperCase();

  const avatarClass = isTrustedOwner
    ? "border-emerald-500/80 bg-emerald-500/15 text-emerald-600 dark:text-emerald-300"
    : speaker.is_remembered
      ? "border-sky-500/80 bg-sky-500/15 text-sky-600 dark:text-sky-300"
      : "border-dashed border-amber-500/75 bg-amber-500/10 text-amber-600 dark:text-amber-300";

  const statusPillClass = isTrustedOwner
    ? "bg-emerald-500/15 text-emerald-600 dark:text-emerald-400"
    : speaker.is_uncertain || speaker.identity_state === "conflicting"
      ? "bg-amber-500/15 text-amber-600 dark:text-amber-300"
      : speaker.is_remembered
        ? "bg-sky-500/15 text-sky-600 dark:text-sky-300"
        : "bg-slate-500/15 text-slate-600 dark:text-slate-300";

  return (
    <div
      className={`flex items-center justify-between gap-2 ${
        compact
          ? "px-3 py-1.5 border-b border-slate-200/80 dark:border-slate-800/80 bg-slate-50/90 dark:bg-slate-900/75"
          : "px-5 py-2 border-b border-slate-200/80 dark:border-slate-800/80 bg-slate-50/80 dark:bg-slate-900/60"
      }`}
    >
      <div className="flex items-center gap-2 min-w-0">
        <span
          className={`flex h-6 w-6 shrink-0 items-center justify-center rounded-full border-2 text-[11px] font-bold ${avatarClass}`}
          title={`Pembicara aktif: ${speaker.name} (${speaker.status_label})`}
        >
          {initial}
        </span>

        <div className="min-w-0 flex flex-wrap items-center gap-1.5">
          <span className="text-xs font-semibold text-slate-800 dark:text-slate-100 truncate">
            {speaker.name}
          </span>
          <span
            className={`inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 text-[10px] font-medium ${statusPillClass}`}
          >
            {isTrustedOwner ? (
              <ShieldCheck className="h-2.5 w-2.5" />
            ) : (
              <ShieldAlert className="h-2.5 w-2.5" />
            )}
            {speaker.status_label}
          </span>
          {!compact && speaker.note && (
            <span className="text-[11px] text-slate-500 dark:text-slate-400 truncate">
              · {speaker.note}
            </span>
          )}
        </div>
      </div>

      {speaker.confirm_owner_label && onConfirmOwner && (
        <button
          type="button"
          onClick={onConfirmOwner}
          disabled={confirming}
          title="Konfirmasi lewat perangkat bahwa pemilik utama yang sedang mengetik"
          className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-brand-500/50 bg-brand-500/15 px-2.5 py-1 text-[11px] font-semibold text-brand-600 dark:text-brand-300 hover:bg-brand-500/25 disabled:opacity-50 transition"
        >
          <UserCheck className="h-3 w-3" />
          {confirming ? "Mengonfirmasi..." : speaker.confirm_owner_label}
        </button>
      )}
    </div>
  );
}
