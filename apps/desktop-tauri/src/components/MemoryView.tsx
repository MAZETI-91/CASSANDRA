import { useEffect, useState } from "react";
import { BookMarked, Plus, RefreshCw, Search, ShieldCheck, Trash2 } from "lucide-react";
import { coreApi } from "../api";
import type { EpisodeItem, InteractionRuleItem, MemoryItem } from "../types";

export function MemoryView() {
  const [tab, setTab] = useState<"facts" | "episodes" | "rules">("facts");
  const [items, setItems] = useState<MemoryItem[]>([]);
  const [episodes, setEpisodes] = useState<EpisodeItem[]>([]);
  const [rules, setRules] = useState<InteractionRuleItem[]>([]);
  const [query, setQuery] = useState("");
  const [category, setCategory] = useState("all");
  const [loading, setLoading] = useState(false);

  const [newCat, setNewCat] = useState("profile");
  const [newKey, setNewKey] = useState("");
  const [newVal, setNewVal] = useState("");
  const [feedback, setFeedback] = useState<string | null>(null);

  const loadAll = async () => {
    setLoading(true);
    try {
      const [m, e, r] = await Promise.all([
        coreApi.listMemories(query, category),
        coreApi.listEpisodes(),
        coreApi.listRules(),
      ]);
      setItems(m.items);
      setEpisodes(e.episodes);
      setRules(r.rules);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadAll();
  }, [category]);

  const handleAddFact = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newKey.trim() || !newVal.trim()) return;
    const res = await coreApi.addMemory(newCat, newKey.trim(), newVal.trim());
    setFeedback(`Fakta diproses (${res.action}): ${res.reason}`);
    setNewKey("");
    setNewVal("");
    await loadAll();
  };

  const handleDeleteFact = async (id: string) => {
    await coreApi.deleteMemory(id);
    await loadAll();
  };

  const handleToggleRule = async (r: InteractionRuleItem) => {
    await coreApi.toggleRule(r.rule_id, !r.enabled);
    await loadAll();
  };

  const handleDeleteRule = async (id: string) => {
    await coreApi.deleteRule(id);
    await loadAll();
  };

  return (
    <div className="flex h-full flex-col overflow-hidden p-6 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold text-slate-900 dark:text-slate-50">Memori Personal</h1>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            Sumber tunggal lokal dari <span className="font-mono">data/cassandra.db</span> dengan kontrol penuh pemilik.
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

      {feedback && (
        <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-3 py-2 text-xs text-emerald-600 dark:text-emerald-300">
          {feedback}
        </div>
      )}

      {tab === "facts" && (
        <div className="flex-1 flex flex-col min-h-0 space-y-3">
          <div className="flex flex-wrap gap-2">
            <div className="relative flex-1 min-w-[200px]">
              <Search className="absolute left-3 top-2.5 h-3.5 w-3.5 text-slate-400" />
              <input
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && loadAll()}
                placeholder="Cari memori personal..."
                className="w-full rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 pl-8 pr-3 py-2 text-xs focus:border-brand-500 focus:outline-none"
              />
            </div>
            <select
              value={category}
              onChange={(e) => setCategory(e.target.value)}
              className="rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 px-3 py-2 text-xs"
            >
              <option value="all">Semua Kategori</option>
              <option value="profile">Profile</option>
              <option value="education">Education</option>
              <option value="experience">Experience</option>
              <option value="preference">Preference</option>
              <option value="goal">Goal</option>
              <option value="relationship">Relationship</option>
            </select>
            <button
              onClick={loadAll}
              className="rounded-lg bg-slate-800 dark:bg-slate-700 px-3.5 py-2 text-xs font-medium text-white hover:bg-slate-700"
            >
              Cari
            </button>
          </div>

          <form
            onSubmit={handleAddFact}
            className="grid grid-cols-1 md:grid-cols-4 gap-2 rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-900/50 p-3"
          >
            <select
              value={newCat}
              onChange={(e) => setNewCat(e.target.value)}
              className="rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-950 px-2.5 py-1.5 text-xs"
            >
              <option value="profile">profile</option>
              <option value="education">education</option>
              <option value="experience">experience</option>
              <option value="preference">preference</option>
              <option value="goal">goal</option>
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
            <button
              type="submit"
              className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-brand-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-brand-500"
            >
              <Plus className="h-3.5 w-3.5" />
              Simpan Fakta
            </button>
          </form>

          <div className="flex-1 overflow-y-auto rounded-xl border border-slate-200 dark:border-slate-800">
            <table className="w-full text-left text-xs">
              <thead className="sticky top-0 bg-slate-100 dark:bg-slate-900 text-slate-500 dark:text-slate-400">
                <tr>
                  <th className="px-3 py-2.5 font-medium">Kategori</th>
                  <th className="px-3 py-2.5 font-medium">Key</th>
                  <th className="px-3 py-2.5 font-medium">Nilai</th>
                  <th className="px-3 py-2.5 font-medium">Conf.</th>
                  <th className="px-3 py-2.5 font-medium text-right">Aksi</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200 dark:divide-slate-800/80">
                {items.map((m) => (
                  <tr key={m.memory_id} className="hover:bg-slate-50 dark:hover:bg-slate-900/40">
                    <td className="px-3 py-2.5">
                      <span className="rounded bg-brand-500/15 px-2 py-0.5 text-[10px] font-medium text-brand-600 dark:text-brand-300">
                        {m.category}
                      </span>
                    </td>
                    <td className="px-3 py-2.5 font-mono text-[11px] text-slate-600 dark:text-slate-300">{m.memory_key}</td>
                    <td className="px-3 py-2.5 text-slate-800 dark:text-slate-100">{m.memory_value}</td>
                    <td className="px-3 py-2.5 font-mono text-slate-500">{Math.round(m.confidence * 100)}%</td>
                    <td className="px-3 py-2.5 text-right">
                      <button
                        onClick={() => handleDeleteFact(m.memory_id)}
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
                    <td colSpan={5} className="px-4 py-8 text-center text-slate-400">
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
        <div className="flex-1 overflow-y-auto space-y-3">
          {episodes.map((ep) => (
            <div
              key={ep.episode_id}
              className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/60 p-4 space-y-2"
            >
              <div className="flex items-center justify-between">
                <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-brand-500">
                  <BookMarked className="h-3.5 w-3.5" />
                  {ep.topic}
                </span>
                <span className="rounded bg-slate-100 dark:bg-slate-800 px-2 py-0.5 text-[10px] text-slate-500">
                  {ep.status}
                </span>
              </div>
              <p className="text-xs leading-relaxed text-slate-700 dark:text-slate-200">{ep.summary}</p>
              {ep.people_names.length > 0 && (
                <div className="flex flex-wrap gap-1">
                  {ep.people_names.map((p) => (
                    <span key={p} className="rounded-full bg-violet-500/15 px-2 py-0.5 text-[10px] text-violet-400">
                      {p}
                    </span>
                  ))}
                </div>
              )}
            </div>
          ))}
          {episodes.length === 0 && <p className="text-xs text-slate-400">Belum ada cerita episodik tersimpan.</p>}
        </div>
      )}

      {tab === "rules" && (
        <div className="flex-1 overflow-y-auto space-y-2.5">
          {rules.map((r) => (
            <div
              key={r.rule_id}
              className="flex items-center justify-between gap-4 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/60 p-3.5"
            >
              <div className="min-w-0 space-y-1">
                <div className="flex items-center gap-2 text-xs">
                  <ShieldCheck className="h-3.5 w-3.5 text-brand-500" />
                  <span className="font-mono font-semibold text-slate-800 dark:text-slate-100">"{r.trigger_text}"</span>
                  <span className="text-slate-400">→</span>
                  <span className="text-emerald-600 dark:text-emerald-400 font-medium">"{r.response_text}"</span>
                </div>
                <div className="text-[11px] text-slate-400">
                  Tipe: {r.rule_type} · Dipicu {r.trigger_count}×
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
                  onClick={() => handleDeleteRule(r.rule_id)}
                  className="rounded p-1.5 text-slate-400 hover:bg-rose-500/15 hover:text-rose-500"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          ))}
          {rules.length === 0 && <p className="text-xs text-slate-400">Belum ada aturan interaksi persisten.</p>}
        </div>
      )}
    </div>
  );
}
