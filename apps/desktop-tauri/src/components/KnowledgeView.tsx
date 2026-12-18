import { useEffect, useState } from "react";
import { BookOpen, FilePlus2, Loader2, RefreshCw, Search, Trash2 } from "lucide-react";
import { coreApi, pickKnowledgeFile } from "../api";
import type { KnowledgeDoc, KnowledgeHit } from "../types";

export function KnowledgeView() {
  const [knowledgeDir, setKnowledgeDir] = useState("");
  const [docs, setDocs] = useState<KnowledgeDoc[]>([]);
  const [loading, setLoading] = useState(false);
  const [ingesting, setIngesting] = useState(false);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);

  const [searchQ, setSearchQ] = useState("");
  const [searching, setSearching] = useState(false);
  const [hits, setHits] = useState<KnowledgeHit[]>([]);

  const load = async () => {
    setLoading(true);
    try {
      const res = await coreApi.listKnowledgeDocs();
      setKnowledgeDir(res.knowledge_dir);
      setDocs(res.documents);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, []);

  const handleIngest = async () => {
    const file = await pickKnowledgeFile();
    if (!file) return;
    setIngesting(true);
    setStatusMsg(`Mengindeks ${file.split(/[\\/]/).pop()} dengan EmbeddingGemma-300M...`);
    try {
      const res = await coreApi.ingestKnowledgeFile(file);
      setStatusMsg(`Selesai (${res.status}): ${res.chunks} chunk diindeks. ${res.message || ""}`);
      await load();
    } catch (err) {
      setStatusMsg(`Gagal mengindeks: ${err}`);
    } finally {
      setIngesting(false);
    }
  };

  const handleDelete = async (doc_id: string) => {
    await coreApi.deleteKnowledgeDoc(doc_id);
    await load();
  };

  const handleSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!searchQ.trim()) return;
    setSearching(true);
    try {
      const res = await coreApi.searchKnowledge(searchQ.trim(), 6);
      setHits(res.hits);
    } finally {
      setSearching(false);
    }
  };

  return (
    <div className="flex h-full flex-col overflow-hidden p-6 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold text-slate-900 dark:text-slate-50">Knowledge Base Lokal (Hybrid RAG)</h1>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            FTS5 + Vector <span className="font-mono">sqlite-vec</span> (EmbeddingGemma-300M CPU) ·{" "}
            <span className="font-mono">{knowledgeDir}</span>
          </p>
        </div>
        <div className="flex items-center gap-2">
          <button
            onClick={handleIngest}
            disabled={ingesting}
            className="inline-flex items-center gap-1.5 rounded-lg bg-brand-600 px-3.5 py-2 text-xs font-medium text-white hover:bg-brand-500 disabled:opacity-50"
          >
            {ingesting ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <FilePlus2 className="h-3.5 w-3.5" />}
            Tambah Dokumen
          </button>
          <button
            onClick={load}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 dark:border-slate-800 px-3 py-2 text-xs hover:bg-slate-100 dark:hover:bg-slate-800"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
          </button>
        </div>
      </div>

      {statusMsg && (
        <div className="rounded-xl border border-brand-500/30 bg-brand-500/10 px-3.5 py-2 text-xs text-brand-700 dark:text-brand-300">
          {statusMsg}
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 flex-1 min-h-0">
        {/* Document list */}
        <div className="flex flex-col min-h-0 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/50 p-4">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-3">
            Dokumen Terindeks ({docs.length})
          </h2>
          <div className="flex-1 overflow-y-auto space-y-2">
            {docs.map((d) => (
              <div
                key={d.doc_id}
                className="flex items-center justify-between gap-3 rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/50 px-3.5 py-2.5"
              >
                <div className="min-w-0">
                  <div className="flex items-center gap-1.5 text-xs font-medium text-slate-800 dark:text-slate-100 truncate">
                    <BookOpen className="h-3.5 w-3.5 text-emerald-500 shrink-0" />
                    <span className="truncate">{d.title || d.source_path}</span>
                  </div>
                  <div className="mt-0.5 text-[11px] text-slate-400">
                    {d.modality} · {d.chunk_count} chunk
                  </div>
                </div>
                <button
                  onClick={() => handleDelete(d.doc_id)}
                  className="rounded p-1.5 text-slate-400 hover:bg-rose-500/15 hover:text-rose-500"
                  title="Hapus dari indeks"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
            ))}
            {docs.length === 0 && (
              <p className="py-10 text-center text-xs text-slate-400">
                Belum ada dokumen lokal terindeks. Klik "Tambah Dokumen" untuk memulai.
              </p>
            )}
          </div>
        </div>

        {/* Hybrid Search tester */}
        <div className="flex flex-col min-h-0 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/50 p-4">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-3">
            Uji Pencarian Hybrid (FTS5 + Vector RRF)
          </h2>
          <form onSubmit={handleSearch} className="flex gap-2 mb-3">
            <div className="relative flex-1">
              <Search className="absolute left-3 top-2.5 h-3.5 w-3.5 text-slate-400" />
              <input
                value={searchQ}
                onChange={(e) => setSearchQ(e.target.value)}
                placeholder="Cari konsep atau frasa di dokumen lokal..."
                className="w-full rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950 pl-8 pr-3 py-2 text-xs focus:border-brand-500 focus:outline-none"
              />
            </div>
            <button
              type="submit"
              disabled={searching}
              className="rounded-lg bg-brand-600 px-3.5 py-2 text-xs font-medium text-white hover:bg-brand-500 disabled:opacity-50"
            >
              {searching ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : "Cari"}
            </button>
          </form>

          <div className="flex-1 overflow-y-auto space-y-2.5">
            {hits.map((h) => (
              <div
                key={h.hit_id}
                className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/60 p-3 space-y-1.5 text-xs"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="font-semibold text-slate-800 dark:text-slate-100 truncate">{h.title}</span>
                  <div className="flex items-center gap-1">
                    {h.channels.map((ch) => (
                      <span
                        key={ch}
                        className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-[10px] font-mono text-emerald-500"
                      >
                        {ch}
                      </span>
                    ))}
                  </div>
                </div>
                <p className="text-slate-600 dark:text-slate-300 leading-relaxed line-clamp-4">{h.text}</p>
              </div>
            ))}
            {hits.length === 0 && !searching && (
              <p className="py-10 text-center text-xs text-slate-400">Hasil pencarian hybrid akan tampil di sini.</p>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
