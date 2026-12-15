import { useEffect, useState } from "react";
import { Heart, RefreshCw, ShieldCheck, User, Users } from "lucide-react";
import { coreApi } from "../api";
import type { PersonItem } from "../types";

export function PeopleView() {
  const [people, setPeople] = useState<PersonItem[]>([]);
  const [loading, setLoading] = useState(false);

  const load = async () => {
    setLoading(true);
    try {
      const res = await coreApi.listPeople();
      setPeople(res.people);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, []);

  return (
    <div className="flex h-full flex-col overflow-hidden p-6 space-y-4">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-lg font-semibold text-slate-900 dark:text-slate-50">Orang yang Dikenal</h1>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            Person Registry terisolasi subjek dengan alias, relasi terhadap pemilik, dan fakta terstruktur.
          </p>
        </div>
        <button
          onClick={load}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 dark:border-slate-800 px-3 py-1.5 text-xs hover:bg-slate-100 dark:hover:bg-slate-800"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
          Muat Ulang
        </button>
      </div>

      <div className="flex-1 overflow-y-auto grid grid-cols-1 lg:grid-cols-2 gap-4 content-start">
        {people.map((p) => (
          <div
            key={p.person_id}
            className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/70 p-5 space-y-3 shadow-sm"
          >
            <div className="flex items-start justify-between gap-3">
              <div className="flex items-center gap-3">
                <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-brand-500/15 text-brand-500">
                  <User className="h-5 w-5" />
                </div>
                <div>
                  <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">{p.canonical_name}</h2>
                  <div className="mt-0.5 flex flex-wrap items-center gap-1.5 text-[11px] text-slate-500 dark:text-slate-400">
                    {p.preferred_reference && <span>Panggilan: {p.preferred_reference}</span>}
                    {p.aliases.length > 0 && <span>· Alias: {p.aliases.join(", ")}</span>}
                  </div>
                </div>
              </div>
              <div className="flex flex-col items-end gap-1">
                {p.relationship_to_user && (
                  <span className="inline-flex items-center gap-1 rounded-full bg-rose-500/15 px-2.5 py-0.5 text-[10px] font-semibold text-rose-500">
                    <Heart className="h-2.5 w-2.5" />
                    {p.relationship_to_user}
                  </span>
                )}
                <span className="inline-flex items-center gap-1 rounded bg-emerald-500/15 px-2 py-0.5 text-[10px] text-emerald-600 dark:text-emerald-400">
                  <ShieldCheck className="h-2.5 w-2.5" />
                  {p.verification_status}
                </span>
              </div>
            </div>

            <div className="border-t border-slate-100 dark:border-slate-800 pt-3">
              <div className="text-[11px] font-medium text-slate-500 dark:text-slate-400 mb-2">
                Detail Fakta ({p.facts.length})
              </div>
              {p.facts.length === 0 ? (
                <p className="text-xs text-slate-400">Belum ada fakta terstruktur tercatat.</p>
              ) : (
                <div className="space-y-1.5">
                  {p.facts.map((f, idx) => (
                    <div
                      key={idx}
                      className="flex items-start justify-between gap-2 rounded-lg bg-slate-50 dark:bg-slate-950/60 px-3 py-2 text-xs"
                    >
                      <div>
                        {f.fact_key ? (
                          <>
                            <span className="font-mono text-[11px] text-brand-500">{f.fact_key}</span>
                            <span className="mx-1.5 text-slate-400">=</span>
                            <span className="text-slate-800 dark:text-slate-100 font-medium">{f.fact_value || f.text}</span>
                          </>
                        ) : (
                          <span className="text-slate-800 dark:text-slate-100">{f.text}</span>
                        )}
                      </div>
                      <span className="shrink-0 text-[10px] text-slate-400">{f.source || "memory"}</span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        ))}

        {people.length === 0 && !loading && (
          <div className="col-span-full flex flex-col items-center justify-center rounded-2xl border border-dashed border-slate-300 dark:border-slate-800 p-12 text-center">
            <Users className="h-8 w-8 text-slate-400 mb-2" />
            <p className="text-sm font-medium text-slate-600 dark:text-slate-300">Belum ada profil orang terdaftar.</p>
          </div>
        )}
      </div>
    </div>
  );
}
