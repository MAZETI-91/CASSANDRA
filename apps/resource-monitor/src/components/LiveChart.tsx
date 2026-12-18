interface SeriesDef {
  label: string;
  color: string;
  values: number[];
}

interface Props {
  title: string;
  unit: string;
  maxY: number;
  labels: string[];
  series: SeriesDef[];
}

export function LiveChart({ title, unit, maxY, labels, series }: Props) {
  const width = 460;
  const height = 148;
  const padL = 44;
  const padR = 10;
  const padT = 12;
  const padB = 22;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;
  const safeMax = Math.max(maxY, 1);

  const buildPath = (vals: number[]) => {
    if (vals.length === 0) return "";
    if (vals.length === 1) {
      const y = padT + plotH - (Math.min(vals[0], safeMax) / safeMax) * plotH;
      return `M ${padL} ${y.toFixed(1)} L ${padL + plotW} ${y.toFixed(1)}`;
    }
    return vals
      .map((v, i) => {
        const x = padL + (i / (vals.length - 1)) * plotW;
        const y = padT + plotH - (Math.min(Math.max(v, 0), safeMax) / safeMax) * plotH;
        return `${i === 0 ? "M" : "L"} ${x.toFixed(1)} ${y.toFixed(1)}`;
      })
      .join(" ");
  };

  const firstLabel = labels[0] ?? "";
  const lastLabel = labels[labels.length - 1] ?? "";

  return (
    <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/70 p-3.5">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
        <h3 className="text-xs font-semibold text-slate-800 dark:text-slate-100">{title}</h3>
        <div className="flex flex-wrap items-center gap-3 text-[10px]">
          {series.map((s) => {
            const latest = s.values[s.values.length - 1];
            return (
              <span key={s.label} className="inline-flex items-center gap-1.5 font-mono text-slate-500 dark:text-slate-300">
                <span className="h-2 w-2 rounded-full" style={{ backgroundColor: s.color }} />
                {s.label}:{" "}
                <strong>{latest != null ? `${latest.toFixed(0)} ${unit}` : "—"}</strong>
              </span>
            );
          })}
        </div>
      </div>

      <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-36 select-none">
        {[0, 0.5, 1].map((frac) => {
          const y = padT + plotH * (1 - frac);
          const val = Math.round(safeMax * frac);
          return (
            <g key={frac}>
              <line
                x1={padL}
                x2={padL + plotW}
                y1={y}
                y2={y}
                stroke="currentColor"
                className="text-slate-200 dark:text-slate-800"
                strokeDasharray="3 3"
              />
              <text x={padL - 5} y={y + 3} textAnchor="end" className="fill-slate-400 text-[9px] font-mono">
                {val}
              </text>
            </g>
          );
        })}

        {series.map((s) => (
          <path
            key={s.label}
            d={buildPath(s.values)}
            fill="none"
            stroke={s.color}
            strokeWidth={2}
            strokeLinejoin="round"
            strokeLinecap="round"
          />
        ))}

        <text x={padL} y={height - 5} className="fill-slate-400 text-[9px] font-mono">
          {firstLabel}
        </text>
        <text x={padL + plotW} y={height - 5} textAnchor="end" className="fill-slate-400 text-[9px] font-mono">
          {lastLabel}
        </text>
      </svg>
    </div>
  );
}
