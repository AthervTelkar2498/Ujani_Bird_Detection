export default function ConfidenceBar({ value, label }) {
  const pct = Math.round((value || 0) * 100);
  const colour =
    pct >= 80 ? "bg-green-500" : pct >= 60 ? "bg-amber-500" : pct >= 40 ? "bg-orange-500" : "bg-red-500";

  return (
    <div className="flex items-center gap-2">
      {label && <span className="text-xs text-primary-400 w-12 shrink-0">{label}</span>}
      <div className="flex-1 h-2 bg-primary-700/40 rounded-full overflow-hidden">
        <div className={`h-full rounded-full transition-all duration-500 ${colour}`} style={{ width: `${pct}%` }} />
      </div>
      <span className="text-xs font-mono text-primary-300 w-10 text-right">{pct}%</span>
    </div>
  );
}
