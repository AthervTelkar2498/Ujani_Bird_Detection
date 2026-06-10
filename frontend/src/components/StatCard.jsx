export default function StatCard({ title, value, icon: Icon, trend, accent = false }) {
  return (
    <div
      className={`relative overflow-hidden rounded-2xl p-5 transition-all hover:scale-[1.02] hover:shadow-xl ${
        accent
          ? "bg-gradient-to-br from-accent-600 to-accent-800 text-white"
          : "bg-primary-800/60 backdrop-blur-sm border border-primary-700/30 text-primary-50"
      }`}
    >
      <div className="flex items-start justify-between">
        <div>
          <p className={`text-xs font-medium uppercase tracking-wider ${accent ? "text-accent-100" : "text-primary-300"}`}>
            {title}
          </p>
          <p className="text-3xl font-display font-bold mt-1">{value ?? "—"}</p>
          {trend && (
            <p className={`text-xs mt-1 ${trend > 0 ? "text-green-400" : "text-red-400"}`}>
              {trend > 0 ? "↑" : "↓"} {Math.abs(trend)}% today
            </p>
          )}
        </div>
        {Icon && (
          <div className={`p-2.5 rounded-xl ${accent ? "bg-white/15" : "bg-accent-500/15"}`}>
            <Icon className={`w-6 h-6 ${accent ? "text-white" : "text-accent-400"}`} />
          </div>
        )}
      </div>
      <div className={`absolute -bottom-4 -right-4 w-24 h-24 rounded-full opacity-10 ${accent ? "bg-white" : "bg-accent-400"}`} />
    </div>
  );
}
