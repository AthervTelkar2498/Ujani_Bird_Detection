const BADGE_STYLES = {
  perching: "bg-blue-500/20 text-blue-400 border-blue-500/30",
  soaring: "bg-sky-500/20 text-sky-400 border-sky-500/30",
  ground_foraging: "bg-amber-500/20 text-amber-400 border-amber-500/30",
  diving_stooping: "bg-red-500/20 text-red-400 border-red-500/30",
  scavenging: "bg-gray-500/20 text-gray-400 border-gray-500/30",
  kleptoparasitism: "bg-orange-500/20 text-orange-400 border-orange-500/30",
};

const DOT_COLOURS = {
  perching: "bg-blue-500",
  soaring: "bg-sky-500",
  ground_foraging: "bg-amber-500",
  diving_stooping: "bg-red-500",
  scavenging: "bg-gray-500",
  kleptoparasitism: "bg-orange-500",
};

export default function BehaviourBadge({ behaviour }) {
  const style = BADGE_STYLES[behaviour] || BADGE_STYLES.perching;
  const dot = DOT_COLOURS[behaviour] || DOT_COLOURS.perching;
  const label = (behaviour || "perching").replace(/_/g, " ");

  return (
    <span className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium border ${style}`}>
      <span className={`w-1.5 h-1.5 rounded-full ${dot}`} />
      {label}
    </span>
  );
}
