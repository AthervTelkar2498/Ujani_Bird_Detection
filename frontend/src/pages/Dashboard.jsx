import { useState, useEffect } from "react";
import { Activity, Bird, Eye, TrendingUp } from "lucide-react";
import { getSummary, getBySpecies, getByBehaviour, getTimeline, getRecentDetections } from "../api/client";
import StatCard from "../components/StatCard";
import BehaviourBadge from "../components/BehaviourBadge";
import ConfidenceBar from "../components/ConfidenceBar";
import { BarChart, Bar, PieChart, Pie, Cell, LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer } from "recharts";

const PIE_COLOURS = ["#3b82f6", "#0ea5e9", "#f59e0b", "#ef4444", "#6b7280", "#f97316"];

export default function Dashboard() {
  const [summary, setSummary] = useState({});
  const [speciesData, setSpeciesData] = useState([]);
  const [behaviourData, setBehaviourData] = useState([]);
  const [timelineData, setTimelineData] = useState([]);
  const [recent, setRecent] = useState([]);

  const fetchAll = async () => {
    try {
      const [s, sp, bh, tl, rc] = await Promise.all([
        getSummary(), getBySpecies(), getByBehaviour(), getTimeline(), getRecentDetections(),
      ]);
      setSummary(s.data);
      setSpeciesData(sp.data);
      setBehaviourData(bh.data);
      setTimelineData(tl.data);
      setRecent(rc.data.items?.slice(0, 10) || []);
    } catch (e) {
      console.error("Dashboard fetch error:", e);
    }
  };

  useEffect(() => {
    fetchAll();
    const interval = setInterval(fetchAll, 15000);
    return () => clearInterval(interval);
  }, []);

  return (
    <div className="space-y-6 animate-fade-in">
      {/* Header */}
      <div>
        <h2 className="text-2xl font-display font-bold text-white">Dashboard</h2>
        <p className="text-primary-400 text-sm">Real-time bird intelligence overview</p>
      </div>

      {/* Stat Cards */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard title="Total Detections" value={summary.total_detections} icon={Activity} />
        <StatCard title="Today" value={summary.today_count} icon={TrendingUp} />
        <StatCard title="Priority Sightings" value={summary.priority_sightings} icon={Eye} accent />
        <StatCard title="Unique Species" value={summary.unique_species} icon={Bird} />
      </div>

      {/* Charts Row */}
      <div className="grid lg:grid-cols-3 gap-4">
        {/* Species Bar */}
        <div className="bg-primary-800/50 backdrop-blur-sm rounded-2xl p-5 border border-primary-700/30">
          <h3 className="text-sm font-medium text-primary-300 mb-4">By Species</h3>
          <ResponsiveContainer width="100%" height={200}>
            <BarChart data={speciesData}>
              <XAxis dataKey="species" tick={{ fontSize: 10, fill: "#a7c4b5" }} />
              <YAxis tick={{ fontSize: 10, fill: "#a7c4b5" }} />
              <Tooltip contentStyle={{ background: "#1a3a2a", border: "none", borderRadius: 8, color: "#fff" }} />
              <Bar dataKey="count" fill="#f59e0b" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>

        {/* Behaviour Pie */}
        <div className="bg-primary-800/50 backdrop-blur-sm rounded-2xl p-5 border border-primary-700/30">
          <h3 className="text-sm font-medium text-primary-300 mb-4">By Behaviour</h3>
          <ResponsiveContainer width="100%" height={200}>
            <PieChart>
              <Pie data={behaviourData} dataKey="count" nameKey="behaviour" cx="50%" cy="50%" outerRadius={80} label={({ behaviour }) => behaviour?.replace(/_/g, " ")}>
                {behaviourData.map((_, i) => (
                  <Cell key={i} fill={PIE_COLOURS[i % PIE_COLOURS.length]} />
                ))}
              </Pie>
              <Tooltip contentStyle={{ background: "#1a3a2a", border: "none", borderRadius: 8, color: "#fff" }} />
            </PieChart>
          </ResponsiveContainer>
        </div>

        {/* Timeline */}
        <div className="bg-primary-800/50 backdrop-blur-sm rounded-2xl p-5 border border-primary-700/30">
          <h3 className="text-sm font-medium text-primary-300 mb-4">7-Day Trend</h3>
          <ResponsiveContainer width="100%" height={200}>
            <LineChart data={timelineData}>
              <XAxis dataKey="date" tick={{ fontSize: 10, fill: "#a7c4b5" }} />
              <YAxis tick={{ fontSize: 10, fill: "#a7c4b5" }} />
              <Tooltip contentStyle={{ background: "#1a3a2a", border: "none", borderRadius: 8, color: "#fff" }} />
              <Line type="monotone" dataKey="count" stroke="#f59e0b" strokeWidth={2} dot={{ r: 3, fill: "#f59e0b" }} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Recent Detections */}
      <div className="bg-primary-800/50 backdrop-blur-sm rounded-2xl p-5 border border-primary-700/30">
        <h3 className="text-sm font-medium text-primary-300 mb-4">Recent Detections</h3>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="text-primary-400 text-xs uppercase border-b border-primary-700/30">
                <th className="text-left py-2 px-3">Species</th>
                <th className="text-left py-2 px-3">Behaviour</th>
                <th className="text-left py-2 px-3">Confidence</th>
                <th className="text-left py-2 px-3">Time</th>
              </tr>
            </thead>
            <tbody>
              {recent.map((d, i) => (
                <tr key={i} className="border-b border-primary-700/20 hover:bg-primary-700/20 transition-colors">
                  <td className="py-2.5 px-3 text-white font-medium">
                    {d.is_priority_species && <span className="text-accent-400 mr-1">★</span>}
                    {d.species_name}
                  </td>
                  <td className="py-2.5 px-3"><BehaviourBadge behaviour={d.behaviour} /></td>
                  <td className="py-2.5 px-3 w-40"><ConfidenceBar value={d.combined_confidence} /></td>
                  <td className="py-2.5 px-3 text-primary-400">{d.timestamp ? new Date(d.timestamp).toLocaleTimeString() : "—"}</td>
                </tr>
              ))}
              {recent.length === 0 && (
                <tr><td colSpan={4} className="py-8 text-center text-primary-500">No recent detections</td></tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
