import { useState, useEffect } from "react";
import { getTimeline, getByBehaviour, getBySpecies, getHeatmap } from "../api/client";
import BehaviourBadge from "../components/BehaviourBadge";
import { LineChart, Line, BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell } from "recharts";

const COLOURS = ["#3b82f6", "#0ea5e9", "#f59e0b", "#ef4444", "#6b7280", "#f97316"];
const DAYS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];

export default function Analytics() {
  const [timeline, setTimeline] = useState([]);
  const [behaviours, setBehaviours] = useState([]);
  const [species, setSpecies] = useState([]);
  const [heatmap, setHeatmap] = useState([]);

  useEffect(() => {
    Promise.all([
      getTimeline(30), getByBehaviour(), getBySpecies(), getHeatmap(),
    ]).then(([tl, bh, sp, hm]) => {
      setTimeline(tl.data);
      setBehaviours(bh.data);
      setSpecies(sp.data);
      setHeatmap(hm.data);
    }).catch(console.error);
  }, []);

  // Build heatmap grid (7 days × 24 hours)
  const heatGrid = Array.from({ length: 7 }, (_, d) =>
    Array.from({ length: 24 }, (_, h) => {
      const cell = heatmap.find((c) => c.day_of_week === d + 1 && c.hour === h);
      return cell?.count || 0;
    })
  );
  const maxHeat = Math.max(1, ...heatmap.map((c) => c.count));

  return (
    <div className="space-y-6 animate-fade-in">
      <div>
        <h2 className="text-2xl font-display font-bold text-white">Analytics</h2>
        <p className="text-primary-400 text-sm">Behaviour trends and detection patterns</p>
      </div>

      {/* 30-day Trend */}
      <div className="bg-primary-800/50 backdrop-blur-sm rounded-2xl p-5 border border-primary-700/30">
        <h3 className="text-sm font-medium text-primary-300 mb-4">30-Day Detection Trend</h3>
        <ResponsiveContainer width="100%" height={250}>
          <LineChart data={timeline}>
            <XAxis dataKey="date" tick={{ fontSize: 10, fill: "#a7c4b5" }} />
            <YAxis tick={{ fontSize: 10, fill: "#a7c4b5" }} />
            <Tooltip contentStyle={{ background: "#1a3a2a", border: "none", borderRadius: 8, color: "#fff" }} />
            <Line type="monotone" dataKey="count" stroke="#f59e0b" strokeWidth={2} dot={{ r: 2, fill: "#f59e0b" }} />
          </LineChart>
        </ResponsiveContainer>
      </div>

      <div className="grid lg:grid-cols-2 gap-4">
        {/* Behaviour Breakdown */}
        <div className="bg-primary-800/50 backdrop-blur-sm rounded-2xl p-5 border border-primary-700/30">
          <h3 className="text-sm font-medium text-primary-300 mb-4">Behaviour Breakdown</h3>
          <ResponsiveContainer width="100%" height={220}>
            <BarChart data={behaviours} layout="vertical">
              <XAxis type="number" tick={{ fontSize: 10, fill: "#a7c4b5" }} />
              <YAxis type="category" dataKey="behaviour" tick={{ fontSize: 10, fill: "#a7c4b5" }} width={100} tickFormatter={(v) => v?.replace(/_/g, " ")} />
              <Tooltip contentStyle={{ background: "#1a3a2a", border: "none", borderRadius: 8, color: "#fff" }} />
              <Bar dataKey="count" radius={[0, 4, 4, 0]}>
                {behaviours.map((_, i) => (
                  <Cell key={i} fill={COLOURS[i % COLOURS.length]} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>

        {/* Heatmap */}
        <div className="bg-primary-800/50 backdrop-blur-sm rounded-2xl p-5 border border-primary-700/30">
          <h3 className="text-sm font-medium text-primary-300 mb-4">Hour × Day Heatmap</h3>
          <div className="overflow-x-auto">
            <div className="inline-grid gap-[2px]" style={{ gridTemplateColumns: `60px repeat(24, 16px)` }}>
              {/* Hour headers */}
              <div />
              {Array.from({ length: 24 }, (_, h) => (
                <div key={h} className="text-[8px] text-primary-500 text-center">{h}</div>
              ))}
              {/* Rows */}
              {heatGrid.map((row, d) => (
                <>
                  <div key={`d${d}`} className="text-[10px] text-primary-400 flex items-center">{DAYS[d]}</div>
                  {row.map((val, h) => {
                    const opacity = val / maxHeat;
                    return (
                      <div
                        key={`${d}-${h}`}
                        className="w-4 h-4 rounded-[2px]"
                        style={{ backgroundColor: `rgba(245, 158, 11, ${Math.max(0.05, opacity)})` }}
                        title={`${DAYS[d]} ${h}:00 — ${val} detections`}
                      />
                    );
                  })}
                </>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
