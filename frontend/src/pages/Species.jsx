import { useState, useEffect } from "react";
import { getSpecies } from "../api/client";
import { Search, Shield } from "lucide-react";

const IUCN_COLOURS = {
  "Least Concern": "bg-green-600", "Near Threatened": "bg-lime-600",
  "Vulnerable (VU)": "bg-amber-600", "Endangered": "bg-orange-600",
  "Critically Endangered": "bg-red-600",
};

export default function Species() {
  const [species, setSpecies] = useState([]);
  const [search, setSearch] = useState("");

  useEffect(() => {
    getSpecies({ search: search || undefined })
      .then(({ data }) => setSpecies(data))
      .catch(console.error);
  }, [search]);

  return (
    <div className="space-y-6 animate-fade-in">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-2xl font-display font-bold text-white">Species Registry</h2>
          <p className="text-primary-400 text-sm">{species.length} species registered</p>
        </div>
        <div className="relative">
          <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-primary-500" />
          <input
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search species..."
            className="pl-9 pr-4 py-2 bg-primary-800/60 border border-primary-700/40 rounded-lg text-sm text-white placeholder-primary-500 focus:outline-none focus:border-accent-500/50 w-64"
          />
        </div>
      </div>

      <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-4">
        {species.map((sp) => (
          <div
            key={sp.code}
            className={`bg-primary-800/50 backdrop-blur-sm rounded-2xl p-5 border transition-all hover:scale-[1.02] hover:shadow-xl ${
              sp.is_priority ? "border-accent-500/40 animate-pulse-glow" : "border-primary-700/30"
            }`}
          >
            <div className="flex items-start justify-between mb-3">
              <div>
                <h3 className="font-display font-bold text-white">{sp.common_name}</h3>
                <p className="text-xs text-primary-400 italic">{sp.scientific_name}</p>
              </div>
              {sp.is_priority && (
                <div className="bg-accent-500/20 p-1.5 rounded-lg">
                  <Shield className="w-4 h-4 text-accent-400" />
                </div>
              )}
            </div>

            <div className="space-y-2 text-sm">
              <div className="flex justify-between">
                <span className="text-primary-400">Family</span>
                <span className="text-primary-200">{sp.family}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-primary-400">Status</span>
                <span className={`px-2 py-0.5 rounded text-[10px] font-medium text-white ${IUCN_COLOURS[sp.conservation_status] || "bg-gray-600"}`}>
                  {sp.conservation_status || "N/A"}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-primary-400">Detections</span>
                <span className="text-accent-400 font-bold">{sp.detection_count || 0}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-primary-400">Last Seen</span>
                <span className="text-primary-300 text-xs">{sp.last_seen ? new Date(sp.last_seen).toLocaleDateString() : "Never"}</span>
              </div>
            </div>

            {sp.behaviour_notes && (
              <p className="text-xs text-primary-500 mt-3 line-clamp-2">{sp.behaviour_notes}</p>
            )}
          </div>
        ))}
        {species.length === 0 && (
          <div className="col-span-full py-12 text-center text-primary-500">No species found</div>
        )}
      </div>
    </div>
  );
}
