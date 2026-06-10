import { useState, useEffect, useRef, useCallback, useMemo } from "react";
import {
  getDetections,
  deleteDetection,
  getGroupedDetections,
  getGroupedDetectionsCount,
  deleteGroupedDetections,
  deleteAllDetections,
  getFrameDetections,
  getUploadSessions,
  deleteUploadSession,
  getDetectionsByFrame,
} from "../api/client";
import BehaviourBadge from "../components/BehaviourBadge";
import ConfidenceBar from "../components/ConfidenceBar";
import toast from "react-hot-toast";
import {
  Trash2,
  X,
  ChevronLeft,
  ChevronRight,
  Download,
  Eye,
  Folder,
  Calendar,
  Film,
  Image as ImageIcon,
  ArrowLeft,
  Loader2,
} from "lucide-react";

/* ── Helper: confidence row in tooltip ── */
const ConfRow = ({ label, value, color }) => {
  const bg = { amber: "bg-amber-400", blue: "bg-blue-400", green: "bg-green-400" }[color];
  const text = { amber: "text-amber-400", blue: "text-blue-400", green: "text-green-400" }[color];
  const pct = Math.round((value || 0) * 100);
  return (
    <div className="flex items-center gap-2 mb-1">
      <span className="text-gray-400 text-xs w-14">{label}</span>
      <div className="flex-1 bg-gray-700 rounded-full h-1.5">
        <div className={`${bg} h-1.5 rounded-full`} style={{ width: pct + "%" }} />
      </div>
      <span className={`${text} text-xs w-8 text-right`}>{pct}%</span>
    </div>
  );
};

/* ── Helper: species count bar ── */
const SPECIES_COLORS = {
  "Bar-headed Goose": "#66ff66",
  "Bramhiny Kite": "#ffa366",
  "Common Pochard": "#e066ff",
  "Common Shelduck": "#66a3ff",
  "Cotton Pygmy-Goose": "#66ff84",
  "Eurasian Wigeon": "#ff6666",
  "Ferruginous Duck": "#8466ff",
  "Gadwall": "#66ffe0",
  "Garganey": "#ffff66",
  "Graylag Goose": "#ff66c1",
  "Greater Spotted Eagle": "#66e0ff",
  "Greater White-fronted Goose": "#a3ff66",
  "Green-winged Teal": "#ff66ff",
  "Indian Spot-billed Duck": "#ffe066",
  "Knob-billed Duck": "#6666ff",
  "Lesser Whistling-Duck": "#66ffa3",
  "Mallard": "#ff8466",
  "Northern Pintail": "#6684ff",
  "Western Marsh Harrier": "#e0ff66",
  "Unknown_Bird": "#808080",
};

const SpeciesCountBar = ({ detections }) => {
  const counts = detections.reduce((acc, d) => {
    acc[d.species_name] = (acc[d.species_name] || 0) + 1;
    return acc;
  }, {});
  const sorted = Object.entries(counts).sort((a, b) => b[1] - a[1]);
  return (
    <div>
      <p className="text-xs text-green-400 font-semibold mb-2">Species Count — {detections.length} birds total</p>
      <div className="flex flex-wrap gap-2">
        {sorted.map(([sp, n]) => {
          const hex = SPECIES_COLORS[sp] || "#ffffff";
          return (
            <span
              key={sp}
              className="flex items-center gap-1.5 rounded-full pl-3 pr-1 py-1 text-xs border border-white/10"
              style={{ backgroundColor: `${hex}22` }}
            >
              <span className="font-semibold drop-shadow-md" style={{ color: hex }}>
                {sp}
              </span>
              <span
                className="text-gray-900 font-bold rounded-full px-2 py-0.5 text-xs shadow-sm"
                style={{ backgroundColor: hex }}
              >
                {n}
              </span>
            </span>
          );
        })}
      </div>
    </div>
  );
};

export default function Detections() {
  const [activeTab, setActiveTab] = useState("sessions"); // "sessions" or "frames"
  const [selectedSession, setSelectedSession] = useState(null);

  // Modal / Explorer states
  const [modal, setModal] = useState(null);
  const [frameDetections, setFrameDetections] = useState([]);
  const [sessionFrames, setSessionFrames] = useState([]);
  const [loadingFrames, setLoadingFrames] = useState(false);

  // Grouped detections states (All Frame Groups Tab)
  const [page, setPage] = useState(0);
  const [filters, setFilters] = useState({ species_name: "", behaviour: "", priority_only: false });
  const limit = 25;
  const [groupedData, setGroupedData] = useState([]);
  const [groupedTotal, setGroupedTotal] = useState(0);
  const [filterSpecies, setFilterSpecies] = useState("all");
  const [filterBehaviour, setFilterBehaviour] = useState("all");
  const [filterMinConf, setFilterMinConf] = useState(0);
  const [sortBy, setSortBy] = useState("time_new");

  // Upload sessions states
  const [sessions, setSessions] = useState([]);
  const [sessionsTotal, setSessionsTotal] = useState(0);
  const [sessionsPage, setSessionsPage] = useState(0);
  const sessionsLimit = 15;

  const fetchSessions = async () => {
    try {
      const { data } = await getUploadSessions({
        skip: sessionsPage * sessionsLimit,
        limit: sessionsLimit,
      });
      setSessions(data.items || []);
      setSessionsTotal(data.total || 0);
    } catch {
      toast.error("Failed to load upload sessions");
    }
  };

  useEffect(() => {
    if (activeTab === "sessions" && !selectedSession) {
      fetchSessions();
    }
  }, [sessionsPage, activeTab, selectedSession]);

  const handleExploreSession = async (session) => {
    setSelectedSession(session);
    setSessionFrames([]);
    setLoadingFrames(true);
    try {
      const { data } = await getDetectionsByFrame({ session_id: session.session_id, limit: 100 });
      setSessionFrames(data || []);
    } catch {
      toast.error("Failed to load session frames");
    } finally {
      setLoadingFrames(false);
    }
  };

  const handleDeleteSession = async (sessionId, filename) => {
    if (!window.confirm(`Are you sure you want to delete session "${filename}" and all its detections?`)) return;
    try {
      await deleteUploadSession(sessionId);
      toast.success("Session deleted successfully");
      fetchSessions();
    } catch {
      toast.error("Failed to delete session");
    }
  };

  // Grouped detections logic (Tab 2)
  const filteredGroups = useMemo(() => {
    let list = [...groupedData];
    if (filterSpecies !== "all") list = list.filter((g) => g.species_name === filterSpecies);
    if (filterBehaviour !== "all") list = list.filter((g) => (g.behaviours || []).includes(filterBehaviour));
    if (filterMinConf > 0)
      list = list.filter((g) => (g.max_confidence || g.avg_confidence || 0) * 100 >= filterMinConf);
    switch (sortBy) {
      case "conf_high":
        list.sort((a, b) => (b.max_confidence || 0) - (a.max_confidence || 0));
        break;
      case "conf_low":
        list.sort((a, b) => (a.max_confidence || 0) - (b.max_confidence || 0));
        break;
      case "species_az":
        list.sort((a, b) => a.species_name.localeCompare(b.species_name));
        break;
      case "species_za":
        list.sort((a, b) => b.species_name.localeCompare(a.species_name));
        break;
      case "time_new":
        list.sort((a, b) => new Date(b.timestamp) - new Date(a.timestamp));
        break;
      case "time_old":
        list.sort((a, b) => new Date(a.timestamp) - new Date(b.timestamp));
        break;
    }
    return list;
  }, [groupedData, filterSpecies, filterBehaviour, filterMinConf, sortBy]);

  const speciesOptions = useMemo(() => [...new Set(groupedData.map((g) => g.species_name))].sort(), [groupedData]);
  const behaviourOptions = useMemo(() => {
    const bSet = new Set();
    groupedData.forEach((g) => (g.behaviours || []).forEach((b) => bSet.add(b)));
    return [...bSet].sort();
  }, [groupedData]);

  const filtersActive =
    filterSpecies !== "all" || filterBehaviour !== "all" || filterMinConf > 0 || sortBy !== "time_new";
  const resetFilters = () => {
    setFilterSpecies("all");
    setFilterBehaviour("all");
    setFilterMinConf(0);
    setSortBy("time_new");
  };

  const fetchGrouped = async () => {
    try {
      const params = { skip: page * limit, limit, ...filters };
      if (!params.species_name) delete params.species_name;
      if (!params.behaviour) delete params.behaviour;
      if (!params.priority_only) delete params.priority_only;
      const [res, countRes] = await Promise.all([getGroupedDetections(params), getGroupedDetectionsCount(params)]);
      setGroupedData(res.data || []);
      setGroupedTotal(countRes.data?.total || 0);
    } catch {
      toast.error("Failed to load grouped detections");
    }
  };

  useEffect(() => {
    if (activeTab === "frames") {
      fetchGrouped();
    }
  }, [page, filters, activeTab]);

  const handleDeleteGroup = async (sessionId, frameNumber, speciesName) => {
    try {
      await deleteGroupedDetections(sessionId, frameNumber, speciesName);
      toast.success(`Deleted ${speciesName} records from frame ${frameNumber}`);
      fetchGrouped();
    } catch {
      toast.error("Delete failed");
    }
  };

  const handleDeleteAll = async () => {
    if (
      !window.confirm(
        "Are you sure you want to delete ALL detections and upload sessions? This cannot be undone."
      )
    )
      return;
    try {
      const { data } = await deleteAllDetections();
      toast.success(`Deleted ${data.detections_deleted} detections and ${data.sessions_deleted} sessions`);
      if (activeTab === "sessions") fetchSessions();
      else fetchGrouped();
    } catch {
      toast.error("Delete all failed");
    }
  };

  const openModal = async (d) => {
    setModal(d);
    setFrameDetections([]);
    try {
      const res = await getFrameDetections({
        session_id: d.session_id,
        frame_number: d.frame_number,
        limit: 500,
      });
      setFrameDetections(res.data || []);
    } catch {
      /* silent */
    }
  };

  const closeModal = () => {
    setModal(null);
    setFrameDetections([]);
  };

  const downloadExcel = (sessionId, frameNumber) => {
    let url = `/api/v1/detections/export/excel?session_id=${sessionId}`;
    if (frameNumber !== undefined && frameNumber !== null) url += `&frame_number=${frameNumber}`;
    const link = document.createElement("a");
    link.href = url;
    link.download = `PakshiDrishti_${sessionId.slice(0, 8)}_frame${frameNumber ?? "all"}.xlsx`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const totalPages = Math.ceil(groupedTotal / limit);
  const sessionTotalPages = Math.ceil(sessionsTotal / sessionsLimit);

  return (
    <div className="space-y-6 animate-fade-in">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-2xl font-display font-bold text-white">
            {selectedSession ? "Explore Upload" : "Detections"}
          </h2>
          <p className="text-primary-400 text-sm">
            {selectedSession
              ? `Flight drone footage analysis for ${selectedSession.file_name}`
              : activeTab === "sessions"
              ? `${sessionsTotal} uploaded videos/images`
              : `${groupedTotal} species groups detected`}
          </p>
        </div>
        {!selectedSession && (
          <button
            onClick={handleDeleteAll}
            className="flex items-center gap-2 px-4 py-2 text-sm rounded-lg bg-red-500/15 text-red-400 hover:bg-red-500/25 transition-colors border border-red-500/20"
          >
            <Trash2 size={16} /> Delete All
          </button>
        )}
      </div>

      {/* Main Tabs (only show when not exploring a session) */}
      {!selectedSession && (
        <div className="flex border-b border-primary-700/40">
          <button
            onClick={() => setActiveTab("sessions")}
            className={`flex items-center gap-2 px-6 py-3 font-display font-semibold text-sm border-b-2 transition-all ${
              activeTab === "sessions"
                ? "border-accent-500 text-accent-400"
                : "border-transparent text-primary-400 hover:text-primary-200"
            }`}
          >
            <Folder size={16} /> Upload Sessions
          </button>
          <button
            onClick={() => setActiveTab("frames")}
            className={`flex items-center gap-2 px-6 py-3 font-display font-semibold text-sm border-b-2 transition-all ${
              activeTab === "frames"
                ? "border-accent-500 text-accent-400"
                : "border-transparent text-primary-400 hover:text-primary-200"
            }`}
          >
            <BehaviourBadge behaviour="soaring" /> All Frame Groups
          </button>
        </div>
      )}

      {/* ── SESSION EXPLORER DETAIL VIEW ── */}
      {selectedSession ? (
        <div className="space-y-6">
          {/* Back button */}
          <div className="flex items-center justify-between">
            <button
              onClick={() => setSelectedSession(null)}
              className="flex items-center gap-2 text-sm text-primary-300 hover:text-white transition-colors bg-primary-800/40 border border-primary-700/50 rounded-lg px-3 py-1.5"
            >
              <ArrowLeft size={16} /> Back to Sessions
            </button>
            <div className="flex gap-2">
              <button
                onClick={() => downloadExcel(selectedSession.session_id)}
                className="flex items-center gap-2 text-sm text-green-400 border border-green-700 rounded-lg px-3 py-1.5 hover:bg-green-900/30"
              >
                <Download size={15} /> Export Session Excel
              </button>
              <button
                onClick={() => handleDeleteSession(selectedSession.session_id, selectedSession.file_name)}
                className="flex items-center gap-2 text-sm text-red-400 border border-red-900/50 rounded-lg px-3 py-1.5 hover:bg-red-900/30"
              >
                <Trash2 size={15} /> Delete Session
              </button>
            </div>
          </div>

          {/* Session Overview Card */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-6 bg-primary-800/40 border border-primary-700/30 rounded-2xl p-5 backdrop-blur-sm">
            <div className="space-y-2">
              <div className="flex items-center gap-2 text-primary-300">
                {selectedSession.file_type === "video" ? <Film size={18} /> : <ImageIcon size={18} />}
                <span className="text-xs uppercase tracking-wider font-bold">Metadata</span>
              </div>
              <h3 className="text-lg font-bold text-white truncate">{selectedSession.file_name}</h3>
              <p className="text-xs text-primary-400 flex items-center gap-1.5">
                <Calendar size={13} />
                {selectedSession.uploaded_at ? new Date(selectedSession.uploaded_at).toLocaleString() : "—"}
              </p>
              <p className="text-xs text-primary-400">
                Frames: <strong className="text-primary-200">{selectedSession.processed_frames}</strong> /{" "}
                {selectedSession.total_frames} ({selectedSession.status})
              </p>
            </div>

            <div className="space-y-2">
              <div className="flex items-center gap-2 text-accent-400">
                <BehaviourBadge behaviour="soaring" />
                <span className="text-xs uppercase tracking-wider font-bold">Counts</span>
              </div>
              <p className="text-3xl font-display font-black text-white">
                {selectedSession.estimated_birds ?? selectedSession.detections_count}
              </p>
              <p className="text-xs text-primary-400">
                {selectedSession.file_type === "video"
                  ? "Estimated unique birds (median frame count)"
                  : "Total bird detections in image"}
              </p>
            </div>

            <div className="space-y-2">
              <div className="flex items-center gap-2 text-green-400">
                <span className="text-xs uppercase tracking-wider font-bold">Species Distribution</span>
              </div>
              <div className="flex flex-wrap gap-1.5 max-h-[80px] overflow-y-auto pr-1">
                {Object.entries(selectedSession.video_species_summary || {}).map(([sp, count]) => {
                  const color = SPECIES_COLORS[sp] || "#ffffff";
                  return (
                    <span
                      key={sp}
                      className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-primary-900/60 text-xs border border-white/5 font-medium"
                      style={{ color }}
                    >
                      {sp}: <strong className="text-white font-bold ml-0.5">{count}</strong>
                    </span>
                  );
                })}
                {Object.keys(selectedSession.video_species_summary || {}).length === 0 && (
                  <p className="text-xs text-primary-500 italic">No species detected</p>
                )}
              </div>
            </div>
          </div>

          {/* Frames Gallery */}
          <div className="space-y-4">
            <h3 className="text-lg font-bold text-white">Frames with Detections</h3>

            {loadingFrames ? (
              <div className="flex flex-col items-center justify-center py-20 gap-3">
                <Loader2 className="w-8 h-8 text-accent-400 animate-spin" />
                <p className="text-sm text-primary-400">Scanning session database for frames...</p>
              </div>
            ) : sessionFrames.length === 0 ? (
              <div className="text-center py-16 bg-primary-800/20 rounded-2xl border border-dashed border-primary-700/50">
                <p className="text-primary-500 text-sm">No frames contain bird detections in this session.</p>
              </div>
            ) : (
              <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-6">
                {sessionFrames.map((frame) => (
                  <div
                    key={frame.frame_number}
                    className="bg-primary-800/40 rounded-xl overflow-hidden border border-primary-700/50 hover:border-accent-500/50 hover:bg-primary-800/60 transition-all flex flex-col group shadow-md"
                  >
                    {/* Thumbnail Container */}
                    <div className="relative aspect-video bg-black overflow-hidden flex items-center justify-center">
                      {frame.image_path ? (
                        <img
                          src={`/static/${frame.image_path}`}
                          alt={`Frame ${frame.frame_number}`}
                          className="object-cover w-full h-full group-hover:scale-105 transition-transform duration-300"
                          loading="lazy"
                        />
                      ) : (
                        <span className="text-primary-500 text-xs font-mono">No Image</span>
                      )}
                      <div className="absolute top-2 left-2 px-2 py-0.5 rounded bg-black/60 backdrop-blur-sm text-[11px] font-mono text-white">
                        Frame {frame.frame_number}
                      </div>
                      <div className="absolute top-2 right-2 px-2 py-0.5 rounded bg-green-500/20 text-green-400 text-[11px] font-bold border border-green-500/30 backdrop-blur-sm">
                        {frame.bird_count} {frame.bird_count === 1 ? "bird" : "birds"}
                      </div>
                    </div>
                    {/* Frame Details */}
                    <div className="p-3.5 flex-1 flex flex-col justify-between space-y-3">
                      {/* Species counts in this frame */}
                      <div className="space-y-1">
                        <p className="text-[10px] text-primary-400 uppercase tracking-wider font-semibold">
                          Detected Species
                        </p>
                        <div className="flex flex-wrap gap-1">
                          {Object.entries(frame.species_summary || {}).map(([sp, count]) => {
                            const color = SPECIES_COLORS[sp] || "#ffffff";
                            return (
                              <span
                                key={sp}
                                className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-gray-900/60 text-xs border border-white/5"
                                style={{ color }}
                              >
                                {sp}: <span className="font-bold text-white">{count}</span>
                              </span>
                            );
                          })}
                        </div>
                      </div>
                      <button
                        onClick={() => openModal(frame)}
                        className="w-full flex items-center justify-center gap-1.5 py-1.5 text-xs font-medium rounded-lg bg-accent-500/15 text-accent-400 border border-accent-500/20 group-hover:bg-accent-500/25 transition-colors"
                      >
                        <Eye size={12} /> Inspect Frame
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      ) : activeTab === "sessions" ? (
        /* ── TAB 1: UPLOAD SESSIONS LIST ── */
        <div className="space-y-4">
          <div className="bg-primary-800/50 backdrop-blur-sm rounded-2xl border border-primary-700/30 overflow-hidden">
            <div className="overflow-x-auto w-full">
              <table className="w-full text-sm">
                <thead>
                  <tr className="text-primary-400 text-xs uppercase border-b border-primary-700/30">
                    <th className="text-left py-3 px-4">Footage / Upload Name</th>
                    <th className="text-left py-3 px-4">Type</th>
                    <th className="text-left py-3 px-4">Upload Date</th>
                    <th className="text-left py-3 px-4">Est. Birds</th>
                    <th className="text-left py-3 px-4">Species Detected</th>
                    <th className="text-left py-3 px-4">Status</th>
                    <th className="text-center py-3 px-4 w-28">Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {sessions.map((s) => (
                    <tr key={s.session_id} className="border-b border-primary-700/20 hover:bg-primary-700/20 transition-colors">
                      <td className="py-3 px-4 text-white font-medium max-w-xs truncate" title={s.file_name}>
                        {s.file_name}
                      </td>
                      <td className="py-3 px-4">
                        <span
                          className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-xs font-bold ${
                            s.file_type === "video"
                              ? "bg-blue-500/10 text-blue-400 border border-blue-500/20"
                              : "bg-amber-500/10 text-amber-400 border border-amber-500/20"
                          }`}
                        >
                          {s.file_type === "video" ? <Film size={12} /> : <ImageIcon size={12} />}
                          <span className="capitalize">{s.file_type}</span>
                        </span>
                      </td>
                      <td className="py-3 px-4 text-primary-400">
                        {s.uploaded_at ? new Date(s.uploaded_at).toLocaleString() : "—"}
                      </td>
                      <td className="py-3 px-4">
                        <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-xs font-bold bg-green-500/20 text-green-400 border border-green-500/30">
                          {s.estimated_birds ?? s.detections_count}
                        </span>
                      </td>
                      <td className="py-3 px-4 max-w-sm">
                        <div className="flex flex-wrap gap-1 max-h-[50px] overflow-y-auto">
                          {Object.entries(s.video_species_summary || {}).map(([sp, count]) => {
                            const color = SPECIES_COLORS[sp] || "#ffffff";
                            return (
                              <span
                                key={sp}
                                className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-gray-900/60 text-xs border border-white/5"
                                style={{ color }}
                              >
                                {sp}: <span className="font-bold text-white">{count}</span>
                              </span>
                            );
                          })}
                          {Object.keys(s.video_species_summary || {}).length === 0 && (
                            <span className="text-xs text-primary-500 italic">No birds</span>
                          )}
                        </div>
                      </td>
                      <td className="py-3 px-4">
                        <span
                          className={`text-xs font-medium px-2 py-0.5 rounded ${
                            s.status === "done"
                              ? "bg-green-500/10 text-green-400 border border-green-500/20"
                              : s.status === "processing"
                              ? "bg-yellow-500/10 text-yellow-400 border border-yellow-500/20"
                              : "bg-red-500/10 text-red-400 border border-red-500/20"
                          }`}
                        >
                          {s.status}
                        </span>
                      </td>
                      <td className="py-3 px-4">
                        <div className="flex items-center justify-center gap-1.5">
                          <button
                            onClick={() => handleExploreSession(s)}
                            className="flex items-center gap-1 px-2.5 py-1 text-xs rounded-md bg-accent-500/15 text-accent-400 hover:bg-accent-500/25 transition-colors"
                            title="Explore Detections"
                          >
                            <Eye size={13} /> Explore
                          </button>
                          <button
                            onClick={() => downloadExcel(s.session_id)}
                            className="flex items-center gap-1 px-2.5 py-1 text-xs rounded-md bg-green-500/15 text-green-400 hover:bg-green-500/25 transition-colors"
                            title="Download Excel"
                          >
                            <Download size={13} /> Excel
                          </button>
                          <button
                            onClick={() => handleDeleteSession(s.session_id, s.file_name)}
                            className="text-primary-500 hover:text-red-400 transition-colors p-1 ml-1"
                            title="Delete Session"
                          >
                            <Trash2 size={14} />
                          </button>
                        </div>
                      </td>
                    </tr>
                  ))}
                  {sessions.length === 0 && (
                    <tr>
                      <td colSpan={7} className="py-12 text-center text-primary-500">
                        No upload sessions found. Use the Upload page to process video footage.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </div>

          {/* Pagination */}
          {sessionTotalPages > 1 && (
            <div className="flex items-center justify-center gap-4 pt-2">
              <button
                onClick={() => setSessionsPage(Math.max(0, sessionsPage - 1))}
                disabled={sessionsPage === 0}
                className="flex items-center gap-1 text-sm text-primary-300 hover:text-white disabled:opacity-40 transition-colors"
              >
                <ChevronLeft size={16} /> Prev
              </button>
              <span className="text-sm text-primary-400 font-medium">
                Page {sessionsPage + 1} of {sessionTotalPages}
              </span>
              <button
                onClick={() => setSessionsPage(Math.min(sessionTotalPages - 1, sessionsPage + 1))}
                disabled={sessionsPage >= sessionTotalPages - 1}
                className="flex items-center gap-1 text-sm text-primary-300 hover:text-white disabled:opacity-40 transition-colors"
              >
                Next <ChevronRight size={16} />
              </button>
            </div>
          )}
        </div>
      ) : (
        /* ── TAB 2: DETAILED FRAME GROUPS (LEGACY TABLE) ── */
        <div className="space-y-6">
          {/* Filter Bar */}
          <div className="flex flex-wrap items-center gap-3 p-3 bg-primary-800/40 rounded-lg border border-primary-700/50">
            <input
              placeholder="Search db..."
              value={filters.species_name}
              onChange={(e) => {
                setFilters({ ...filters, species_name: e.target.value });
                setPage(0);
              }}
              className="bg-primary-800/60 border border-primary-700/40 rounded-lg px-3 py-1.5 text-sm text-white placeholder-primary-500 focus:outline-none focus:border-accent-500/50 w-32"
            />
            <div className="h-6 w-px bg-primary-700/50 mx-1"></div>
            <div className="flex items-center gap-2">
              <label className="text-xs text-primary-300">Species</label>
              <select
                value={filterSpecies}
                onChange={(e) => setFilterSpecies(e.target.value)}
                className="text-sm bg-primary-700 text-white rounded px-2 py-1 border border-primary-600 focus:border-accent-500 outline-none"
              >
                <option value="all">All</option>
                {speciesOptions.map((s) => (
                  <option key={s} value={s}>
                    {s}
                  </option>
                ))}
              </select>
            </div>
            <div className="flex items-center gap-2">
              <label className="text-xs text-primary-300">Behaviour</label>
              <select
                value={filterBehaviour}
                onChange={(e) => setFilterBehaviour(e.target.value)}
                className="text-sm bg-primary-700 text-white rounded px-2 py-1 border border-primary-600 focus:border-accent-500 outline-none"
              >
                <option value="all">All</option>
                {behaviourOptions.map((b) => (
                  <option key={b} value={b}>
                    {b.replace(/_/g, " ")}
                  </option>
                ))}
              </select>
            </div>
            <div className="flex items-center gap-2">
              <label className="text-xs text-primary-300 whitespace-nowrap">Min Conf</label>
              <input
                type="range"
                min={0}
                max={100}
                step={5}
                value={filterMinConf}
                onChange={(e) => setFilterMinConf(Number(e.target.value))}
                className="w-24 accent-accent-500"
              />
              <span className="text-xs text-accent-400 w-8">
                {filterMinConf > 0 ? `${filterMinConf}%` : "Any"}
              </span>
            </div>
            <div className="flex items-center gap-2">
              <label className="text-xs text-primary-300">Sort by</label>
              <select
                value={sortBy}
                onChange={(e) => setSortBy(e.target.value)}
                className="text-sm bg-primary-700 text-white rounded px-2 py-1 border border-primary-600 focus:border-accent-500 outline-none"
              >
                <option value="time_new">Newest First</option>
                <option value="time_old">Oldest First</option>
                <option value="conf_high">Highest Confidence</option>
                <option value="conf_low">Lowest Confidence</option>
                <option value="species_az">Species A-Z</option>
              </select>
            </div>
            <label className="flex items-center gap-1.5 text-xs text-primary-300 cursor-pointer ml-1">
              <input
                type="checkbox"
                checked={filters.priority_only}
                onChange={(e) => {
                  setFilters({ ...filters, priority_only: e.target.checked });
                  setPage(0);
                }}
                className="accent-accent-500 w-3.5 h-3.5"
              />
              Priority stars only
            </label>
            {filtersActive && (
              <button
                onClick={resetFilters}
                className="text-xs text-red-400 hover:text-red-300 border border-red-800 rounded px-2 py-1 hover:bg-red-900/30 transition-colors ml-auto"
              >
                ✕ Clear
              </button>
            )}
          </div>

          {/* Table */}
          <div className="bg-primary-800/50 backdrop-blur-sm rounded-2xl border border-primary-700/30 overflow-hidden">
            <div className="overflow-x-auto max-h-[65vh] overflow-y-auto w-full">
              <table className="w-full text-sm">
                <thead>
                  <tr className="text-primary-400 text-xs uppercase border-b border-primary-700/30">
                    <th className="text-left py-3 px-4">Species</th>
                    <th className="text-left py-3 px-4">Count</th>
                    <th className="text-left py-3 px-4">Behaviours</th>
                    <th className="text-left py-3 px-4">Avg Conf</th>
                    <th className="text-left py-3 px-4">Zone</th>
                    <th className="text-left py-3 px-4">Time</th>
                    <th className="text-left py-3 px-4 w-28">Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredGroups.map((g, i) => (
                    <tr
                      key={`${g.session_id}-${g.frame_number}-${g.species_name}-${i}`}
                      className="border-b border-primary-700/20 hover:bg-primary-700/20 transition-colors"
                    >
                      <td className="py-3 px-4 text-white font-medium">
                        {g.is_priority_species && <span className="text-accent-400 mr-1">★</span>}
                        {g.species_name}
                      </td>
                      <td className="py-3 px-4">
                        <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-xs font-bold bg-green-500/20 text-green-400 border border-green-500/30">
                          {g.count} {g.count === 1 ? "bird" : "birds"}
                        </span>
                      </td>
                      <td className="py-3 px-4">
                        <div className="flex flex-wrap gap-1">
                          {(g.behaviours || []).map((b) => (
                            <BehaviourBadge key={b} behaviour={b} />
                          ))}
                        </div>
                      </td>
                      <td className="py-3 px-4 w-36">
                        <ConfidenceBar value={g.avg_confidence} />
                      </td>
                      <td className="py-3 px-4 text-primary-400">{g.zone}</td>
                      <td className="py-3 px-4 text-primary-400">
                        {g.timestamp ? new Date(g.timestamp).toLocaleString() : "—"}
                      </td>
                      <td className="py-3 px-4">
                        <div className="flex items-center gap-1.5">
                          <button
                            onClick={() => openModal(g)}
                            className="flex items-center gap-1 px-2 py-1 text-xs rounded-md bg-accent-500/15 text-accent-400 hover:bg-accent-500/25 transition-colors"
                            title="See Frame"
                          >
                            <Eye size={13} /> Frame
                          </button>
                          <button
                            onClick={() => downloadExcel(g.session_id, g.frame_number)}
                            className="flex items-center gap-1 px-2 py-1 text-xs rounded-md bg-green-500/15 text-green-400 hover:bg-green-500/25 transition-colors"
                            title="Download Excel"
                          >
                            <Download size={13} /> Excel
                          </button>
                          <button
                            onClick={() => handleDeleteGroup(g.session_id, g.frame_number, g.species_name)}
                            className="text-primary-500 hover:text-red-400 transition-colors p-1 ml-1"
                            title="Delete Group"
                          >
                            <Trash2 size={14} />
                          </button>
                        </div>
                      </td>
                    </tr>
                  ))}
                  {filteredGroups.length === 0 && (
                    <tr>
                      <td colSpan={7} className="py-12 text-center text-primary-500">
                        No matching detections found
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </div>

          {/* Pagination */}
          {totalPages > 1 && (
            <div className="flex items-center justify-center gap-4 pt-2">
              <button
                onClick={() => setPage(Math.max(0, page - 1))}
                disabled={page === 0}
                className="flex items-center gap-1 text-sm text-primary-300 hover:text-white disabled:opacity-40 transition-colors"
              >
                <ChevronLeft size={16} /> Prev
              </button>
              <span className="text-sm text-primary-400">
                Page {page + 1} of {totalPages}
              </span>
              <button
                onClick={() => setPage(Math.min(totalPages - 1, page + 1))}
                disabled={page >= totalPages - 1}
                className="flex items-center gap-1 text-sm text-primary-300 hover:text-white disabled:opacity-40 transition-colors"
              >
                Next <ChevronRight size={16} />
              </button>
            </div>
          )}
        </div>
      )}

      {/* ── MODAL — Canvas-based zoom-aware tooltips ── */}
      {modal && (
        <DetectionModal
          detection={modal}
          frameDetections={frameDetections}
          onClose={closeModal}
          downloadExcel={downloadExcel}
        />
      )}
    </div>
  );
}

/* ══════════════════════════════════════════════════════════
   DetectionModal — Canvas overlay with zoom-aware tooltips
   ══════════════════════════════════════════════════════════ */
function DetectionModal({ detection, frameDetections, onClose, downloadExcel }) {
  const containerRef = useRef(null);
  const imgRef = useRef(null);
  const canvasRef = useRef(null);

  const [scale, setScale] = useState(1);
  const [offset, setOffset] = useState({ x: 0, y: 0 });
  const [isDragging, setIsDragging] = useState(false);
  const dragStartRef = useRef({ x: 0, y: 0 });
  const [imgNatural, setImgNatural] = useState({ w: 0, h: 0 });
  const [imgDisplay, setImgDisplay] = useState({ w: 0, h: 0 });
  const [tooltip, setTooltip] = useState(null);

  const onImgLoad = (e) => {
    const img = e.target;
    setImgNatural({ w: img.naturalWidth, h: img.naturalHeight });
    setImgDisplay({ w: img.clientWidth, h: img.clientHeight });
    if (canvasRef.current) {
      canvasRef.current.width = img.clientWidth;
      canvasRef.current.height = img.clientHeight;
    }
  };

  // Convert mouse position (relative to container) → original image pixel coords
  const mouseToImageCoords = useCallback(
    (mouseX, mouseY) => {
      const imgX = (mouseX - offset.x) / scale;
      const imgY = (mouseY - offset.y) / scale;
      if (!imgDisplay.w || !imgNatural.w) return { x: 0, y: 0 };
      return {
        x: imgX * (imgNatural.w / imgDisplay.w),
        y: imgY * (imgNatural.h / imgDisplay.h),
      };
    },
    [offset, scale, imgDisplay, imgNatural]
  );

  // Find which detection bbox contains the point
  const findDetectionAtPoint = useCallback(
    (imgX, imgY) => {
      for (const det of frameDetections) {
        if (!det.bbox || det.bbox.length < 4) continue;
        const [x1, y1, x2, y2] = det.bbox;
        if (imgX >= x1 - 4 && imgX <= x2 + 4 && imgY >= y1 - 4 && imgY <= y2 + 4) return det;
      }
      return null;
    },
    [frameDetections]
  );

  // Draw green highlight on canvas around hovered bird
  const drawHighlight = useCallback(
    (det) => {
      if (!canvasRef.current || !imgDisplay.w) return;
      const ctx = canvasRef.current.getContext("2d");
      ctx.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height);
      if (!det || !det.bbox) return;
      const [x1, y1, x2, y2] = det.bbox;
      const sx = imgDisplay.w / imgNatural.w;
      const sy = imgDisplay.h / imgNatural.h;
      const dx1 = x1 * sx,
        dy1 = y1 * sy,
        dx2 = x2 * sx,
        dy2 = y2 * sy;
      ctx.strokeStyle = "rgba(74, 222, 128, 1)";
      ctx.lineWidth = 2.5;
      ctx.shadowColor = "rgba(74, 222, 128, 0.8)";
      ctx.shadowBlur = 8;
      ctx.strokeRect(dx1, dy1, dx2 - dx1, dy2 - dy1);
      ctx.shadowBlur = 0;
    },
    [imgDisplay, imgNatural]
  );

  const onMouseMove = useCallback(
    (e) => {
      if (!containerRef.current) return;
      const rect = containerRef.current.getBoundingClientRect();
      const mouseX = e.clientX - rect.left;
      const mouseY = e.clientY - rect.top;

      // Handle dragging
      if (isDragging) {
        setOffset({ x: e.clientX - dragStartRef.current.x, y: e.clientY - dragStartRef.current.y });
        setTooltip(null);
        return;
      }

      const { x: imgX, y: imgY } = mouseToImageCoords(mouseX, mouseY);
      const det = findDetectionAtPoint(imgX, imgY);
      drawHighlight(det);

      if (det) {
        const cw = containerRef.current?.clientWidth || 800;
        const ch = containerRef.current?.clientHeight || 600;
        const tooltipW = 195;
        const tooltipH = 160; // approximate tooltip height

        // Horizontal: prefer right of cursor, flip left if near right edge
        let tipX = mouseX + 15;
        if (tipX + tooltipW > cw) {
          tipX = mouseX - tooltipW - 15;
        }
        tipX = Math.max(4, tipX);

        // Vertical: prefer above cursor for bottom birds, below for top birds
        let tipY;
        if (mouseY + tooltipH + 10 > ch) {
          // Near bottom — show tooltip ABOVE the cursor
          tipY = mouseY - tooltipH - 10;
        } else {
          tipY = mouseY - 10;
        }
        tipY = Math.max(4, tipY);

        setTooltip({ det, x: tipX, y: tipY });
      } else {
        setTooltip(null);
      }
    },
    [isDragging, mouseToImageCoords, findDetectionAtPoint, drawHighlight]
  );

  const onMouseLeave = () => {
    setTooltip(null);
    setIsDragging(false);
    if (canvasRef.current) {
      const ctx = canvasRef.current.getContext("2d");
      ctx.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height);
    }
  };

  const onWheel = useCallback(
    (e) => {
      e.preventDefault();
      if (!containerRef.current) return;
      const rect = containerRef.current.getBoundingClientRect();
      const mouseX = e.clientX - rect.left;
      const mouseY = e.clientY - rect.top;
      const zoomFactor = e.deltaY < 0 ? 1.15 : 0.87;
      const newScale = Math.min(Math.max(scale * zoomFactor, 0.5), 10);
      const newOffsetX = mouseX - (mouseX - offset.x) * (newScale / scale);
      const newOffsetY = mouseY - (mouseY - offset.y) * (newScale / scale);
      setScale(newScale);
      setOffset({ x: newOffsetX, y: newOffsetY });
      setTooltip(null);
    },
    [scale, offset]
  );

  const onMouseDown = (e) => {
    if (e.button !== 0) return;
    setIsDragging(true);
    dragStartRef.current = { x: e.clientX - offset.x, y: e.clientY - offset.y };
  };

  const onMouseUp = () => setIsDragging(false);

  const resetZoom = () => {
    setScale(1);
    setOffset({ x: 0, y: 0 });
    setTooltip(null);
  };

  useEffect(() => {
    if (!canvasRef.current || !imgDisplay.w) return;
    canvasRef.current.width = imgDisplay.w;
    canvasRef.current.height = imgDisplay.h;
  }, [imgDisplay]);

  return (
    <div
      className="fixed inset-0 bg-black/85 z-50 flex items-center justify-center p-4"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="bg-primary-900 rounded-xl w-full max-w-5xl max-h-[92vh] flex flex-col overflow-hidden border border-primary-700/50">
        {/* Header */}
        <div className="flex justify-between items-center px-4 py-3 border-b border-primary-700/50">
          <div>
            <h2 className="text-white font-bold text-base">
              Frame {detection.frame_number} — {frameDetections.length} birds detected
            </h2>
            <p className="text-primary-400 text-xs mt-0.5 animate-pulse">
              Scroll to zoom • Drag to pan • Hover over birds for details
            </p>
          </div>
          <div className="flex gap-2">
            {scale !== 1 && (
              <button
                onClick={resetZoom}
                className="text-xs text-primary-300 border border-primary-600 rounded px-2 py-1 hover:bg-primary-700"
              >
                Reset {Math.round(scale * 100)}%
              </button>
            )}
            <button onClick={onClose} className="text-white text-xl leading-none hover:text-red-400 px-2">
              ✕
            </button>
          </div>
        </div>

        {/* Image + Canvas container */}
        <div
          ref={containerRef}
          className="relative flex-1 overflow-hidden bg-black select-none"
          style={{ cursor: isDragging ? "grabbing" : "crosshair", minHeight: 300 }}
          onWheel={onWheel}
          onMouseDown={onMouseDown}
          onMouseUp={onMouseUp}
          onMouseMove={onMouseMove}
          onMouseLeave={onMouseLeave}
        >
          {/* Image with zoom/pan transform */}
          <img
            ref={imgRef}
            src={`/static/${detection.image_path}`}
            alt="Annotated frame"
            draggable={false}
            onLoad={onImgLoad}
            className="block max-w-full"
            style={{
              transform: `translate(${offset.x}px, ${offset.y}px) scale(${scale})`,
              transformOrigin: "0 0",
              userSelect: "none",
              pointerEvents: "none",
            }}
          />

          {/* Canvas overlay — SAME transform as image, draws highlight boxes */}
          <canvas
            ref={canvasRef}
            style={{
              position: "absolute",
              top: 0,
              left: 0,
              transform: `translate(${offset.x}px, ${offset.y}px) scale(${scale})`,
              transformOrigin: "0 0",
              pointerEvents: "none",
            }}
          />

          {/* Tooltip — positioned in screen space (NOT transformed) */}
          {tooltip && (
            <div
              className="absolute z-30 pointer-events-none bg-gray-950/96 border border-green-500/70 rounded-lg p-2.5 shadow-xl min-w-[175px]"
              style={{ left: tooltip.x, top: tooltip.y }}
            >
              <div className="font-bold text-green-400 text-sm mb-2">
                {tooltip.det.is_priority_species && <span className="text-amber-400 mr-1">★</span>}
                {tooltip.det.species_name}
              </div>
              <ConfRow label="Species" value={tooltip.det.species_confidence} color="amber" />
              <div className="flex items-center gap-2 mb-1">
                <span className="text-gray-400 text-xs w-14">Behav.</span>
                <BehaviourBadge behaviour={tooltip.det.behaviour} />
              </div>
              <ConfRow label="Beh. conf" value={tooltip.det.behaviour_confidence} color="blue" />
              <ConfRow label="Fused" value={tooltip.det.combined_confidence} color="green" />
              <div className="text-gray-600 text-xs mt-1.5 pt-1.5 border-t border-gray-700">
                Bird ID: {tooltip.det.bird_id} · {tooltip.det.zone}
              </div>
            </div>
          )}
        </div>

        {/* Species count bar */}
        {frameDetections.length > 0 && (
          <div className="px-4 py-3 border-t border-primary-700/50">
            <SpeciesCountBar detections={frameDetections} />
          </div>
        )}

        {/* Download button */}
        {detection.session_id && (
          <div className="px-4 pb-3">
            <button
              onClick={() => downloadExcel(detection.session_id, detection.frame_number)}
              className="flex items-center gap-2 text-sm text-green-400 border border-green-700 rounded-lg px-3 py-2 hover:bg-green-900/30"
            >
              <Download size={16} /> Download Excel Report
            </button>
          </div>
        )}
      </div>
    </div>
  );
}

