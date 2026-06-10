import { useState, useEffect } from "react";
import toast from "react-hot-toast";
import { uploadFile, getUploadStatus } from "../api/client";
import UploadZone from "../components/UploadZone";
import { CheckCircle, AlertCircle, Loader2, Download, Zap, Eye } from "lucide-react";

export default function Upload() {
  const [session, setSession] = useState(null);
  const [status, setStatus] = useState(null);
  const [mode, setMode] = useState("fast");

  const handleUpload = async (file, onProgress) => {
    const form = new FormData();
    form.append("file", file);
    try {
      const { data } = await uploadFile(form, mode, onProgress);
      setSession(data);
      toast.success(`Upload started — ${data.file_name}`);
    } catch (e) {
      const msg = e.response?.data?.detail || "Upload failed";
      toast.error(msg);
    }
  };

  const downloadSessionExcel = (sessionId) => {
    const url = `/api/v1/detections/export/excel?session_id=${sessionId}`;
    const link = document.createElement("a");
    link.href = url;
    link.download = `PakshiDrishti_${sessionId.slice(0, 8)}_all.xlsx`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  // Poll status
  useEffect(() => {
    if (!session?.session_id) return;
    const poll = setInterval(async () => {
      try {
        const { data } = await getUploadStatus(session.session_id);
        setStatus(data);
        if (["done", "done_with_errors", "error"].includes(data.status)) {
          clearInterval(poll);
          if (data.status === "done") toast.success(`Processed! ${data.detections_count} detections found.`);
          if (data.status === "error") toast.error(data.error_message || "Processing failed");
          if (data.status === "done_with_errors") toast.error(data.error_message);
        }
      } catch {
        clearInterval(poll);
      }
    }, 3000);
    return () => clearInterval(poll);
  }, [session]);

  return (
    <div className="space-y-6 animate-fade-in">
      <div>
        <h2 className="text-2xl font-display font-bold text-white">Upload Footage</h2>
        <p className="text-primary-400 text-sm">Upload drone images or videos for AI analysis</p>
      </div>

      {/* Analysis Mode Options */}
      <div className="bg-primary-800/40 rounded-2xl p-5 border border-primary-700/30 space-y-3">
        <label className="text-sm font-semibold text-primary-200">Select Analysis Mode</label>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <button
            onClick={() => setMode("fast")}
            className={`flex items-start gap-4 p-4 rounded-xl text-left border transition-all ${
              mode === "fast"
                ? "border-accent-500/80 bg-accent-500/10 shadow-lg shadow-accent-500/5"
                : "border-primary-700/50 bg-primary-800/30 hover:border-primary-600/80 hover:bg-primary-800/40"
            }`}
          >
            <div className={`p-2 rounded-lg ${mode === "fast" ? "bg-accent-500/20 text-accent-400" : "bg-primary-700/50 text-primary-400"}`}>
              <Zap size={20} />
            </div>
            <div>
              <p className="font-bold text-sm text-white">Fast Mode (Recommended)</p>
              <p className="text-xs text-primary-400 mt-1 leading-relaxed">
                Uses standard YOLOv8 tracking. Up to **50x faster** on videos. Best for 1080p footage, webcams, and normal size objects.
              </p>
            </div>
          </button>

          <button
            onClick={() => setMode("deep")}
            className={`flex items-start gap-4 p-4 rounded-xl text-left border transition-all ${
              mode === "deep"
                ? "border-accent-500/80 bg-accent-500/10 shadow-lg shadow-accent-500/5"
                : "border-primary-700/50 bg-primary-800/30 hover:border-primary-600/80 hover:bg-primary-800/40"
            }`}
          >
            <div className={`p-2 rounded-lg ${mode === "deep" ? "bg-accent-500/20 text-accent-400" : "bg-primary-700/50 text-primary-400"}`}>
              <Eye size={20} />
            </div>
            <div>
              <p className="font-bold text-sm text-white">Deep Scan Mode (Tiled)</p>
              <p className="text-xs text-primary-400 mt-1 leading-relaxed">
                Applies Global Tiled Inference. Best for high-altitude 4K drone footage to detect extremely tiny birds in dense flocks.
              </p>
            </div>
          </button>
        </div>
      </div>

      <UploadZone onUpload={handleUpload} />

      {/* Processing Status */}
      {status && (
        <div className="bg-primary-800/50 backdrop-blur-sm rounded-2xl p-6 border border-primary-700/30">
          <div className="flex items-center justify-between mb-4 pb-3 border-b border-primary-700/30">
            <div className="flex items-center gap-3">
              {(status.status === "processing" || status.status === "pending") && (
                <Loader2 className="w-5 h-5 text-accent-400 animate-spin" />
              )}
              {status.status === "done" && <CheckCircle className="w-5 h-5 text-green-400" />}
              {(status.status === "error" || status.status === "done_with_errors") && (
                <AlertCircle className="w-5 h-5 text-red-400" />
              )}
              <span className="text-sm font-medium text-white capitalize">
                {status.status === "pending" ? "Initializing..." : status.status?.replace(/_/g, " ")}
              </span>
            </div>
            <span className="text-xs text-primary-400 font-mono">Session ID: {status.session_id}</span>
          </div>

          <div className="grid grid-cols-3 gap-4 text-center">
            <div>
              <p className="text-2xl font-display font-bold text-accent-400">{status.processed_frames}</p>
              <p className="text-xs text-primary-400">Frames Processed</p>
            </div>
            <div>
              <p className="text-2xl font-display font-bold text-white">{status.total_frames}</p>
              <p className="text-xs text-primary-400">Total Frames</p>
            </div>
            <div>
              <p className="text-2xl font-display font-bold text-green-400">
                {status.file_type === "video" && status.status === "done" 
                  ? status.estimated_birds ?? "..." 
                  : status.detections_count}
              </p>
              <p className="text-xs text-primary-400">
                {status.file_type === "video" && status.status === "done" ? "Estimated Birds" : "Detections"}
              </p>
            </div>
          </div>

          {status.total_frames > 0 && (
            <div className="mt-4">
              <div className="h-2 bg-primary-700 rounded-full overflow-hidden">
                <div
                  className="h-full bg-accent-500 rounded-full transition-all duration-500"
                  style={{ width: `${Math.round((status.processed_frames / status.total_frames) * 100)}%` }}
                />
              </div>
            </div>
          )}

          {/* Progress message descriptions */}
          {(status.status === "pending" || status.status === "processing") && (
            <p className="mt-3 text-xs text-accent-400/90 italic animate-pulse">
              {status.status === "pending"
                ? "Extracting video frames and initializing AI models... Please stand by."
                : `Analyzing frame ${status.processed_frames} of ${status.total_frames} using ${mode === "fast" ? "Fast Mode" : "Deep Scan Mode"}...`}
            </p>
          )}

          {status.error_message && (
            <p className="mt-3 text-sm text-red-400">{status.error_message}</p>
          )}

          {/* Post-processing actions */}
          {status.status === "done" && session?.session_id && (
            <div className="mt-5 pt-4 border-t border-primary-700/30 flex flex-wrap gap-3">
              <a
                href="/detections"
                className="flex items-center gap-2 px-4 py-2 text-sm rounded-lg bg-accent-500/15 text-accent-400 hover:bg-accent-500/25 transition-colors border border-accent-500/20"
              >
                View Detections
              </a>
              <button
                onClick={() => downloadSessionExcel(session.session_id)}
                className="flex items-center gap-2 px-4 py-2 text-sm rounded-lg bg-green-500/15 text-green-400 hover:bg-green-500/25 transition-colors border border-green-500/20"
              >
                <Download size={16} /> Download Full Excel
              </button>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
