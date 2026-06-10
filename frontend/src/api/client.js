import axios from "axios";

const api = axios.create({
  baseURL: "/api/v1",
  timeout: 30000,
});

// ── Stats ──
export const getSummary = () => api.get("/stats/summary");
export const getBySpecies = () => api.get("/stats/by-species");
export const getByBehaviour = () => api.get("/stats/by-behaviour");
export const getTimeline = (days = 7) => api.get(`/stats/timeline?days=${days}`);
export const getHeatmap = () => api.get("/stats/heatmap");

// ── Detections ──
export const getDetections = (params) => api.get("/detections", { params });
export const getDetectionsByFrame = (params) => api.get("/detections/by-frame", { params });
export const getGroupedDetections = (params) => api.get("/detections/grouped", { params });
export const getGroupedDetectionsCount = (params) => api.get("/detections/grouped/count", { params });
export const getFrameDetections = (params) => api.get("/detections/frame", { params });
export const getRecentDetections = (hours = 1) =>
  api.get(`/detections/recent?hours=${hours}`);
export const deleteDetection = (id) => api.delete(`/detections/${id}`);
export const deleteAllDetections = () => api.delete(`/detections/all`);
export const deleteGroupedDetections = (session_id, frame_number, species_name) =>
  api.delete(`/detections/grouped/delete`, { params: { session_id, frame_number, species_name } });

// ── Upload ──
export const uploadFile = (formData, mode = "fast", onProgress) =>
  api.post(`/upload?mode=${mode}`, formData, {
    headers: { "Content-Type": "multipart/form-data" },
    onUploadProgress: onProgress,
  });
export const getUploadStatus = (sessionId) =>
  api.get(`/upload/${sessionId}/status`);
export const getUploadSessions = (params) =>
  api.get("/upload/sessions", { params });
export const deleteUploadSession = (sessionId) =>
  api.delete(`/upload/sessions/${sessionId}`);

// ── Species ──
export const getSpecies = (params) => api.get("/species", { params });
export const getSpeciesByCode = (code) => api.get(`/species/${code}`);

export default api;
