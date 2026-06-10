import { BrowserRouter, Routes, Route } from "react-router-dom";
import { Toaster } from "react-hot-toast";
import Navbar from "./components/Navbar";
import Dashboard from "./pages/Dashboard";
import Upload from "./pages/Upload";
import Detections from "./pages/Detections";
import Analytics from "./pages/Analytics";
import Species from "./pages/Species";

export default function App() {
  return (
    <BrowserRouter>
      <div className="min-h-screen bg-gradient-to-br from-primary-950 via-primary-900 to-primary-950">
        <Navbar />
        <main className="max-w-7xl mx-auto px-4 py-6">
          <Routes>
            <Route path="/" element={<Dashboard />} />
            <Route path="/upload" element={<Upload />} />
            <Route path="/detections" element={<Detections />} />
            <Route path="/analytics" element={<Analytics />} />
            <Route path="/species" element={<Species />} />
          </Routes>
        </main>
        <Toaster
          position="bottom-right"
          toastOptions={{
            style: { background: "#1a4d2e", color: "#e5e7eb", border: "1px solid rgba(245,158,11,0.2)" },
          }}
        />
      </div>
    </BrowserRouter>
  );
}
