import { useState } from "react";
import { NavLink } from "react-router-dom";
import { Bird, Menu, X } from "lucide-react";

const links = [
  { to: "/", label: "Dashboard" },
  { to: "/upload", label: "Upload" },
  { to: "/detections", label: "Detections" },
  { to: "/analytics", label: "Analytics" },
  { to: "/species", label: "Species" },
];

export default function Navbar() {
  const [open, setOpen] = useState(false);

  return (
    <nav className="sticky top-0 z-50 bg-primary-900/90 backdrop-blur-xl border-b border-primary-700/40">
      <div className="max-w-7xl mx-auto px-4 flex items-center justify-between h-16">
        <NavLink to="/" className="flex items-center gap-3">
          <div className="w-10 h-10 bg-accent-500 rounded-xl flex items-center justify-center shadow-lg">
            <Bird className="w-6 h-6 text-primary-950" />
          </div>
          <div>
            <h1 className="font-display text-lg font-bold text-white leading-tight">PakshiDrishti</h1>
            <p className="text-[10px] text-accent-300 -mt-0.5">उजनी धरण पक्षी निरीक्षण</p>
          </div>
        </NavLink>

        {/* Desktop */}
        <div className="hidden md:flex items-center gap-1">
          {links.map((l) => (
            <NavLink
              key={l.to}
              to={l.to}
              end={l.to === "/"}
              className={({ isActive }) =>
                `px-3 py-2 rounded-lg text-sm font-medium transition-all ${
                  isActive
                    ? "bg-accent-500/20 text-accent-400"
                    : "text-primary-200 hover:text-white hover:bg-primary-800/50"
                }`
              }
            >
              {l.label}
            </NavLink>
          ))}
        </div>

        {/* Mobile toggle */}
        <button className="md:hidden text-primary-200" onClick={() => setOpen(!open)}>
          {open ? <X size={24} /> : <Menu size={24} />}
        </button>
      </div>

      {/* Mobile menu */}
      {open && (
        <div className="md:hidden bg-primary-900/95 backdrop-blur-xl border-t border-primary-700/30 animate-slide-up">
          {links.map((l) => (
            <NavLink
              key={l.to}
              to={l.to}
              end={l.to === "/"}
              onClick={() => setOpen(false)}
              className={({ isActive }) =>
                `block px-6 py-3 text-sm font-medium ${
                  isActive ? "text-accent-400 bg-primary-800/40" : "text-primary-200"
                }`
              }
            >
              {l.label}
            </NavLink>
          ))}
        </div>
      )}
    </nav>
  );
}
