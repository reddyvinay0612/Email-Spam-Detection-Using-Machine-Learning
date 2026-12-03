import React from "react";
import { motion } from "framer-motion";
import {
  Activity,
  BarChart3,
  Cpu,
  Layers,
  ScanSearch,
  ShieldCheck,
} from "lucide-react";

const TABS = [
  { id: "overview", path: "/", label: "Overview", icon: Layers },
  { id: "check", path: "/check", label: "Live Scanner", icon: ScanSearch },
  { id: "shift", path: "/shift", label: "Shift Observatory", icon: Activity },
  { id: "security", path: "/security", label: "Defense & Drift", icon: ShieldCheck },
  { id: "research", path: "/research", label: "Research Gallery", icon: BarChart3 },
];

export default function Navbar({ activeTab, onNavigate, modelCount, feedbackCount, healthOk }) {
  return (
    <header
      style={{
        position: "sticky",
        top: 0,
        zIndex: 40,
        borderBottom: "1px solid rgba(148, 163, 184, 0.12)",
        background: "rgba(5, 8, 17, 0.78)",
        backdropFilter: "blur(18px)",
        WebkitBackdropFilter: "blur(18px)",
      }}
    >
      <div
        className="container-xl"
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: "1rem",
          paddingTop: "0.75rem",
          paddingBottom: "0.75rem",
          flexWrap: "wrap",
        }}
      >
        {/* Brand */}
        <button
          onClick={() => onNavigate("overview", "/")}
          style={{
            display: "flex",
            alignItems: "center",
            gap: "0.7rem",
            background: "transparent",
            border: "none",
            cursor: "pointer",
            padding: 0,
            color: "var(--text-primary)",
            textAlign: "left",
          }}
        >
          <div
            style={{
              width: 38,
              height: 38,
              borderRadius: 11,
              background: "linear-gradient(135deg, rgba(34,211,238,0.22), rgba(16,185,129,0.18))",
              border: "1px solid rgba(34,211,238,0.45)",
              display: "grid",
              placeItems: "center",
              boxShadow: "0 0 22px rgba(34,211,238,0.22)",
            }}
          >
            <ShieldCheck size={20} color="#22d3ee" />
          </div>
          <div>
            <div
              style={{
                fontFamily: "var(--font-display)",
                fontWeight: 700,
                fontSize: "1.05rem",
                lineHeight: 1.1,
              }}
            >
              Aegis<span style={{ color: "#22d3ee" }}>Shift</span>
            </div>
            <div style={{ fontSize: "0.72rem", color: "var(--text-secondary)" }}>
              Cross-Corpus Spam Lab
            </div>
          </div>
        </button>

        {/* Navigation Pills */}
        <nav
          style={{
            display: "flex",
            alignItems: "center",
            gap: "0.28rem",
            padding: "0.28rem",
            borderRadius: 12,
            background: "rgba(15, 23, 42, 0.72)",
            border: "1px solid rgba(148, 163, 184, 0.14)",
            flexWrap: "wrap",
          }}
        >
          {TABS.map((tab) => {
            const Icon = tab.icon;
            const isActive = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                onClick={() => onNavigate(tab.id, tab.path)}
                style={{
                  position: "relative",
                  display: "inline-flex",
                  alignItems: "center",
                  gap: "0.42rem",
                  padding: "0.48rem 0.88rem",
                  borderRadius: 9,
                  border: "none",
                  background: "transparent",
                  color: isActive ? "#ecfeff" : "#94a3b8",
                  fontSize: "0.84rem",
                  fontWeight: isActive ? 600 : 500,
                  cursor: "pointer",
                  transition: "color 0.16s ease",
                }}
              >
                {isActive && (
                  <motion.span
                    layoutId="navActivePill"
                    transition={{ type: "spring", stiffness: 380, damping: 32 }}
                    style={{
                      position: "absolute",
                      inset: 0,
                      borderRadius: 9,
                      background:
                        "linear-gradient(135deg, rgba(6, 182, 212, 0.24), rgba(16, 185, 129, 0.14))",
                      border: "1px solid rgba(34, 211, 238, 0.42)",
                      zIndex: -1,
                    }}
                  />
                )}
                <Icon size={15} />
                <span>{tab.label}</span>
              </button>
            );
          })}
        </nav>

        {/* Live Backend Telemetry Pill */}
        <div style={{ display: "flex", alignItems: "center", gap: "0.55rem" }}>
          <div
            className={`badge ${healthOk ? "badge-emerald" : "badge-amber"}`}
            title="Live FastAPI Model Registry & SQLite Feedback DB"
          >
            <Cpu size={13} />
            <span>{modelCount ?? 6} Models</span>
            <span style={{ opacity: 0.45 }}>•</span>
            <span>{feedbackCount ?? 0} Feedback</span>
          </div>
        </div>
      </div>
    </header>
  );
}
