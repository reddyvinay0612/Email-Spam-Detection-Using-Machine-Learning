import React from "react";
import {
  Activity,
  BarChart3,
  Cpu,
  Globe,
  Layers,
  ScanSearch,
  ShieldCheck,
} from "lucide-react";

const TABS = [
  { id: "overview", path: "/", label: "Overview", icon: Layers },
  { id: "check", path: "/check", label: "Scanner", icon: ScanSearch },
  { id: "shift", path: "/shift", label: "Shift Lab", icon: Activity },
  { id: "security", path: "/security", label: "Defense & Drift", icon: ShieldCheck },
  { id: "research", path: "/research", label: "Figures & Stats", icon: BarChart3 },
];

export default function Navbar({
  activeTab,
  onNavigate,
  modelCount,
  feedbackCount,
  healthOk,
  customDomain,
}) {
  return (
    <header
      style={{
        position: "sticky",
        top: 0,
        zIndex: 40,
        borderBottom: "1px solid var(--border)",
        background: "rgba(11, 15, 23, 0.94)",
        backdropFilter: "blur(10px)",
      }}
    >
      <div
        className="container-xl"
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: "1rem",
          paddingTop: "0.7rem",
          paddingBottom: "0.7rem",
          flexWrap: "wrap",
        }}
      >
        <button
          onClick={() => onNavigate("overview", "/")}
          style={{
            display: "flex",
            alignItems: "center",
            gap: "0.65rem",
            background: "transparent",
            border: "none",
            cursor: "pointer",
            padding: 0,
            color: "var(--text-primary)",
            textAlign: "left",
          }}
        >
          <img
            src="/static/dist/favicon.svg"
            alt="Project Shield Emblem"
            width={32}
            height={32}
            style={{ borderRadius: 6, display: "block" }}
          />
          <div>
            <div style={{ fontWeight: 700, fontSize: "0.96rem", lineHeight: 1.15 }}>
              Robust Spam Detection
            </div>
            <div style={{ fontSize: "0.72rem", color: "var(--text-secondary)" }}>
              Cross-Corpus Shift &amp; Defense Workbench
            </div>
          </div>
        </button>

        <nav
          aria-label="Primary navigation"
          style={{
            display: "flex",
            alignItems: "center",
            gap: "0.25rem",
            padding: "0.25rem",
            borderRadius: 8,
            background: "var(--bg-surface)",
            border: "1px solid var(--border)",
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
                  display: "inline-flex",
                  alignItems: "center",
                  gap: "0.4rem",
                  padding: "0.44rem 0.8rem",
                  borderRadius: 6,
                  border: isActive ? "1px solid rgba(56, 189, 248, 0.35)" : "1px solid transparent",
                  background: isActive ? "rgba(56, 189, 248, 0.12)" : "transparent",
                  color: isActive ? "#e0f2fe" : "#94a3b8",
                  fontSize: "0.82rem",
                  fontWeight: isActive ? 600 : 500,
                  cursor: "pointer",
                  transition: "background-color 0.15s ease, color 0.15s ease",
                }}
              >
                <Icon size={14} />
                <span>{tab.label}</span>
              </button>
            );
          })}
        </nav>

        <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", flexWrap: "wrap" }}>
          <span
            className={`tag ${customDomain ? "tag-emerald" : "tag-amber"}`}
            title="Custom domain configuration status via CUSTOM_DOMAIN env"
          >
            <Globe size={12} />
            <span>{customDomain ? customDomain : "Domain: Not Connected"}</span>
          </span>
          <span className={`tag ${healthOk ? "tag-sky" : "tag-crimson"}`}>
            <Cpu size={12} />
            <span>{modelCount ?? 0} Models</span>
            <span style={{ opacity: 0.45 }}>|</span>
            <span>{feedbackCount ?? 0} Feedback</span>
          </span>
        </div>
      </div>
    </header>
  );
}
