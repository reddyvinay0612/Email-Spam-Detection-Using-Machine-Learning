import React from "react";
import { motion } from "framer-motion";
import { Lock, ShieldAlert, ShieldCheck, Sparkles } from "lucide-react";

const INCOMING_PACKETS = [
  { id: 0, label: "HAM · Corp Sync", type: "ham", y: 66, delay: 0 },
  { id: 1, label: "SPAM · HTML Salt", type: "spam", y: 126, delay: 0.9 },
  { id: 2, label: "HAM · Invoice .eml", type: "ham", y: 186, delay: 1.8 },
  { id: 3, label: "PHISH · 4x Redirect", type: "spam", y: 246, delay: 2.6 },
];

export default function HeroShieldVisual({ defaultModel }) {
  const bestRrs = defaultModel?.mean_cross_rrs_pct ?? 96.36;
  const bestName = defaultModel?.model_name ?? "XGBoost";
  const bestSrc = defaultModel?.source_corpus ?? "B";

  return (
    <div
      className="glass-panel-glow"
      style={{
        position: "relative",
        padding: "1.25rem",
        overflow: "hidden",
        minHeight: 375,
        display: "flex",
        flexDirection: "column",
        justifyContent: "space-between",
      }}
    >
      {/* Top telemetry header */}
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          gap: "0.75rem",
          marginBottom: "0.5rem",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: "0.45rem" }}>
          <span
            style={{
              width: 8,
              height: 8,
              borderRadius: "50%",
              background: "#10b981",
              boxShadow: "0 0 12px #10b981",
            }}
          />
          <span className="mono" style={{ fontSize: "0.74rem", color: "#94a3b8" }}>
            SHIFT-RESILIENT PIPELINE ACTIVE
          </span>
        </div>
        <span className="badge badge-cyan mono">
          {bestName} · Source {bestSrc}
        </span>
      </div>

      {/* Animated SVG Neural Shield Visualization */}
      <div style={{ position: "relative", width: "100%", height: 270 }}>
        <svg
          viewBox="0 0 560 280"
          style={{ width: "100%", height: "100%", overflow: "visible" }}
        >
          <defs>
            <linearGradient id="shieldGlow" x1="0%" y1="0%" x2="100%" y2="100%">
              <stop offset="0%" stopColor="#22d3ee" stopOpacity="0.9" />
              <stop offset="50%" stopColor="#06b6d4" stopOpacity="0.35" />
              <stop offset="100%" stopColor="#10b981" stopOpacity="0.85" />
            </linearGradient>
            <linearGradient id="beamGrad" x1="0%" y1="0%" x2="100%" y2="0%">
              <stop offset="0%" stopColor="#22d3ee" stopOpacity="0" />
              <stop offset="50%" stopColor="#22d3ee" stopOpacity="0.32" />
              <stop offset="100%" stopColor="#10b981" stopOpacity="0" />
            </linearGradient>
          </defs>

          {/* Subtle horizontal rails */}
          {[66, 126, 186, 246].map((y, idx) => (
            <line
              key={idx}
              x1="20"
              y1={y}
              x2="540"
              y2={y}
              stroke="rgba(148, 163, 184, 0.14)"
              strokeDasharray="4 6"
              strokeWidth="1"
            />
          ))}

          {/* Source & Target Domain Nodes */}
          <rect
            x="16"
            y="34"
            width="112"
            height="228"
            rx="14"
            fill="rgba(15, 23, 42, 0.72)"
            stroke="rgba(34, 211, 238, 0.28)"
          />
          <text
            x="72"
            y="24"
            textAnchor="middle"
            fill="#67e8f9"
            fontSize="10"
            fontFamily="JetBrains Mono, monospace"
          >
            RAW STREAM (A/B/C)
          </text>

          <rect
            x="432"
            y="34"
            width="112"
            height="228"
            rx="14"
            fill="rgba(15, 23, 42, 0.72)"
            stroke="rgba(16, 185, 129, 0.3)"
          />
          <text
            x="488"
            y="24"
            textAnchor="middle"
            fill="#6ee7b7"
            fontSize="10"
            fontFamily="JetBrains Mono, monospace"
          >
            CLEAN VERDICT
          </text>

          {/* Central Rotating Hexagonal Decision Boundary */}
          <motion.g
            animate={{ rotate: [0, 360] }}
            transition={{ duration: 36, repeat: Infinity, ease: "linear" }}
            style={{ transformOrigin: "280px 148px" }}
          >
            <polygon
              points="280,58 358,103 358,193 280,238 202,193 202,103"
              fill="rgba(6, 182, 212, 0.06)"
              stroke="url(#shieldGlow)"
              strokeWidth="1.5"
              strokeDasharray="8 5"
            />
          </motion.g>

          <motion.polygon
            points="280,76 342,112 342,184 280,220 218,184 218,112"
            fill="rgba(10, 17, 34, 0.88)"
            stroke="#22d3ee"
            strokeWidth="2"
            animate={{ scale: [1, 1.03, 1] }}
            transition={{ duration: 3.2, repeat: Infinity, ease: "easeInOut" }}
            style={{ transformOrigin: "280px 148px" }}
          />

          <text
            x="280"
            y="142"
            textAnchor="middle"
            fill="#ecfeff"
            fontSize="11.5"
            fontWeight="700"
            fontFamily="Space Grotesk, sans-serif"
          >
            AEGIS SHIELD
          </text>
          <text
            x="280"
            y="160"
            textAnchor="middle"
            fill="#67e8f9"
            fontSize="9.5"
            fontFamily="JetBrains Mono, monospace"
          >
            HTML + TF-IDF + XGB
          </text>

          {/* Animated Streaming Email Packets */}
          {INCOMING_PACKETS.map((pkt) => {
            const isSpam = pkt.type === "spam";
            return (
              <motion.g
                key={pkt.id}
                initial={{ x: 40, opacity: 0 }}
                animate={
                  isSpam
                    ? {
                        x: [40, 215, 195],
                        y: [0, 0, -28],
                        opacity: [0, 1, 1, 0],
                        scale: [0.9, 1, 0.85],
                      }
                    : {
                        x: [40, 280, 445],
                        opacity: [0, 1, 1, 0],
                      }
                }
                transition={{
                  duration: 3.4,
                  delay: pkt.delay,
                  repeat: Infinity,
                  repeatDelay: 0.6,
                  ease: "easeInOut",
                }}
              >
                <rect
                  x="-32"
                  y={pkt.y - 13}
                  width="92"
                  height="26"
                  rx="8"
                  fill={isSpam ? "rgba(244, 63, 94, 0.22)" : "rgba(16, 185, 129, 0.22)"}
                  stroke={isSpam ? "#f43f5e" : "#10b981"}
                  strokeWidth="1.2"
                />
                <text
                  x="14"
                  y={pkt.y + 4}
                  textAnchor="middle"
                  fill={isSpam ? "#fda4af" : "#6ee7b7"}
                  fontSize="8.8"
                  fontWeight="600"
                  fontFamily="JetBrains Mono, monospace"
                >
                  {pkt.label}
                </text>
              </motion.g>
            );
          })}
        </svg>
      </div>

      {/* Bottom floating telemetry chips */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(3, minmax(0, 1fr))",
          gap: "0.65rem",
          marginTop: "0.45rem",
        }}
      >
        <div
          style={{
            padding: "0.65rem 0.75rem",
            borderRadius: 11,
            background: "rgba(16, 185, 129, 0.08)",
            border: "1px solid rgba(16, 185, 129, 0.22)",
          }}
        >
          <div style={{ fontSize: "0.69rem", color: "#94a3b8", display: "flex", alignItems: "center", gap: 4 }}>
            <ShieldCheck size={12} color="#10b981" /> Mean Cross RRS
          </div>
          <div className="mono" style={{ fontSize: "1.05rem", fontWeight: 700, color: "#6ee7b7" }}>
            {bestRrs}%
          </div>
        </div>

        <div
          style={{
            padding: "0.65rem 0.75rem",
            borderRadius: 11,
            background: "rgba(34, 211, 238, 0.08)",
            border: "1px solid rgba(34, 211, 238, 0.22)",
          }}
        >
          <div style={{ fontSize: "0.69rem", color: "#94a3b8", display: "flex", alignItems: "center", gap: 4 }}>
            <Sparkles size={12} color="#22d3ee" /> HTML Salt Recovery
          </div>
          <div className="mono" style={{ fontSize: "1.05rem", fontWeight: 700, color: "#67e8f9" }}>
            &le;0.002 drop
          </div>
        </div>

        <div
          style={{
            padding: "0.65rem 0.75rem",
            borderRadius: 11,
            background: "rgba(244, 63, 94, 0.09)",
            border: "1px solid rgba(244, 63, 94, 0.24)",
          }}
        >
          <div style={{ fontSize: "0.69rem", color: "#94a3b8", display: "flex", alignItems: "center", gap: 4 }}>
            <ShieldAlert size={12} color="#f43f5e" /> Naive Metadata Trap
          </div>
          <div className="mono" style={{ fontSize: "1.05rem", fontWeight: 700, color: "#fda4af" }}>
            30/30 Collapse
          </div>
        </div>
      </div>

      <div
        style={{
          marginTop: "0.65rem",
          display: "flex",
          alignItems: "center",
          gap: "0.45rem",
          fontSize: "0.73rem",
          color: "var(--text-muted)",
        }}
      >
        <Lock size={12} /> Privacy-first pipeline: only SHA-256 hashes &amp; stemmed token metadata persist on feedback.
      </div>
    </div>
  );
}
