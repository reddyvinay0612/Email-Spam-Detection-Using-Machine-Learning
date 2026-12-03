import React, { useMemo, useState } from "react";
import { motion } from "framer-motion";
import { Activity, AlertTriangle, Award, Layers } from "lucide-react";

function rrsColor(rrs, nearCollapse) {
  if (nearCollapse) return { bg: "rgba(244, 63, 94, 0.22)", fg: "#fda4af" };
  if (rrs == null) return { bg: "rgba(148, 163, 184, 0.1)", fg: "#94a3b8" };
  if (rrs >= 94) return { bg: "rgba(16, 185, 129, 0.22)", fg: "#6ee7b7" };
  if (rrs >= 88) return { bg: "rgba(34, 211, 238, 0.18)", fg: "#67e8f9" };
  if (rrs >= 75) return { bg: "rgba(245, 158, 11, 0.18)", fg: "#fcd34d" };
  return { bg: "rgba(244, 63, 94, 0.18)", fg: "#fda4af" };
}

function ThresholdCalibrationChart({ rows }) {
  const [transfer, setTransfer] = useState("B->C");
  const [model, setModel] = useState("NB");

  const filtered = useMemo(() => {
    return rows
      .filter((r) => r.transfer === transfer && r.model === model)
      .sort((a, b) => Number(a.n_target_labels) - Number(b.n_target_labels));
  }, [rows, transfer, model]);

  const strategies = ["default_threshold", "threshold_tuned", "retrained_with_target"];
  const colors = {
    default_threshold: "#94a3b8",
    threshold_tuned: "#22d3ee",
    retrained_with_target: "#10b981",
  };
  const labels = {
    default_threshold: "Zero-Shot Source Default",
    threshold_tuned: "Target Threshold Tuned",
    retrained_with_target: "Retrained + Target Labels",
  };

  const xValues = [100, 500, 1000];
  const xPos = { 100: 70, 500: 250, 1000: 430 };
  const yScale = (v) => 170 - ((Math.max(0.5, Math.min(1.0, v)) - 0.5) / 0.5) * 140;

  return (
    <div className="glass-panel" style={{ padding: "1.25rem", marginTop: "1.25rem" }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "1rem", flexWrap: "wrap", marginBottom: "1rem" }}>
        <div>
          <h3 style={{ fontSize: "1.12rem" }}>Few-Shot Calibration vs. Target Retraining</h3>
          <div style={{ fontSize: "0.78rem", color: "var(--text-secondary)" }}>
            Shows threshold shift vs. feature shift as labeled target emails increase (100 → 500 → 1,000)
          </div>
        </div>
        <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap" }}>
          <select
            value={transfer}
            onChange={(e) => setTransfer(e.target.value)}
            style={{
              padding: "0.42rem 0.7rem",
              borderRadius: 8,
              background: "rgba(5, 8, 17, 0.9)",
              border: "1px solid var(--border-subtle)",
              color: "var(--text-primary)",
              fontSize: "0.8rem",
            }}
          >
            {["B->C", "A->C", "A->B", "B->A"].map((t) => (
              <option key={t} value={t}>{t}</option>
            ))}
          </select>
          <select
            value={model}
            onChange={(e) => setModel(e.target.value)}
            style={{
              padding: "0.42rem 0.7rem",
              borderRadius: 8,
              background: "rgba(5, 8, 17, 0.9)",
              border: "1px solid var(--border-subtle)",
              color: "var(--text-primary)",
              fontSize: "0.8rem",
            }}
          >
            {["NB", "LR", "SVM", "XGBoost"].map((m) => (
              <option key={m} value={m}>{m}</option>
            ))}
          </select>
        </div>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(280px, 1fr))", gap: "1.2rem", alignItems: "center" }}>
        <svg viewBox="0 0 490 205" style={{ width: "100%", height: "auto", maxHeight: 230 }}>
          {[0.5, 0.65, 0.8, 0.95, 1.0].map((tick) => {
            const y = yScale(tick);
            return (
              <g key={tick}>
                <line x1="55" y1={y} x2="455" y2={y} stroke="rgba(148,163,184,0.12)" strokeDasharray="3 4" />
                <text x="46" y={y + 4} textAnchor="end" fill="#64748b" fontSize="10" fontFamily="JetBrains Mono, monospace">
                  {tick.toFixed(2)}
                </text>
              </g>
            );
          })}

          {xValues.map((xv) => (
            <text
              key={xv}
              x={xPos[xv]}
              y="192"
              textAnchor="middle"
              fill="#94a3b8"
              fontSize="10.5"
              fontFamily="JetBrains Mono, monospace"
            >
              {xv} labels
            </text>
          ))}

          {strategies.map((strat) => {
            const pts = xValues
              .map((xv) => {
                const match = filtered.find((r) => Number(r.n_target_labels) === xv && r.strategy === strat);
                return match ? { x: xPos[xv], y: yScale(Number(match.f1)), val: Number(match.f1) } : null;
              })
              .filter(Boolean);
            if (pts.length === 0) return null;
            const pathD = pts.map((p, idx) => `${idx === 0 ? "M" : "L"} ${p.x} ${p.y}`).join(" ");
            return (
              <g key={strat}>
                <motion.path
                  initial={{ pathLength: 0 }}
                  animate={{ pathLength: 1 }}
                  transition={{ duration: 0.6 }}
                  d={pathD}
                  fill="none"
                  stroke={colors[strat]}
                  strokeWidth="2.8"
                  strokeLinecap="round"
                />
                {pts.map((p, idx) => (
                  <g key={idx}>
                    <circle cx={p.x} cy={p.y} r="4.5" fill={colors[strat]} />
                    <text
                      x={p.x}
                      y={p.y - 9}
                      textAnchor="middle"
                      fill={colors[strat]}
                      fontSize="9.5"
                      fontFamily="JetBrains Mono, monospace"
                    >
                      {p.val.toFixed(3)}
                    </text>
                  </g>
                ))}
              </g>
            );
          })}
        </svg>

        <div style={{ display: "flex", flexDirection: "column", gap: "0.65rem" }}>
          {strategies.map((strat) => {
            const r100 = filtered.find((r) => Number(r.n_target_labels) === 100 && r.strategy === strat);
            const r1000 = filtered.find((r) => Number(r.n_target_labels) === 1000 && r.strategy === strat);
            return (
              <div
                key={strat}
                style={{
                  padding: "0.68rem 0.85rem",
                  borderRadius: 10,
                  background: "rgba(15, 23, 42, 0.7)",
                  borderLeft: `3px solid ${colors[strat]}`,
                }}
              >
                <div style={{ fontSize: "0.82rem", fontWeight: 700, color: colors[strat] }}>{labels[strat]}</div>
                <div className="mono" style={{ fontSize: "0.78rem", color: "var(--text-secondary)", marginTop: 2 }}>
                  100 labels: {r100 ? Number(r100.f1).toFixed(4) : "—"} &nbsp;|&nbsp; 1,000 labels:{" "}
                  {r1000 ? Number(r1000.f1).toFixed(4) : "—"}
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}

export default function ShiftObservatoryPage({ overview }) {
  const [viewMode, setViewMode] = useState("primary");
  const [transferFilter, setTransferFilter] = useState("ALL");
  const [selectedRow, setSelectedRow] = useState(null);

  const crossRows = overview?.cross_corpus || [];
  const rankingRows = overview?.retention_ranking || [];
  const nxnRows = overview?.extended_nxn || [];
  const embWithin = overview?.stretch_embeddings_within || [];
  const embCross = overview?.stretch_embeddings_cross || [];
  const shiftRows = overview?.covariate_shift || [];
  const calRows = overview?.threshold_calibration || [];

  const filteredCross = useMemo(() => {
    const base = viewMode === "nxn" ? nxnRows : crossRows;
    if (transferFilter === "ALL") return base;
    return base.filter((r) => r.transfer === transferFilter);
  }, [crossRows, nxnRows, viewMode, transferFilter]);

  const activeInspection = selectedRow || crossRows.find((r) => r.transfer === "B->A" && r.model === "XGBoost" && r.feature_config === "Text") || crossRows[0];

  return (
    <div className="container-xl" style={{ paddingTop: "2rem", paddingBottom: "4rem" }}>
      {/* Visual Hero Banner with custom artwork */}
      <div
        className="glass-panel"
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(320px, 1fr))",
          overflow: "hidden",
          marginBottom: "1.4rem",
        }}
      >
        <div style={{ padding: "1.5rem" }}>
          <div className="badge badge-amber" style={{ marginBottom: "0.5rem" }}>
            <Activity size={12} /> Dataset-Shift Observatory
          </div>
          <h1 style={{ fontSize: "1.75rem", marginBottom: "0.55rem" }}>
            Cross-Corpus Generalization &amp; Covariate Shift
          </h1>
          <p style={{ fontSize: "0.9rem", color: "var(--text-secondary)", marginBottom: "1rem" }}>
            Domain classifiers separate A, B, and C with{" "}
            <strong style={{ color: "var(--text-primary)" }}>0.9205–1.0000 AUC</strong>. Explore every
            source-to-target transfer, inspect collapse warnings, and contrast sparse TF-IDF against dense
            Word2Vec &amp; FastText embeddings.
          </p>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(2, 1fr)", gap: "0.6rem" }}>
            {shiftRows.map((s) => (
              <div
                key={s.transfer}
                style={{
                  padding: "0.55rem 0.75rem",
                  borderRadius: 10,
                  background: "rgba(15, 23, 42, 0.72)",
                  border: "1px solid var(--border-subtle)",
                }}
              >
                <div className="mono" style={{ fontSize: "0.74rem", color: "#fcd34d", fontWeight: 700 }}>
                  {s.transfer} Shift AUC: {Number(s.domain_auc).toFixed(4)}
                </div>
                <div className="mono" style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>
                  Mean RRS: {Number(s.rrs_pct).toFixed(2)}%
                </div>
              </div>
            ))}
          </div>
        </div>

        <div style={{ position: "relative", minHeight: 230 }}>
          <img
            src="/static/dist/images/shift-domains.jpg"
            alt="Cross-corpus domain boundary shift illustration"
            style={{ width: "100%", height: "100%", objectFit: "cover", display: "block" }}
          />
          <div
            style={{
              position: "absolute",
              inset: 0,
              background: "linear-gradient(90deg, rgba(13, 20, 38, 0.85) 0%, transparent 45%)",
            }}
          />
        </div>
      </div>

      {/* Mode Switcher */}
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.75rem", flexWrap: "wrap", marginBottom: "1rem" }}>
        <div style={{ display: "flex", gap: "0.45rem", flexWrap: "wrap" }}>
          {[
            ["primary", "Primary Cross-Corpus (80 runs)"],
            ["ranking", "Retention Leaderboard (Non-Degenerate vs Traps)"],
            ["nxn", "Extended 5×6 N×N Matrix (200 runs)"],
            ["embeddings", "Stretch: Word2Vec & FastText"],
          ].map(([id, label]) => (
            <button
              key={id}
              onClick={() => {
                setViewMode(id);
                setTransferFilter("ALL");
              }}
              className={viewMode === id ? "btn-primary" : "btn-ghost"}
              style={{ padding: "0.48rem 0.9rem", fontSize: "0.82rem" }}
            >
              {label}
            </button>
          ))}
        </div>

        {(viewMode === "primary" || viewMode === "nxn") && (
          <select
            value={transferFilter}
            onChange={(e) => setTransferFilter(e.target.value)}
            style={{
              padding: "0.48rem 0.8rem",
              borderRadius: 9,
              background: "rgba(5, 8, 17, 0.9)",
              border: "1px solid var(--border-subtle)",
              color: "var(--text-primary)",
              fontSize: "0.82rem",
            }}
          >
            <option value="ALL">All Transfers</option>
            {Array.from(new Set((viewMode === "nxn" ? nxnRows : crossRows).map((r) => r.transfer))).map((t) => (
              <option key={t} value={t}>{t}</option>
            ))}
          </select>
        )}
      </div>

      {/* Main Data Views */}
      {viewMode === "ranking" ? (
        <div className="glass-panel" style={{ overflowX: "auto" }}>
          <table className="data-table">
            <thead>
              <tr>
                <th>Source</th>
                <th>Feature Set</th>
                <th>Model</th>
                <th>Within F1</th>
                <th>Mean Cross F1</th>
                <th>Mean RRS %</th>
                <th>Mean MCC</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {rankingRows.map((r, i) => (
                <tr key={i}>
                  <td className="mono">{r.source}</td>
                  <td>{r.feature_config}</td>
                  <td style={{ fontWeight: 700 }}>{r.model}</td>
                  <td className="mono">{Number(r.mean_within_f1).toFixed(4)}</td>
                  <td className="mono">{Number(r.mean_cross_f1).toFixed(4)}</td>
                  <td className="mono" style={{ color: r.valid_non_degenerate ? "#6ee7b7" : "#fda4af", fontWeight: 700 }}>
                    {Number(r.mean_rrs).toFixed(2)}%
                  </td>
                  <td className="mono">{Number(r.mean_mcc).toFixed(4)}</td>
                  <td>
                    {r.valid_non_degenerate ? (
                      <span className="badge badge-emerald"><Award size={12} /> Valid</span>
                    ) : (
                      <span className="badge badge-crimson"><AlertTriangle size={12} /> Degenerate / Weak</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : viewMode === "embeddings" ? (
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(340px, 1fr))", gap: "1.15rem" }}>
          <div className="glass-panel" style={{ padding: "1.1rem", overflowX: "auto" }}>
            <h3 style={{ fontSize: "1.05rem", marginBottom: "0.75rem" }}>
              Within-Corpus 10×3 CV: Dense Word2Vec &amp; FastText (128-d)
            </h3>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Dataset</th>
                  <th>Variant</th>
                  <th>F1 Mean &plusmn; Std</th>
                  <th>FPR</th>
                  <th>MCC</th>
                </tr>
              </thead>
              <tbody>
                {embWithin.map((r, i) => (
                  <tr key={i}>
                    <td className="mono">{r.dataset}</td>
                    <td style={{ fontWeight: 600 }}>{r.model}</td>
                    <td className="mono">{Number(r.f1_mean).toFixed(4)} &plusmn; {Number(r.f1_std).toFixed(4)}</td>
                    <td className="mono">{Number(r.fpr_mean).toFixed(4)}</td>
                    <td className="mono">{Number(r.mcc_mean).toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="glass-panel" style={{ padding: "1.1rem", overflowX: "auto" }}>
            <h3 style={{ fontSize: "1.05rem", marginBottom: "0.75rem" }}>
              Cross-Corpus Dense Transfer (A&rarr;B Beats Sparse TF-IDF!)
            </h3>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Transfer</th>
                  <th>Variant</th>
                  <th>Cross F1</th>
                  <th>RRS %</th>
                  <th>MCC</th>
                </tr>
              </thead>
              <tbody>
                {embCross.map((r, i) => (
                  <tr key={i}>
                    <td className="mono">{r.transfer}</td>
                    <td style={{ fontWeight: 600 }}>{r.model}</td>
                    <td className="mono" style={{ color: r.transfer === "A->B" && r.model === "FastText_Subword_LR" ? "#6ee7b7" : undefined }}>
                      {Number(r.cross_f1).toFixed(4)}
                    </td>
                    <td className="mono">{Number(r.rrs_pct).toFixed(2)}%</td>
                    <td className="mono">{Number(r.mcc).toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      ) : (
        <div style={{ display: "grid", gridTemplateColumns: "minmax(0, 1.8fr) minmax(290px, 1fr)", gap: "1.15rem", alignItems: "start" }}>
          <div className="glass-panel" style={{ overflowX: "auto", maxHeight: 460 }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Transfer</th>
                  <th>Features</th>
                  <th>Model</th>
                  <th>Cross F1</th>
                  <th>RRS %</th>
                  <th>FPR</th>
                  <th>MCC</th>
                </tr>
              </thead>
              <tbody>
                {filteredCross.slice(0, 80).map((r, i) => {
                  const tone = rrsColor(r.rrs_pct, r.near_all_spam || r.near_all_ham);
                  const isSel = activeInspection?.transfer === r.transfer && activeInspection?.feature_config === r.feature_config && activeInspection?.model === r.model;
                  return (
                    <tr
                      key={i}
                      onClick={() => setSelectedRow(r)}
                      style={{ cursor: "pointer", background: isSel ? "rgba(34, 211, 238, 0.12)" : undefined }}
                    >
                      <td className="mono" style={{ fontWeight: 600 }}>{r.transfer}</td>
                      <td style={{ fontSize: "0.78rem" }}>{r.feature_config}</td>
                      <td style={{ fontWeight: 600 }}>{r.model}</td>
                      <td className="mono">{Number(r.cross_f1).toFixed(4)}</td>
                      <td>
                        <span className="mono" style={{ padding: "0.18rem 0.5rem", borderRadius: 6, background: tone.bg, color: tone.fg, fontSize: "0.78rem", fontWeight: 700 }}>
                          {r.rrs_pct != null ? `${Number(r.rrs_pct).toFixed(1)}%` : "N/A"}
                        </span>
                      </td>
                      <td className="mono">{Number(r.fpr).toFixed(3)}</td>
                      <td className="mono">{Number(r.mcc).toFixed(3)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          {/* Inline Confusion Matrix + Bootstrap CI Inspector */}
          {activeInspection && (
            <div className="glass-panel-glow" style={{ padding: "1.2rem" }}>
              <div style={{ fontSize: "0.74rem", color: "#22d3ee", fontWeight: 700, marginBottom: 4 }}>
                <Layers size={13} style={{ verticalAlign: "-2px" }} /> CLICKED TRANSFER DIAGNOSTIC
              </div>
              <h3 style={{ fontSize: "1.08rem", marginBottom: "0.25rem" }}>
                {activeInspection.transfer} · {activeInspection.model}
              </h3>
              <div style={{ fontSize: "0.78rem", color: "var(--text-secondary)", marginBottom: "0.9rem" }}>
                Features: {activeInspection.feature_config}
              </div>

              {(activeInspection.near_all_spam || activeInspection.near_all_ham) && (
                <div className="badge badge-crimson" style={{ marginBottom: "0.85rem" }}>
                  <AlertTriangle size={13} /> Trivial {activeInspection.near_all_spam ? "All-Spam" : "All-Ham"} Collapse Flagged
                </div>
              )}

              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "0.55rem", marginBottom: "0.95rem" }}>
                {[
                  ["TN (True Ham)", activeInspection.tn, "#10b981"],
                  ["FP (False Alarm)", activeInspection.fp, "#f59e0b"],
                  ["FN (Missed Spam)", activeInspection.fn, "#f43f5e"],
                  ["TP (Caught Spam)", activeInspection.tp, "#22d3ee"],
                ].map(([label, val, col]) => (
                  <div
                    key={label}
                    style={{
                      padding: "0.65rem",
                      borderRadius: 10,
                      background: "rgba(15, 23, 42, 0.78)",
                      border: `1px solid ${col}33`,
                      textAlign: "center",
                    }}
                  >
                    <div style={{ fontSize: "0.68rem", color: "var(--text-muted)" }}>{label}</div>
                    <div className="mono" style={{ fontSize: "1.12rem", fontWeight: 700, color: col }}>
                      {val}
                    </div>
                  </div>
                ))}
              </div>

              <div className="mono" style={{ fontSize: "0.76rem", color: "var(--text-secondary)", display: "grid", gap: "0.35rem" }}>
                <div>
                  Cross F1: <strong style={{ color: "#fff" }}>{Number(activeInspection.cross_f1).toFixed(4)}</strong> (95% CI{" "}
                  {Number(activeInspection.ci_95_low).toFixed(3)}–{Number(activeInspection.ci_95_high).toFixed(3)})
                </div>
                <div>Recall: {Number(activeInspection.recall).toFixed(4)} · Precision: {Number(activeInspection.precision).toFixed(4)}</div>
                <div>MCC: {Number(activeInspection.mcc).toFixed(4)} · All-Spam Baseline F1: {Number(activeInspection.all_spam_f1_baseline).toFixed(4)}</div>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Calibration Curve */}
      {calRows.length > 0 && <ThresholdCalibrationChart rows={calRows} />}
    </div>
  );
}
