import React, { useMemo, useState } from "react";
import { Activity, AlertTriangle, Award, Layers } from "lucide-react";

function rrsStyle(rrs, nearCollapse) {
  if (nearCollapse) return { bg: "rgba(239, 68, 68, 0.18)", fg: "#fca5a5" };
  if (rrs == null) return { bg: "rgba(148, 163, 184, 0.12)", fg: "#94a3b8" };
  if (rrs >= 94) return { bg: "rgba(16, 185, 129, 0.18)", fg: "#6ee7b7" };
  if (rrs >= 88) return { bg: "rgba(56, 189, 248, 0.16)", fg: "#7dd3fc" };
  if (rrs >= 75) return { bg: "rgba(245, 158, 11, 0.16)", fg: "#fcd34d" };
  return { bg: "rgba(239, 68, 68, 0.16)", fg: "#fca5a5" };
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
    threshold_tuned: "#38bdf8",
    retrained_with_target: "#10b981",
  };
  const labels = {
    default_threshold: "Default Source Threshold",
    threshold_tuned: "Target Threshold Tuned",
    retrained_with_target: "Retrained with Target Labels",
  };

  const xValues = [100, 500, 1000];
  const xPos = { 100: 70, 500: 250, 1000: 430 };
  const yScale = (v) => 170 - ((Math.max(0.5, Math.min(1.0, v)) - 0.5) / 0.5) * 140;

  return (
    <div className="panel" style={{ padding: "1.2rem", marginTop: "1.2rem" }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "1rem", flexWrap: "wrap", marginBottom: "1rem" }}>
        <div>
          <h3 style={{ fontSize: "1.08rem" }}>Few-Shot Calibration &amp; Small-Sample Retraining</h3>
          <div style={{ fontSize: "0.78rem", color: "var(--text-secondary)" }}>
            F1 recovery across 100, 500, and 1,000 labeled target emails from threshold_calibration.csv
          </div>
        </div>
        <div style={{ display: "flex", gap: "0.5rem" }}>
          <select
            value={transfer}
            onChange={(e) => setTransfer(e.target.value)}
            style={{
              padding: "0.4rem 0.65rem",
              borderRadius: 6,
              background: "var(--bg-base)",
              border: "1px solid var(--border)",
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
              padding: "0.4rem 0.65rem",
              borderRadius: 6,
              background: "var(--bg-base)",
              border: "1px solid var(--border)",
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

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(280px, 1fr))", gap: "1.1rem", alignItems: "center" }}>
        <svg viewBox="0 0 490 205" style={{ width: "100%", height: "auto", maxHeight: 225 }}>
          {[0.5, 0.65, 0.8, 0.95, 1.0].map((tick) => {
            const y = yScale(tick);
            return (
              <g key={tick}>
                <line x1="55" y1={y} x2="455" y2={y} stroke="rgba(148,163,184,0.14)" strokeDasharray="3 4" />
                <text x="46" y={y + 4} textAnchor="end" fill="#64748b" fontSize="10" fontFamily="IBM Plex Mono, monospace">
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
              fontFamily="IBM Plex Mono, monospace"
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
                <path d={pathD} fill="none" stroke={colors[strat]} strokeWidth="2.4" strokeLinecap="round" />
                {pts.map((p, idx) => (
                  <g key={idx}>
                    <circle cx={p.x} cy={p.y} r="4.2" fill={colors[strat]} />
                    <text
                      x={p.x}
                      y={p.y - 9}
                      textAnchor="middle"
                      fill={colors[strat]}
                      fontSize="9.5"
                      fontFamily="IBM Plex Mono, monospace"
                    >
                      {p.val.toFixed(3)}
                    </text>
                  </g>
                ))}
              </g>
            );
          })}
        </svg>

        <div style={{ display: "flex", flexDirection: "column", gap: "0.6rem" }}>
          {strategies.map((strat) => {
            const r100 = filtered.find((r) => Number(r.n_target_labels) === 100 && r.strategy === strat);
            const r1000 = filtered.find((r) => Number(r.n_target_labels) === 1000 && r.strategy === strat);
            return (
              <div
                key={strat}
                style={{
                  padding: "0.65rem 0.8rem",
                  borderRadius: 8,
                  background: "var(--bg-subtle)",
                  borderLeft: `3px solid ${colors[strat]}`,
                }}
              >
                <div style={{ fontSize: "0.82rem", fontWeight: 700, color: colors[strat] }}>{labels[strat]}</div>
                <div className="mono" style={{ fontSize: "0.77rem", color: "var(--text-secondary)", marginTop: 2 }}>
                  100 labels: {r100 ? Number(r100.f1).toFixed(4) : "N/A"} | 1,000 labels:{" "}
                  {r1000 ? Number(r1000.f1).toFixed(4) : "N/A"}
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
  const vocabRows = overview?.vocab_coverage || [];
  const calRows = overview?.threshold_calibration || [];

  const filteredCross = useMemo(() => {
    const base = viewMode === "nxn" ? nxnRows : crossRows;
    if (transferFilter === "ALL") return base;
    return base.filter((r) => r.transfer === transferFilter);
  }, [crossRows, nxnRows, viewMode, transferFilter]);

  const activeInspection =
    selectedRow ||
    crossRows.find((r) => r.transfer === "B->A" && r.model === "XGBoost" && r.feature_config === "Text") ||
    crossRows[0];

  return (
    <div className="container-xl" style={{ paddingTop: "2rem", paddingBottom: "4rem" }}>
      {/* Covariate Shift & Coverage Summary */}
      <div
        className="panel"
        style={{
          padding: "1.3rem",
          marginBottom: "1.25rem",
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(320px, 1fr))",
          gap: "1.25rem",
        }}
      >
        <div>
          <span className="tag tag-amber" style={{ marginBottom: "0.45rem" }}>
            <Activity size={12} /> Covariate Shift Analysis
          </span>
          <h1 style={{ fontSize: "1.65rem", marginBottom: "0.45rem" }}>
            Cross-Corpus Transfers &amp; Domain Shift Diagnostics
          </h1>
          <p style={{ fontSize: "0.88rem", color: "var(--text-secondary)", marginBottom: "0.9rem" }}>
            Domain classifiers separate source and target emails with 0.9205 to 1.0000 AUC. Jaccard overlap
            appears near zero with synthetic Corpus C (0.22% to 0.42%), yet directional token coverage into
            A and B exceeds 99.9%.
          </p>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(2, 1fr)", gap: "0.55rem" }}>
            {shiftRows.map((s) => (
              <div key={s.transfer} style={{ padding: "0.55rem 0.72rem", borderRadius: 8, background: "var(--bg-subtle)", border: "1px solid var(--border)" }}>
                <div className="mono" style={{ fontSize: "0.75rem", color: "#fcd34d", fontWeight: 700 }}>
                  {s.transfer} Domain AUC: {Number(s.domain_auc).toFixed(4)}
                </div>
                <div className="mono" style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>
                  Mean RRS: {Number(s.rrs_pct).toFixed(2)}%
                </div>
              </div>
            ))}
          </div>
        </div>

        <div style={{ overflowX: "auto" }}>
          <div style={{ fontSize: "0.76rem", fontWeight: 700, color: "var(--text-secondary)", marginBottom: "0.5rem" }}>
            SYMMETRIC JACCARD VS. DIRECTIONAL TOKEN COVERAGE
          </div>
          <table className="data-table">
            <thead>
              <tr>
                <th>Pair</th>
                <th>Jaccard %</th>
                <th>Target Token Coverage %</th>
              </tr>
            </thead>
            <tbody>
              {vocabRows.slice(0, 6).map((v, idx) => (
                <tr key={idx}>
                  <td className="mono">{v.pair}</td>
                  <td className="mono">{(Number(v.jaccard_overlap) * 100).toFixed(2)}%</td>
                  <td className="mono" style={{ color: "var(--emerald)", fontWeight: 600 }}>
                    {(Number(v.target_token_coverage) * 100).toFixed(2)}%
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* View Switcher */}
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.75rem", flexWrap: "wrap", marginBottom: "0.95rem" }}>
        <div style={{ display: "flex", gap: "0.45rem", flexWrap: "wrap" }}>
          {[
            ["primary", `Primary Cross-Corpus (${crossRows.length})`],
            ["ranking", "Retention Leaderboard"],
            ["nxn", `Extended 5x6 Matrix (${nxnRows.length})`],
            ["embeddings", "Word2Vec & FastText"],
          ].map(([id, label]) => (
            <button
              key={id}
              onClick={() => {
                setViewMode(id);
                setTransferFilter("ALL");
              }}
              className={viewMode === id ? "btn-primary" : "btn-secondary"}
              style={{ padding: "0.45rem 0.85rem", fontSize: "0.8rem" }}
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
              padding: "0.44rem 0.75rem",
              borderRadius: 8,
              background: "var(--bg-base)",
              border: "1px solid var(--border)",
              color: "var(--text-primary)",
              fontSize: "0.8rem",
            }}
          >
            <option value="ALL">All Transfers</option>
            {Array.from(new Set((viewMode === "nxn" ? nxnRows : crossRows).map((r) => r.transfer))).map((t) => (
              <option key={t} value={t}>{t}</option>
            ))}
          </select>
        )}
      </div>

      {viewMode === "ranking" ? (
        <div className="panel" style={{ overflowX: "auto" }}>
          <table className="data-table">
            <thead>
              <tr>
                <th>Source</th>
                <th>Features</th>
                <th>Model</th>
                <th>Within F1</th>
                <th>Mean Cross F1</th>
                <th>Mean RRS %</th>
                <th>Mean MCC</th>
                <th>Validation Status</th>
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
                  <td className="mono" style={{ color: r.valid_non_degenerate ? "#6ee7b7" : "#fca5a5", fontWeight: 700 }}>
                    {Number(r.mean_rrs).toFixed(2)}%
                  </td>
                  <td className="mono">{Number(r.mean_mcc).toFixed(4)}</td>
                  <td>
                    {r.valid_non_degenerate ? (
                      <span className="tag tag-emerald"><Award size={12} /> Valid</span>
                    ) : (
                      <span className="tag tag-crimson"><AlertTriangle size={12} /> Degenerate / Weak</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : viewMode === "embeddings" ? (
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(340px, 1fr))", gap: "1.1rem" }}>
          <div className="panel" style={{ padding: "1.1rem", overflowX: "auto" }}>
            <h3 style={{ fontSize: "1.02rem", marginBottom: "0.7rem" }}>
              Within-Corpus 10x3 CV: Word2Vec (SPPMI) &amp; FastText Subword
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

          <div className="panel" style={{ padding: "1.1rem", overflowX: "auto" }}>
            <h3 style={{ fontSize: "1.02rem", marginBottom: "0.7rem" }}>
              Cross-Corpus Dense Embedding Transfers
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
                    <td className="mono">{Number(r.cross_f1).toFixed(4)}</td>
                    <td className="mono">{Number(r.rrs_pct).toFixed(2)}%</td>
                    <td className="mono">{Number(r.mcc).toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      ) : (
        <div style={{ display: "grid", gridTemplateColumns: "minmax(0, 1.75fr) minmax(290px, 1fr)", gap: "1.1rem", alignItems: "start" }}>
          <div className="panel" style={{ overflowX: "auto", maxHeight: 450 }}>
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
                {filteredCross.slice(0, 100).map((r, i) => {
                  const tone = rrsStyle(r.rrs_pct, r.near_all_spam || r.near_all_ham);
                  const isSel =
                    activeInspection?.transfer === r.transfer &&
                    activeInspection?.feature_config === r.feature_config &&
                    activeInspection?.model === r.model;
                  return (
                    <tr
                      key={i}
                      onClick={() => setSelectedRow(r)}
                      style={{ cursor: "pointer", background: isSel ? "rgba(56, 189, 248, 0.12)" : undefined }}
                    >
                      <td className="mono" style={{ fontWeight: 600 }}>{r.transfer}</td>
                      <td style={{ fontSize: "0.78rem" }}>{r.feature_config}</td>
                      <td style={{ fontWeight: 600 }}>{r.model}</td>
                      <td className="mono">{Number(r.cross_f1).toFixed(4)}</td>
                      <td>
                        <span className="mono" style={{ padding: "0.16rem 0.45rem", borderRadius: 5, background: tone.bg, color: tone.fg, fontSize: "0.76rem", fontWeight: 700 }}>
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

          {activeInspection && (
            <div className="panel-elevated" style={{ padding: "1.15rem" }}>
              <div style={{ fontSize: "0.72rem", color: "var(--sky)", fontWeight: 700, marginBottom: 4 }}>
                <Layers size={12} style={{ verticalAlign: "-2px" }} /> SELECTED RUN CONFUSION MATRIX
              </div>
              <h3 style={{ fontSize: "1.05rem", marginBottom: "0.25rem" }}>
                {activeInspection.transfer} | {activeInspection.model}
              </h3>
              <div style={{ fontSize: "0.78rem", color: "var(--text-secondary)", marginBottom: "0.85rem" }}>
                Feature Config: {activeInspection.feature_config}
              </div>

              {(activeInspection.near_all_spam || activeInspection.near_all_ham) && (
                <div className="tag tag-crimson" style={{ marginBottom: "0.8rem" }}>
                  <AlertTriangle size={12} /> Trivial {activeInspection.near_all_spam ? "All-Spam" : "All-Ham"} Collapse Flagged
                </div>
              )}

              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "0.5rem", marginBottom: "0.85rem" }}>
                {[
                  ["TN (True Ham)", activeInspection.tn, "#10b981"],
                  ["FP (False Positive)", activeInspection.fp, "#f59e0b"],
                  ["FN (Missed Spam)", activeInspection.fn, "#ef4444"],
                  ["TP (Caught Spam)", activeInspection.tp, "#38bdf8"],
                ].map(([label, val, col]) => (
                  <div
                    key={label}
                    style={{
                      padding: "0.6rem",
                      borderRadius: 8,
                      background: "var(--bg-subtle)",
                      border: `1px solid ${col}44`,
                      textAlign: "center",
                    }}
                  >
                    <div style={{ fontSize: "0.68rem", color: "var(--text-muted)" }}>{label}</div>
                    <div className="mono" style={{ fontSize: "1.08rem", fontWeight: 700, color: col }}>
                      {val}
                    </div>
                  </div>
                ))}
              </div>

              <div className="mono" style={{ fontSize: "0.75rem", color: "var(--text-secondary)", display: "grid", gap: "0.3rem" }}>
                <div>
                  Cross F1: <strong style={{ color: "var(--text-primary)" }}>{Number(activeInspection.cross_f1).toFixed(4)}</strong> (95% CI{" "}
                  {Number(activeInspection.ci_95_low).toFixed(3)} to {Number(activeInspection.ci_95_high).toFixed(3)})
                </div>
                <div>Recall: {Number(activeInspection.recall).toFixed(4)} | Precision: {Number(activeInspection.precision).toFixed(4)}</div>
                <div>MCC: {Number(activeInspection.mcc).toFixed(4)} | All-Spam F1: {Number(activeInspection.all_spam_f1_baseline).toFixed(4)}</div>
              </div>
            </div>
          )}
        </div>
      )}

      {calRows.length > 0 && <ThresholdCalibrationChart rows={calRows} />}
    </div>
  );
}
