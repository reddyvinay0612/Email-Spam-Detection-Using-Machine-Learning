import React, { useMemo, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { BarChart3, CheckCircle2, Info, Maximize2, X } from "lucide-react";

export default function ResearchGalleryPage({ overview }) {
  const [catFilter, setCatFilter] = useState("All");
  const [zoomFig, setZoomFig] = useState(null);

  const figures = overview?.figures || [];
  const within = overview?.within_summary || [];
  const bow = overview?.bow_baseline || [];
  const dedup = overview?.duplicate_sensitivity || [];
  const friedman = overview?.stats_friedman || [];
  const env = overview?.environment || {};

  const categories = useMemo(
    () => ["All", ...Array.from(new Set(figures.map((f) => f.category)))],
    [figures]
  );

  const visibleFigs = useMemo(
    () => (catFilter === "All" ? figures : figures.filter((f) => f.category === catFilter)),
    [figures, catFilter]
  );

  return (
    <div className="container-xl" style={{ paddingTop: "2rem", paddingBottom: "4rem" }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-end", gap: "1rem", flexWrap: "wrap", marginBottom: "1.3rem" }}>
        <div>
          <div className="badge badge-cyan" style={{ marginBottom: "0.45rem" }}>
            <BarChart3 size={12} /> Publication Figures &amp; Statistical Evidence
          </div>
          <h1 style={{ fontSize: "1.8rem", marginBottom: "0.3rem" }}>Research Gallery &amp; Limitations</h1>
          <p style={{ color: "var(--text-secondary)", margin: 0, fontSize: "0.9rem" }}>
            Click any figure to inspect full resolution. All plots are generated directly from saved predictions and CV folds.
          </p>
        </div>

        <div style={{ display: "flex", gap: "0.4rem", flexWrap: "wrap" }}>
          {categories.map((c) => (
            <button
              key={c}
              onClick={() => setCatFilter(c)}
              className={catFilter === c ? "btn-primary" : "btn-ghost"}
              style={{ padding: "0.42rem 0.78rem", fontSize: "0.78rem" }}
            >
              {c}
            </button>
          ))}
        </div>
      </div>

      {/* Publication Figures Grid */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(310px, 1fr))",
          gap: "1.15rem",
          marginBottom: "2rem",
        }}
      >
        {visibleFigs.map((fig) => (
          <motion.div
            key={fig.file}
            whileHover={{ y: -4 }}
            onClick={() => setZoomFig(fig)}
            className="glass-panel"
            style={{ overflow: "hidden", cursor: "pointer", display: "flex", flexDirection: "column" }}
          >
            <div style={{ position: "relative", background: "#ffffff", padding: "0.45rem" }}>
              <img
                src={fig.url}
                alt={fig.title}
                style={{ width: "100%", height: 210, objectFit: "contain", display: "block" }}
              />
              <span
                className="badge badge-cyan"
                style={{ position: "absolute", top: 10, left: 10, background: "rgba(5, 8, 17, 0.86)" }}
              >
                {fig.category}
              </span>
              <span
                style={{
                  position: "absolute",
                  bottom: 10,
                  right: 10,
                  background: "rgba(5, 8, 17, 0.85)",
                  color: "#fff",
                  padding: "0.28rem",
                  borderRadius: 6,
                  display: "grid",
                  placeItems: "center",
                }}
              >
                <Maximize2 size={14} />
              </span>
            </div>
            <div style={{ padding: "1rem 1.1rem" }}>
              <h3 style={{ fontSize: "1.02rem", marginBottom: "0.35rem" }}>{fig.title}</h3>
              <p style={{ fontSize: "0.8rem", color: "var(--text-secondary)", margin: 0 }}>{fig.caption}</p>
            </div>
          </motion.div>
        ))}
      </div>

      {/* Lightbox Modal */}
      <AnimatePresence>
        {zoomFig && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            onClick={() => setZoomFig(null)}
            style={{
              position: "fixed",
              inset: 0,
              zIndex: 100,
              background: "rgba(2, 6, 23, 0.88)",
              backdropFilter: "blur(8px)",
              display: "grid",
              placeItems: "center",
              padding: "1.5rem",
            }}
          >
            <motion.div
              initial={{ scale: 0.94 }}
              animate={{ scale: 1 }}
              exit={{ scale: 0.94 }}
              onClick={(e) => e.stopPropagation()}
              className="glass-panel-glow"
              style={{ maxWidth: 980, width: "100%", padding: "1.25rem", position: "relative" }}
            >
              <button
                onClick={() => setZoomFig(null)}
                aria-label="Close figure zoom"
                style={{
                  position: "absolute",
                  top: 14,
                  right: 14,
                  background: "rgba(15, 23, 42, 0.9)",
                  border: "1px solid var(--border-subtle)",
                  borderRadius: 8,
                  padding: "0.35rem",
                  color: "#fff",
                  cursor: "pointer",
                }}
              >
                <X size={18} />
              </button>
              <h3 style={{ fontSize: "1.18rem", marginBottom: "0.3rem" }}>{zoomFig.title}</h3>
              <p style={{ fontSize: "0.84rem", color: "var(--text-secondary)", marginBottom: "0.9rem" }}>
                {zoomFig.caption}
              </p>
              <div style={{ background: "#ffffff", borderRadius: 10, padding: "0.5rem" }}>
                <img
                  src={zoomFig.url}
                  alt={zoomFig.title}
                  style={{ width: "100%", maxHeight: "70vh", objectFit: "contain", display: "block" }}
                />
              </div>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Statistical Evidence + Honest Findings & Limitations */}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(340px, 1fr))", gap: "1.2rem" }}>
        <div className="glass-panel" style={{ padding: "1.25rem", overflowX: "auto" }}>
          <h3 style={{ fontSize: "1.08rem", marginBottom: "0.65rem" }}>
            Friedman Omnibus Tests &amp; Sensitivity Benchmarks
          </h3>
          <table className="data-table">
            <thead>
              <tr>
                <th>Dataset</th>
                <th>Feature Config</th>
                <th>Friedman &chi;&sup2;</th>
                <th>p-value</th>
              </tr>
            </thead>
            <tbody>
              {friedman.map((f, i) => (
                <tr key={i}>
                  <td className="mono">{f.dataset}</td>
                  <td>{f.feature_config}</td>
                  <td className="mono">{Number(f.friedman_stat).toFixed(2)}</td>
                  <td className="mono" style={{ color: Number(f.p_value) < 0.001 ? "#6ee7b7" : "#fcd34d" }}>
                    {Number(f.p_value) < 0.0001 ? "< 1e-4" : Number(f.p_value).toFixed(4)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>

          <div style={{ marginTop: "0.9rem", fontSize: "0.78rem", color: "var(--text-secondary)", display: "grid", gap: 4 }}>
            <div>
              <CheckCircle2 size={13} color="#10b981" style={{ verticalAlign: "-2px" }} />{" "}
              <strong>TF-IDF vs. BoW ({bow.length} runs)</strong>: TF-IDF improves NB (+0.012 to +0.024) &amp; LR (+0.014 to +0.048).
            </div>
            <div>
              <CheckCircle2 size={13} color="#10b981" style={{ verticalAlign: "-2px" }} />{" "}
              <strong>Duplicate Sensitivity ({dedup.length} runs)</strong>: Removing ~1.6% clean dups changes F1 by &lt;0.001.
            </div>
            <div className="mono" style={{ fontSize: "0.72rem", color: "var(--text-muted)", marginTop: 4 }}>
              Seed={env.seed ?? 42} · sklearn {env.versions?.sklearn ?? "1.9.1"} · xgboost {env.versions?.xgboost ?? "3.4.1"} · within rows: {within.length}
            </div>
          </div>
        </div>

        <div className="glass-panel" style={{ padding: "1.25rem" }}>
          <h3 style={{ fontSize: "1.08rem", marginBottom: "0.65rem", display: "flex", alignItems: "center", gap: 7 }}>
            <Info size={16} color="#22d3ee" /> Honest Findings &amp; Study Limitations
          </h3>
          <ul style={{ margin: 0, paddingLeft: "1.15rem", fontSize: "0.84rem", color: "var(--text-secondary)", display: "grid", gap: "0.55rem" }}>
            <li>
              <strong>Sampled Corpora Scope:</strong> Results apply to the stratified 30k / 27k / 9,956 subsets from Datasets A, B, C and extracted B sub-corpora (Ling, SpamAssassin, CEAS08).
            </li>
            <li>
              <strong>Not a Temporal Split:</strong> Cross-corpus evaluation isolates source origin shift, not chronological train-on-past vs. test-on-future time drift.
            </li>
            <li>
              <strong>Synthetic Corpus C Caveat:</strong> Corpus C has only 526 unique cleaned tokens (24.99 mean tokens) with undisclosed LLM prompt/model details and does not represent all LLM spam.
            </li>
            <li>
              <strong>Metadata &amp; Class-Prior Effects:</strong> Metadata-only gains and high raw RRS (&gt;100%) can stem from all-spam predictions under 52–60% spam priors or stripped punctuation artifacts in B.
            </li>
            <li>
              <strong>No Unverified Causal Claims:</strong> Domain AUC vs. RRS correlation across n=4 primary pairs is observational (p = 0.923).
            </li>
          </ul>
        </div>
      </div>
    </div>
  );
}
