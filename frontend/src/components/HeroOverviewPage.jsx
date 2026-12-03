import React from "react";
import { motion } from "framer-motion";
import {
  Activity,
  ArrowRight,
  BarChart3,
  Database,
  FileCode2,
  GitBranch,
  Layers,
  ScanSearch,
  ShieldCheck,
} from "lucide-react";
import HeroShieldVisual from "./HeroShieldVisual";

const fadeUp = {
  hidden: { opacity: 0, y: 18 },
  visible: (i = 0) => ({
    opacity: 1,
    y: 0,
    transition: { delay: i * 0.08, duration: 0.45, ease: [0.22, 1, 0.36, 1] },
  }),
};

const PIPELINE_STAGES = [
  { step: "01", title: "Raw Metadata Extraction", desc: "URLs, emails, digits, !, $, # before any text cleaning" },
  { step: "02", title: "BeautifulSoup HTML Strip", desc: "Removes display:none, 0px & white-on-white salting" },
  { step: "03", title: "Obfuscation Normalization", desc: "HTML entities, NFKD diacritics & leetspeak recovery" },
  { step: "04", title: "Leak-Free Vectorization", desc: "TF-IDF 20k (1-2 ngrams) + with_mean=False scaling inside fit" },
  { step: "05", title: "Cross-Corpus Classifier", desc: "Defaults to XGBoost (B, Text) at 96.36% mean RRS" },
  { step: "06", title: "Drift & Retrain Gate", desc: "PSI/KS monitoring & external-held-out promotion gate" },
];

export default function HeroOverviewPage({ overview, onNavigate }) {
  const defaultModel =
    overview?.models?.find((m) => m.is_default) || overview?.models?.[0];
  const corpora = overview?.corpus_characterization || [];
  const cov = overview?.vocab_coverage || [];

  const getCovAB = (pair) => cov.find((c) => c.pair === pair);

  const stats = [
    { label: "Best Within-Corpus F1", value: "0.9872", sub: "LinearSVC (Dataset A)" },
    { label: "Best Non-Degenerate RRS", value: "96.36%", sub: "XGBoost (B | Text)" },
    { label: "A→B Dense FastText Boost", value: "0.8793", sub: "vs 0.8627 best sparse classical" },
    { label: "HTML Salt Defense Recovery", value: "100%", sub: "Restores -0.214 F1 drop to <=0.002" },
  ];

  return (
    <div className="container-xl" style={{ paddingTop: "2.2rem", paddingBottom: "4rem" }}>
      {/* Hero Grid */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(340px, 1fr))",
          gap: "2rem",
          alignItems: "center",
          marginBottom: "3rem",
        }}
      >
        <motion.div initial="hidden" animate="visible" variants={fadeUp} custom={0}>
          <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap", marginBottom: "1rem" }}>
            <span className="badge badge-cyan">Cross-Corpus ML Security</span>
            <span className="badge badge-emerald">19/19 Pytest Verified</span>
          </div>

          <h1
            style={{
              fontSize: "clamp(2.05rem, 3.6vw, 3.2rem)",
              lineHeight: 1.08,
              fontWeight: 700,
              marginBottom: "1.1rem",
            }}
          >
            Robust Spam Detection Under{" "}
            <span
              style={{
                background: "linear-gradient(120deg, #22d3ee, #10b981)",
                WebkitBackgroundClip: "text",
                WebkitTextFillColor: "transparent",
              }}
            >
              Dataset Shift
            </span>
          </h1>

          <p
            style={{
              color: "var(--text-secondary)",
              fontSize: "1.03rem",
              maxWidth: "56ch",
              marginBottom: "1.6rem",
            }}
          >
            Within-corpus cross-validation scores above{" "}
            <strong style={{ color: "var(--text-primary)" }}>98.7% F1</strong> collapse across
            unseen email origins when models memorize corpus-specific artifacts or miscalibrated
            priors. Test incoming emails live, dissect covariate shift across{" "}
            <strong style={{ color: "var(--text-primary)" }}>5×6 corpora matrices</strong>, and
            defend against hidden HTML salting.
          </p>

          <div style={{ display: "flex", gap: "0.85rem", flexWrap: "wrap", marginBottom: "1.8rem" }}>
            <button className="btn-primary" onClick={() => onNavigate("check", "/check")}>
              <ScanSearch size={18} />
              Launch Live Email Scanner
              <ArrowRight size={16} />
            </button>
            <button className="btn-ghost" onClick={() => onNavigate("shift", "/shift")}>
              <Activity size={18} />
              Explore Shift Observatory
            </button>
          </div>

          {/* KPI Strip */}
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fit, minmax(135px, 1fr))",
              gap: "0.75rem",
            }}
          >
            {stats.map((s, idx) => (
              <motion.div
                key={s.label}
                variants={fadeUp}
                initial="hidden"
                animate="visible"
                custom={idx + 1}
                className="glass-panel"
                style={{ padding: "0.85rem 0.95rem" }}
              >
                <div className="mono" style={{ fontSize: "1.25rem", fontWeight: 700, color: "#67e8f9" }}>
                  {s.value}
                </div>
                <div style={{ fontSize: "0.77rem", fontWeight: 600, color: "var(--text-primary)", marginTop: 2 }}>
                  {s.label}
                </div>
                <div style={{ fontSize: "0.7rem", color: "var(--text-muted)" }}>{s.sub}</div>
              </motion.div>
            ))}
          </div>
        </motion.div>

        <motion.div initial={{ opacity: 0, scale: 0.97 }} animate={{ opacity: 1, scale: 1 }} transition={{ duration: 0.55 }}>
          <HeroShieldVisual defaultModel={defaultModel} />
        </motion.div>
      </div>

      {/* Three Corpora Shift Anatomy */}
      <section style={{ marginBottom: "3rem" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-end", gap: "1rem", flexWrap: "wrap", marginBottom: "1.1rem" }}>
          <div>
            <div className="badge badge-cyan" style={{ marginBottom: "0.45rem" }}>
              <Database size={12} /> Provenance &amp; Shift Diagnosis
            </div>
            <h2 style={{ fontSize: "1.55rem" }}>Why Cross-Corpus Evaluation Breaks Naive Classifiers</h2>
          </div>
          <button className="btn-ghost" onClick={() => onNavigate("research", "/research")}>
            <BarChart3 size={15} /> View Publication Plots
          </button>
        </div>

        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fit, minmax(290px, 1fr))",
            gap: "1.15rem",
          }}
        >
          {[
            {
              key: "A",
              title: "Dataset A · TREC07 + Enron",
              role: "Source & Target · 30k Stratified",
              accent: "#22d3ee",
              badge: "15,969 escapenumb Artifacts",
              note: "High placeholder token leakage (`escapenumb`, `escapelong`) drives crisp within-corpus separation (0.9872 SVM) that partially misfires on Dataset B.",
            },
            {
              key: "B",
              title: "Dataset B · Multi-Source Phish Blend",
              role: "Source & Target · 6-Corpus Mixture",
              accent: "#10b981",
              badge: "Best Cross-Source Generalizer",
              note: "Blends Enron, Ling, CEAS_08, Nazario, Nigerian Fraud & SpamAssassin. Pre-stripped punctuation collapses Metadata-only models to 30/30 all-spam folds, yet Text XGBoost leads all transfers (96.36% RRS).",
            },
            {
              key: "C",
              title: "Dataset C · Synthetic / LLM Target",
              role: "Target Only · 9,956 Deduplicated",
              accent: "#f59e0b",
              badge: "526 Vocab · 99.96% Target Coverage",
              note: "Compact 24.99-token messages yield tiny Jaccard overlap (0.22%–0.42%) yet >99.9% directional token coverage into A/B—exposing Naive Bayes logit shift (0.671 → 0.944 with 100 labels).",
            },
          ].map((item, i) => {
            const row = corpora.find((c) => c.corpus === item.key);
            const covRow = item.key === "A" ? getCovAB("A_src->C_tgt") : item.key === "B" ? getCovAB("B_src->A_tgt") : getCovAB("B_src->C_tgt");
            return (
              <motion.div
                key={item.key}
                variants={fadeUp}
                initial="hidden"
                whileInView="visible"
                viewport={{ once: true, margin: "-40px" }}
                custom={i}
                className="glass-panel"
                style={{
                  padding: "1.25rem",
                  borderTop: `2px solid ${item.accent}`,
                  display: "flex",
                  flexDirection: "column",
                  justifyContent: "space-between",
                  gap: "0.75rem",
                }}
              >
                <div>
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.45rem" }}>
                    <span className="mono" style={{ fontSize: "0.75rem", color: item.accent, fontWeight: 700 }}>
                      CORPUS {item.key}
                    </span>
                    <span className="badge badge-cyan" style={{ fontSize: "0.68rem" }}>
                      {item.badge}
                    </span>
                  </div>
                  <h3 style={{ fontSize: "1.12rem", marginBottom: "0.25rem" }}>{item.title}</h3>
                  <div style={{ fontSize: "0.76rem", color: "var(--text-muted)", marginBottom: "0.65rem" }}>
                    {item.role}
                  </div>
                  <p style={{ fontSize: "0.86rem", color: "var(--text-secondary)", margin: 0 }}>{item.note}</p>
                </div>

                <div
                  style={{
                    display: "grid",
                    gridTemplateColumns: "repeat(3, 1fr)",
                    gap: "0.5rem",
                    paddingTop: "0.75rem",
                    borderTop: "1px solid var(--border-subtle)",
                  }}
                >
                  <div>
                    <div style={{ fontSize: "0.68rem", color: "var(--text-muted)" }}>Vocab</div>
                    <div className="mono" style={{ fontSize: "0.86rem", fontWeight: 600 }}>
                      {row ? Number(row.vocab_size).toLocaleString() : "—"}
                    </div>
                  </div>
                  <div>
                    <div style={{ fontSize: "0.68rem", color: "var(--text-muted)" }}>Mean Len</div>
                    <div className="mono" style={{ fontSize: "0.86rem", fontWeight: 600 }}>
                      {row ? `${Number(row.mean_length_tokens).toFixed(1)}t` : "—"}
                    </div>
                  </div>
                  <div>
                    <div style={{ fontSize: "0.68rem", color: "var(--text-muted)" }}>
                      {covRow ? "Dir. Coverage" : "Spam Ratio"}
                    </div>
                    <div className="mono" style={{ fontSize: "0.86rem", fontWeight: 600 }}>
                      {row ? `${Number(row.spam_pct).toFixed(1)}%` : "—"}
                    </div>
                  </div>
                </div>
              </motion.div>
            );
          })}
        </div>
      </section>

      {/* Visual Feature Navigation Cards (with custom 3D artwork) */}
      <section style={{ marginBottom: "3rem" }}>
        <div style={{ marginBottom: "1.1rem" }}>
          <div className="badge badge-emerald" style={{ marginBottom: "0.45rem" }}>
            <Layers size={12} /> Interactive Workspaces
          </div>
          <h2 style={{ fontSize: "1.55rem" }}>Explore the Full Engineering &amp; Research System</h2>
        </div>

        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fit, minmax(340px, 1fr))",
            gap: "1.25rem",
          }}
        >
          {/* Shift Observatory Card */}
          <motion.div
            whileHover={{ y: -4 }}
            transition={{ duration: 0.2 }}
            onClick={() => onNavigate("shift", "/shift")}
            className="glass-panel"
            style={{ overflow: "hidden", cursor: "pointer", display: "flex", flexDirection: "column" }}
          >
            <div style={{ position: "relative", height: 190, overflow: "hidden" }}>
              <img
                src="/static/dist/images/shift-domains.jpg"
                alt="Cross-corpus domain shift visualization"
                style={{ width: "100%", height: "100%", objectFit: "cover", display: "block" }}
              />
              <div
                style={{
                  position: "absolute",
                  inset: 0,
                  background: "linear-gradient(180deg, transparent 35%, rgba(8, 13, 26, 0.96) 100%)",
                }}
              />
              <span className="badge badge-amber" style={{ position: "absolute", top: 14, left: 14 }}>
                Domain Shift &amp; Calibration Lab
              </span>
            </div>
            <div style={{ padding: "1.15rem 1.3rem 1.35rem" }}>
              <h3 style={{ fontSize: "1.18rem", marginBottom: "0.4rem" }}>
                Cross-Corpus Retention Matrix &amp; Few-Shot Calibration
              </h3>
              <p style={{ fontSize: "0.87rem", color: "var(--text-secondary)", marginBottom: "0.9rem" }}>
                Inspect every transfer across A, B, C, Ling, SpamAssassin, and CEAS08—plus Word2Vec/FastText
                dense embeddings and the 100-label Naive Bayes calibration curve.
              </p>
              <span style={{ color: "#22d3ee", fontSize: "0.85rem", fontWeight: 600, display: "inline-flex", alignItems: "center", gap: 6 }}>
                Open Shift Observatory <ArrowRight size={15} />
              </span>
            </div>
          </motion.div>

          {/* Evasion Defense & Drift Card */}
          <motion.div
            whileHover={{ y: -4 }}
            transition={{ duration: 0.2 }}
            onClick={() => onNavigate("security", "/security")}
            className="glass-panel"
            style={{ overflow: "hidden", cursor: "pointer", display: "flex", flexDirection: "column" }}
          >
            <div style={{ position: "relative", height: 190, overflow: "hidden" }}>
              <img
                src="/static/dist/images/evasion-defense.jpg"
                alt="Adversarial HTML inspection and hidden-text defense"
                style={{ width: "100%", height: "100%", objectFit: "cover", display: "block" }}
              />
              <div
                style={{
                  position: "absolute",
                  inset: 0,
                  background: "linear-gradient(180deg, transparent 35%, rgba(8, 13, 26, 0.96) 100%)",
                }}
              />
              <span className="badge badge-emerald" style={{ position: "absolute", top: 14, left: 14 }}>
                HTML Defense &amp; Drift Gate
              </span>
            </div>
            <div style={{ padding: "1.15rem 1.3rem 1.35rem" }}>
              <h3 style={{ fontSize: "1.18rem", marginBottom: "0.4rem" }}>
                Adversarial Robustness, PSI Drift &amp; Gated Retraining
              </h3>
              <p style={{ fontSize: "0.87rem", color: "var(--text-secondary)", marginBottom: "0.9rem" }}>
                Compare BeautifulSoup hidden-text salting defense across 5 classifiers, audit severe PSI
                drift alerts, and inspect SQLite feedback promotion gating.
              </p>
              <span style={{ color: "#10b981", fontSize: "0.85rem", fontWeight: 600, display: "inline-flex", alignItems: "center", gap: 6 }}>
                Open Defense &amp; Drift Studio <ArrowRight size={15} />
              </span>
            </div>
          </motion.div>
        </div>
      </section>

      {/* Leakage-Safe Architecture Strip */}
      <section className="glass-panel" style={{ padding: "1.4rem" }}>
        <div style={{ display: "flex", alignItems: "center", gap: "0.6rem", marginBottom: "1rem" }}>
          <GitBranch size={17} color="#22d3ee" />
          <h3 style={{ fontSize: "1.08rem" }}>Leakage-Safe Production &amp; Research Pipeline</h3>
        </div>
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fit, minmax(175px, 1fr))",
            gap: "0.85rem",
          }}
        >
          {PIPELINE_STAGES.map((st) => (
            <div
              key={st.step}
              style={{
                padding: "0.9rem",
                borderRadius: 12,
                background: "rgba(15, 23, 42, 0.65)",
                border: "1px solid var(--border-subtle)",
              }}
            >
              <div className="mono" style={{ fontSize: "0.72rem", color: "#22d3ee", fontWeight: 700, marginBottom: 4 }}>
                STAGE {st.step}
              </div>
              <div style={{ fontSize: "0.88rem", fontWeight: 600, marginBottom: 4 }}>{st.title}</div>
              <div style={{ fontSize: "0.76rem", color: "var(--text-secondary)" }}>{st.desc}</div>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
