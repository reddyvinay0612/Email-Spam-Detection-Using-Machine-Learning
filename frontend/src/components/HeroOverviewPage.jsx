import React, { useMemo } from "react";
import { Activity, ArrowRight, Database, GitBranch, ScanSearch } from "lucide-react";

const PIPELINE_STAGES = [
  { step: "01", title: "Raw Metadata Extraction", desc: "Counts URLs, emails, digits, !, $, and # before normalization." },
  { step: "02", title: "HTML Salting Defense", desc: "BeautifulSoup removes display:none, zero-px, and white-on-white nodes." },
  { step: "03", title: "Obfuscation Recovery", desc: "Decodes HTML entities, strips NFKD diacritics, and normalizes leetspeak." },
  { step: "04", title: "Pipeline Isolation", desc: "Fits TF-IDF (20k, 1-2 ngrams) and non-negative StandardScaler inside train folds only." },
  { step: "05", title: "Retention Selection", desc: "Defaults to B | Text | XGBoost chosen by non-degenerate cross-corpus RRS." },
  { step: "06", title: "Drift & Retrain Gate", desc: "PSI/KS monitoring plus external held-out validation before promotion." },
];

export default function HeroOverviewPage({ overview, onNavigate }) {
  const corpora = overview?.corpus_characterization || [];
  const within = overview?.within_summary || [];
  const cross = overview?.cross_corpus || [];
  const ranking = overview?.retention_ranking || [];
  const evasion = overview?.robustness_evasion || [];
  const embCross = overview?.stretch_embeddings_cross || [];

  const computed = useMemo(() => {
    const validText = within.filter((r) => r.feature_config === "Text");
    const bestWithin = validText.reduce((acc, r) => (Number(r.f1_mean) > Number(acc?.f1_mean || -1) ? r : acc), null);
    const topValid = ranking.find((r) => r.valid_non_degenerate);
    const metaB = within.find((r) => r.dataset === "B" && r.feature_config === "Metadata" && r.model === "SVM");
    const worstAB = cross.find((r) => r.transfer === "A->B" && r.feature_config === "Text" && r.model === "SVM");
    const bestABDense = embCross.reduce(
      (acc, r) => (r.transfer === "A->B" && Number(r.cross_f1) > Number(acc?.cross_f1 || -1) ? r : acc),
      null
    );
    const worstSaltOff = evasion
      .filter((r) => r.attack === "hidden_text_salting" && !r.defensive_normalization)
      .reduce((minDrop, r) => Math.max(minDrop, Number(r.f1_drop || 0)), 0);
    const maxSaltDropOn = evasion
      .filter((r) => r.attack === "hidden_text_salting" && r.defensive_normalization)
      .reduce((maxDrop, r) => Math.max(maxDrop, Number(r.f1_drop || 0)), 0);

    return {
      bestWithin,
      topValid,
      metaB,
      worstAB,
      bestABDense,
      worstSaltOff,
      maxSaltDropOn,
    };
  }, [within, ranking, cross, evasion, embCross]);

  const benchmarks = [
    {
      label: computed.bestWithin ? `Within-Corpus (${computed.bestWithin.dataset} ${computed.bestWithin.model} Text)` : "Within-Corpus Best F1",
      val: computed.bestWithin ? Number(computed.bestWithin.f1_mean) : null,
      color: "#38bdf8",
      note: "10x3 CV F1",
    },
    {
      label: computed.topValid ? `Top Non-Degenerate Cross (${computed.topValid.source} ${computed.topValid.model})` : "Top Valid Mean Cross F1",
      val: computed.topValid ? Number(computed.topValid.mean_cross_f1) : null,
      color: "#10b981",
      note: computed.topValid ? `${Number(computed.topValid.mean_rrs).toFixed(2)}% RRS` : "RRS",
    },
    {
      label: computed.bestABDense ? `A->B Dense Embedding (${computed.bestABDense.model})` : "A->B Dense Embedding",
      val: computed.bestABDense ? Number(computed.bestABDense.cross_f1) : null,
      color: "#38bdf8",
      note: "Outperforms sparse classical A->B",
    },
    {
      label: computed.worstAB ? "A->B Sparse Baseline (SVM Text)" : "A->B Sparse SVM",
      val: computed.worstAB ? Number(computed.worstAB.cross_f1) : null,
      color: "#f59e0b",
      note: computed.worstAB ? `FPR ${Number(computed.worstAB.fpr).toFixed(3)}` : "Transfer drop",
    },
    {
      label: computed.metaB ? "Dataset B Metadata-Only (SVM)" : "Metadata-Only Collapse",
      val: computed.metaB ? Number(computed.metaB.f1_mean) : null,
      color: "#ef4444",
      note: computed.metaB ? `${computed.metaB.all_spam_folds}/30 all-spam folds` : "Prior collapse",
    },
  ];

  return (
    <div className="container-xl" style={{ paddingTop: "2.2rem", paddingBottom: "4rem" }}>
      {/* Hero Grid */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(340px, 1fr))",
          gap: "1.75rem",
          alignItems: "start",
          marginBottom: "2.75rem",
        }}
      >
        <div>
          <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap", marginBottom: "0.9rem" }}>
            <span className="tag tag-sky">Cross-Corpus ML Benchmark</span>
            <span className="tag tag-emerald">Seed 42 Reproducible</span>
          </div>

          <h1
            style={{
              fontSize: "clamp(1.85rem, 3.2vw, 2.65rem)",
              lineHeight: 1.15,
              fontWeight: 700,
              marginBottom: "1rem",
            }}
          >
            Robust Spam Email Detection: Cross-Corpus Evaluation &amp; Dataset-Shift Analysis
          </h1>

          <p
            style={{
              color: "var(--text-secondary)",
              fontSize: "0.98rem",
              maxWidth: "58ch",
              marginBottom: "1.5rem",
            }}
          >
            High within-dataset cross-validation accuracy does not guarantee performance on unseen email
            sources. This benchmark tests five classical models across TF-IDF, BoW, metadata-only, scaled
            hybrid features, and dense embeddings under domain shift, HTML hidden-text evasion, and
            covariate drift monitoring.
          </p>

          <div style={{ display: "flex", gap: "0.75rem", flexWrap: "wrap", marginBottom: "1.5rem" }}>
            <button className="btn-primary" onClick={() => onNavigate("check", "/check")}>
              <ScanSearch size={16} />
              Inspect an Email
              <ArrowRight size={15} />
            </button>
            <button className="btn-secondary" onClick={() => onNavigate("shift", "/shift")}>
              <Activity size={16} />
              Cross-Corpus Matrix
            </button>
          </div>

          {/* Real Computed KPI Strip */}
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))",
              gap: "0.75rem",
            }}
          >
            <div className="panel" style={{ padding: "0.85rem" }}>
              <div className="mono" style={{ fontSize: "1.18rem", fontWeight: 700, color: "var(--sky)" }}>
                {computed.bestWithin ? Number(computed.bestWithin.f1_mean).toFixed(4) : "Loading..."}
              </div>
              <div style={{ fontSize: "0.76rem", fontWeight: 600 }}>Best Within-Corpus F1</div>
              <div style={{ fontSize: "0.7rem", color: "var(--text-muted)" }}>
                {computed.bestWithin ? `${computed.bestWithin.dataset} · ${computed.bestWithin.model}` : "10x3 CV"}
              </div>
            </div>

            <div className="panel" style={{ padding: "0.85rem" }}>
              <div className="mono" style={{ fontSize: "1.18rem", fontWeight: 700, color: "var(--emerald)" }}>
                {computed.topValid ? `${Number(computed.topValid.mean_rrs).toFixed(2)}%` : "Loading..."}
              </div>
              <div style={{ fontSize: "0.76rem", fontWeight: 600 }}>Top Non-Degenerate RRS</div>
              <div style={{ fontSize: "0.7rem", color: "var(--text-muted)" }}>
                {computed.topValid ? `${computed.topValid.source} · ${computed.topValid.model} (${computed.topValid.feature_config})` : "Retention leader"}
              </div>
            </div>

            <div className="panel" style={{ padding: "0.85rem" }}>
              <div className="mono" style={{ fontSize: "1.18rem", fontWeight: 700, color: "var(--amber)" }}>
                {computed.bestABDense ? Number(computed.bestABDense.cross_f1).toFixed(4) : "Loading..."}
              </div>
              <div style={{ fontSize: "0.76rem", fontWeight: 600 }}>Best A-&gt;B Transfer F1</div>
              <div style={{ fontSize: "0.7rem", color: "var(--text-muted)" }}>
                {computed.bestABDense ? computed.bestABDense.model : "Dense subword baseline"}
              </div>
            </div>

            <div className="panel" style={{ padding: "0.85rem" }}>
              <div className="mono" style={{ fontSize: "1.18rem", fontWeight: 700, color: "var(--emerald)" }}>
                {evasion.length > 0 ? `-${computed.worstSaltOff.toFixed(3)} -> -${computed.maxSaltDropOn.toFixed(3)}` : "Loading..."}
              </div>
              <div style={{ fontSize: "0.76rem", fontWeight: 600 }}>HTML Salt F1 Drop Guarded</div>
              <div style={{ fontSize: "0.7rem", color: "var(--text-muted)" }}>
                BeautifulSoup hidden-node stripper
              </div>
            </div>
          </div>
        </div>

        {/* Right Panel: Data-Driven Benchmark Comparison */}
        <div className="panel-elevated" style={{ padding: "1.25rem" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.9rem" }}>
            <div>
              <h2 style={{ fontSize: "1.05rem" }}>Measured Performance Degradation Under Shift</h2>
              <div style={{ fontSize: "0.76rem", color: "var(--text-secondary)" }}>
                Computed directly from saved evaluation tables in <code>results/tables/</code>
              </div>
            </div>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: "0.85rem" }}>
            {benchmarks.map((item) => (
              <div key={item.label}>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.8rem", marginBottom: 4 }}>
                  <span style={{ fontWeight: 600 }}>{item.label}</span>
                  <span className="mono" style={{ color: item.color, fontWeight: 700 }}>
                    {item.val != null ? item.val.toFixed(4) : "Loading..."}
                  </span>
                </div>
                <div style={{ height: 8, borderRadius: 4, background: "rgba(148, 163, 184, 0.14)", overflow: "hidden" }}>
                  <div
                    style={{
                      width: `${item.val != null ? item.val * 100 : 0}%`,
                      height: "100%",
                      background: item.color,
                      transition: "width 0.35s ease",
                    }}
                  />
                </div>
                <div style={{ fontSize: "0.71rem", color: "var(--text-muted)", marginTop: 2 }}>{item.note}</div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Three Corpora Summary Table/Cards */}
      <section style={{ marginBottom: "2.5rem" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-end", flexWrap: "wrap", gap: "0.75rem", marginBottom: "1rem" }}>
          <div>
            <span className="tag tag-sky" style={{ marginBottom: "0.4rem" }}>
              <Database size={12} /> Corpus Profiles
            </span>
            <h2 style={{ fontSize: "1.35rem" }}>Dataset Provenance &amp; Structural Differences</h2>
          </div>
          <button className="btn-secondary" onClick={() => onNavigate("research", "/research")}>
            View Publication Figures
          </button>
        </div>

        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fit, minmax(300px, 1fr))",
            gap: "1rem",
          }}
        >
          {[
            {
              key: "A",
              title: "Dataset A: TREC07 + Enron-Spam",
              role: "Source & Target (30,000 stratified)",
              desc: "Contains dataset-creator placeholder tokens: escapenumb (15,969 docs) and escapelong (4,711 docs), creating directional reliance.",
            },
            {
              key: "B",
              title: "Dataset B: Phishing Compilation",
              role: "Source & Target (Enron, Ling, CEAS08, Nazario, Nigerian, SpamAssassin)",
              desc: "Multi-source corpus with pre-stripped URLs and punctuation. Metadata-only collapses to all-spam (30/30 folds), while Text XGBoost yields 96.36% RRS.",
            },
            {
              key: "C",
              title: "Dataset C: Synthetic / LLM Corpus",
              role: "Target Only (9,956 deduplicated)",
              desc: "Compact vocabulary (526 cleaned words) with short average length (25.0 tokens). Yields 99.96% directional coverage into B but exposes Naive Bayes calibration drift.",
            },
          ].map((c) => {
            const row = corpora.find((r) => r.corpus === c.key);
            return (
              <div key={c.key} className="panel" style={{ padding: "1.15rem", display: "flex", flexDirection: "column", justifyContent: "space-between", gap: "0.85rem" }}>
                <div>
                  <div className="mono" style={{ fontSize: "0.72rem", color: "var(--sky)", fontWeight: 700, marginBottom: 4 }}>
                    CORPUS {c.key}
                  </div>
                  <h3 style={{ fontSize: "1.06rem", marginBottom: 4 }}>{c.title}</h3>
                  <div style={{ fontSize: "0.76rem", color: "var(--text-muted)", marginBottom: "0.6rem" }}>{c.role}</div>
                  <p style={{ fontSize: "0.84rem", color: "var(--text-secondary)", margin: 0 }}>{c.desc}</p>
                </div>
                <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: "0.5rem", paddingTop: "0.7rem", borderTop: "1px solid var(--border)" }}>
                  <div>
                    <div style={{ fontSize: "0.68rem", color: "var(--text-muted)" }}>Vocab Size</div>
                    <div className="mono" style={{ fontSize: "0.84rem", fontWeight: 600 }}>
                      {row ? Number(row.vocab_size).toLocaleString() : "Loading..."}
                    </div>
                  </div>
                  <div>
                    <div style={{ fontSize: "0.68rem", color: "var(--text-muted)" }}>Mean Tokens</div>
                    <div className="mono" style={{ fontSize: "0.84rem", fontWeight: 600 }}>
                      {row ? Number(row.mean_length_tokens).toFixed(1) : "Loading..."}
                    </div>
                  </div>
                  <div>
                    <div style={{ fontSize: "0.68rem", color: "var(--text-muted)" }}>Spam %</div>
                    <div className="mono" style={{ fontSize: "0.84rem", fontWeight: 600 }}>
                      {row ? `${Number(row.spam_pct).toFixed(1)}%` : "Loading..."}
                    </div>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </section>

      {/* Pipeline Stages */}
      <section className="panel" style={{ padding: "1.25rem" }}>
        <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", marginBottom: "0.95rem" }}>
          <GitBranch size={16} color="#38bdf8" />
          <h2 style={{ fontSize: "1.08rem" }}>Leakage-Safe Processing &amp; Deployment Pipeline</h2>
        </div>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(180px, 1fr))", gap: "0.75rem" }}>
          {PIPELINE_STAGES.map((s) => (
            <div key={s.step} style={{ padding: "0.85rem", borderRadius: 8, background: "var(--bg-subtle)", border: "1px solid var(--border)" }}>
              <div className="mono" style={{ fontSize: "0.7rem", color: "var(--sky)", fontWeight: 700, marginBottom: 4 }}>
                STEP {s.step}
              </div>
              <div style={{ fontSize: "0.85rem", fontWeight: 600, marginBottom: 4 }}>{s.title}</div>
              <div style={{ fontSize: "0.75rem", color: "var(--text-secondary)" }}>{s.desc}</div>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
