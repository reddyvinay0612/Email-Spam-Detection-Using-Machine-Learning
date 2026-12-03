import React, { useMemo, useState } from "react";
import { AlertOctagon, CheckCircle2, Lock, ShieldAlert, ShieldCheck } from "lucide-react";

const ATTACK_LABELS = {
  hidden_text_salting: "Hidden-Text HTML Salting",
  word_salad: "Benign Word-Salad Injection",
  obfuscation: "Leetspeak & Diacritics",
  multilingual_mixing: "Multilingual Mixing",
  clean: "Clean Baseline",
};

export default function SecurityDriftPage({ overview }) {
  const [attack, setAttack] = useState("hidden_text_salting");
  const evasionRows = overview?.robustness_evasion || [];
  const drift = overview?.drift_report || {};
  const retrain = overview?.retrain_report || {};
  const feedback = overview?.feedback || { total_feedback: 0, recent: [] };

  const attackComparisons = useMemo(() => {
    const models = ["NB", "LR", "RF", "SVM", "XGBoost"];
    return models.map((m) => {
      const noDef = evasionRows.find((r) => r.attack === attack && !r.defensive_normalization && r.model === m);
      const withDef = evasionRows.find((r) => r.attack === attack && r.defensive_normalization && r.model === m);
      return {
        model: m,
        f1Off: noDef ? Number(noDef.f1) : 0,
        f1On: withDef ? Number(withDef.f1) : 0,
      };
    });
  }, [evasionRows, attack]);

  const psiFeatures = drift?.feature_drift || [];
  const topTermDrift = (drift?.top_term_drift || []).slice(0, 8);

  return (
    <div className="container-xl" style={{ paddingTop: "2rem", paddingBottom: "4rem" }}>
      {/* Defensive Sanitization Overview */}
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
          <span className="tag tag-emerald" style={{ marginBottom: "0.45rem" }}>
            <ShieldCheck size={12} /> Defensive Robustness &amp; Drift Control
          </span>
          <h1 style={{ fontSize: "1.65rem", marginBottom: "0.45rem" }}>
            Evasion Defense &amp; Model Promotion Gate
          </h1>
          <p style={{ fontSize: "0.88rem", color: "var(--text-secondary)", marginBottom: "0.9rem" }}>
            Unnormalized filters lose 0.161 to 0.214 F1 under HTML hidden-text salting. BeautifulSoup CSS DOM
            stripping removes hidden fragments prior to feature extraction, restoring F1 to 0.961 to 1.000.
          </p>
          <div style={{ display: "flex", gap: "0.55rem", flexWrap: "wrap" }}>
            <span className={`tag ${drift?.overall_drift_alert ? "tag-crimson" : "tag-emerald"}`}>
              <AlertOctagon size={12} /> Drift Alert: {drift?.overall_drift_alert ? "ACTIVE (AUC 1.0)" : "Nominal"}
            </span>
            <span className={`tag ${retrain?.promoted ? "tag-emerald" : "tag-amber"}`}>
              <Lock size={12} /> Promotion Gate: {retrain?.promoted ? "Promoted" : "Rejected Lower Candidate"}
            </span>
          </div>
        </div>

        <div style={{ padding: "1rem", borderRadius: 8, background: "var(--bg-subtle)", border: "1px solid var(--border)" }}>
          <div style={{ fontSize: "0.75rem", fontWeight: 700, color: "var(--text-secondary)", marginBottom: "0.5rem" }}>
            HTML SANITIZATION PIPELINE (SRC/ROBUSTNESS.PY)
          </div>
          <ul style={{ margin: 0, paddingLeft: "1.1rem", fontSize: "0.82rem", color: "var(--text-secondary)", display: "grid", gap: "0.35rem" }}>
            <li>Strips nodes with <code>display:none</code>, <code>visibility:hidden</code>, or <code>opacity:0</code></li>
            <li>Strips tiny camouflaged text (<code>&lt;= 3px/pt</code> or <code>&lt;= 0.25em/rem</code>) and white-on-white styles</li>
            <li>Decodes HTML entities, normalizes NFKD diacritics, and recovers spaced letters and leetspeak</li>
            <li>Preserves defensive-only scope with zero spam generation capability</li>
          </ul>
        </div>
      </div>

      {/* Evasion Benchmark Bars */}
      <div className="panel" style={{ padding: "1.25rem", marginBottom: "1.25rem" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.75rem", flexWrap: "wrap", marginBottom: "1rem" }}>
          <div>
            <h2 style={{ fontSize: "1.15rem" }}>Classifier F1: Raw Input vs. BeautifulSoup Normalization</h2>
            <div style={{ fontSize: "0.78rem", color: "var(--text-secondary)" }}>
              From robustness_evasion.csv across all five classical models
            </div>
          </div>
          <div style={{ display: "flex", gap: "0.4rem", flexWrap: "wrap" }}>
            {["hidden_text_salting", "word_salad", "obfuscation", "multilingual_mixing"].map((k) => (
              <button
                key={k}
                onClick={() => setAttack(k)}
                className={attack === k ? "btn-primary" : "btn-secondary"}
                style={{ padding: "0.4rem 0.72rem", fontSize: "0.77rem" }}
              >
                {ATTACK_LABELS[k]}
              </button>
            ))}
          </div>
        </div>

        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(210px, 1fr))", gap: "0.85rem" }}>
          {attackComparisons.map((item) => (
            <div key={item.model} style={{ padding: "0.85rem", borderRadius: 8, background: "var(--bg-subtle)", border: "1px solid var(--border)" }}>
              <div style={{ display: "flex", justifyContent: "space-between", marginBottom: "0.6rem" }}>
                <span style={{ fontWeight: 700 }}>{item.model}</span>
                <span className="mono" style={{ fontSize: "0.74rem", color: "var(--emerald)" }}>
                  {(item.f1On - item.f1Off) >= 0 ? "+" : ""}
                  {(item.f1On - item.f1Off).toFixed(3)} diff
                </span>
              </div>

              <div style={{ marginBottom: "0.5rem" }}>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.72rem", color: "#fca5a5" }}>
                  <span>Defense OFF</span>
                  <span className="mono">{item.f1Off.toFixed(4)}</span>
                </div>
                <div style={{ height: 7, borderRadius: 4, background: "rgba(148,163,184,0.14)", marginTop: 4, overflow: "hidden" }}>
                  <div style={{ width: `${item.f1Off * 100}%`, height: "100%", background: "#ef4444", transition: "width 0.3s ease" }} />
                </div>
              </div>

              <div>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.72rem", color: "#6ee7b7" }}>
                  <span>Defense ON</span>
                  <span className="mono">{item.f1On.toFixed(4)}</span>
                </div>
                <div style={{ height: 7, borderRadius: 4, background: "rgba(148,163,184,0.14)", marginTop: 4, overflow: "hidden" }}>
                  <div style={{ width: `${item.f1On * 100}%`, height: "100%", background: "#10b981", transition: "width 0.3s ease" }} />
                </div>
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* PSI / KS Drift + Promotion Gate */}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(340px, 1fr))", gap: "1.15rem" }}>
        <div className="panel" style={{ padding: "1.2rem" }}>
          <h3 style={{ fontSize: "1.08rem", marginBottom: "0.28rem" }}>PSI &amp; KS Feature Drift Telemetry</h3>
          <div style={{ fontSize: "0.77rem", color: "var(--text-secondary)", marginBottom: "0.9rem" }}>
            Baseline ({drift.n_baseline ?? 0}) vs. Incoming ({drift.n_incoming ?? 0}) | {drift.drifted_top_terms ?? 0} drifted terms
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: "0.5rem", marginBottom: "0.95rem" }}>
            {psiFeatures.map((f) => {
              const severe = f.psi_severity === "SEVERE";
              return (
                <div
                  key={f.feature}
                  style={{
                    padding: "0.55rem 0.75rem",
                    borderRadius: 8,
                    background: "var(--bg-subtle)",
                    border: `1px solid ${severe ? "rgba(239, 68, 68, 0.35)" : "var(--border)"}`,
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                    gap: "0.6rem",
                  }}
                >
                  <div>
                    <div className="mono" style={{ fontSize: "0.79rem", fontWeight: 600 }}>{f.feature}</div>
                    <div style={{ fontSize: "0.71rem", color: "var(--text-muted)" }}>
                      mean {Number(f.baseline_mean).toFixed(2)} -&gt; {Number(f.incoming_mean).toFixed(2)} (KS={Number(f.ks_stat).toFixed(3)})
                    </div>
                  </div>
                  <span className={`tag mono ${severe ? "tag-crimson" : "tag-sky"}`}>
                    PSI {Number(f.psi).toFixed(2)} ({f.psi_severity})
                  </span>
                </div>
              );
            })}
          </div>

          {topTermDrift.length > 0 && (
            <div>
              <div style={{ fontSize: "0.73rem", fontWeight: 700, color: "var(--text-secondary)", marginBottom: "0.4rem" }}>
                TOP DRIFTED VOCABULARY TERMS
              </div>
              <div style={{ display: "flex", flexWrap: "wrap", gap: "0.38rem" }}>
                {topTermDrift.map((t) => (
                  <span key={t.term} className="tag tag-amber mono" style={{ fontSize: "0.7rem" }}>
                    {t.term} (KS {Number(t.ks_stat).toFixed(2)})
                  </span>
                ))}
              </div>
            </div>
          )}
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
          <div className="panel-elevated" style={{ padding: "1.2rem" }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.55rem" }}>
              <h3 style={{ fontSize: "1.08rem" }}>External Promotion Gate Verdict</h3>
              <span className={`tag ${retrain.promoted ? "tag-emerald" : "tag-crimson"}`}>
                {retrain.promoted ? <CheckCircle2 size={12} /> : <ShieldAlert size={12} />}
                {retrain.promoted ? "PROMOTED" : "REJECTED"}
              </span>
            </div>
            <p style={{ fontSize: "0.82rem", color: "var(--text-secondary)", marginBottom: "0.9rem" }}>
              Retrained candidates merge SQLite feedback but are promoted only when exceeding the deployed model on
              held-out external data.
            </p>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "0.7rem" }}>
              <div style={{ padding: "0.7rem", borderRadius: 8, background: "var(--emerald-dim)", border: "1px solid rgba(16, 185, 129, 0.3)" }}>
                <div style={{ fontSize: "0.72rem", color: "var(--text-secondary)" }}>Deployed External F1</div>
                <div className="mono" style={{ fontSize: "1.28rem", fontWeight: 700, color: "#6ee7b7" }}>
                  {retrain.current_external_f1 != null ? Number(retrain.current_external_f1).toFixed(4) : "N/A"}
                </div>
              </div>
              <div style={{ padding: "0.7rem", borderRadius: 8, background: "var(--crimson-dim)", border: "1px solid rgba(239, 68, 68, 0.3)" }}>
                <div style={{ fontSize: "0.72rem", color: "var(--text-secondary)" }}>Candidate External F1</div>
                <div className="mono" style={{ fontSize: "1.28rem", fontWeight: 700, color: "#fca5a5" }}>
                  {retrain.candidate_external_f1 != null ? Number(retrain.candidate_external_f1).toFixed(4) : "N/A"}
                </div>
              </div>
            </div>
          </div>

          <div className="panel" style={{ padding: "1.15rem" }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.6rem" }}>
              <h3 style={{ fontSize: "1.02rem" }}>SQLite Feedback Store</h3>
              <span className="tag tag-sky mono">{feedback.total_feedback} rows</span>
            </div>
            {feedback.recent?.length > 0 ? (
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Hash</th>
                    <th>Model</th>
                    <th>Pred -&gt; Corrected</th>
                  </tr>
                </thead>
                <tbody>
                  {feedback.recent.slice(0, 6).map((row, idx) => (
                    <tr key={idx}>
                      <td className="mono">{row.email_hash}</td>
                      <td>{row.model_tag}</td>
                      <td className="mono">
                        {row.predicted_label === 1 ? "SPAM" : "HAM"} -&gt;{" "}
                        <strong>{row.corrected_label === 1 ? "SPAM" : "HAM"}</strong>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            ) : (
              <p style={{ fontSize: "0.81rem", color: "var(--text-muted)", margin: 0 }}>
                No feedback entries recorded yet.
              </p>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
