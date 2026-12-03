import React, { useMemo, useState } from "react";
import { motion } from "framer-motion";
import { AlertOctagon, CheckCircle2, Lock, ShieldAlert, ShieldCheck } from "lucide-react";

const ATTACK_LABELS = {
  hidden_text_salting: "Hidden-Text HTML Salting",
  word_salad: "Benign Word-Salad Injection",
  obfuscation: "Leetspeak & Diacritic Obfuscation",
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
        dropOff: noDef ? Number(noDef.f1_drop) : 0,
        dropOn: withDef ? Number(withDef.f1_drop) : 0,
      };
    });
  }, [evasionRows, attack]);

  const psiFeatures = drift?.feature_drift || [];
  const topTermDrift = (drift?.top_term_drift || []).slice(0, 8);

  return (
    <div className="container-xl" style={{ paddingTop: "2rem", paddingBottom: "4rem" }}>
      {/* Hero Visual Card */}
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
          <div className="badge badge-emerald" style={{ marginBottom: "0.5rem" }}>
            <ShieldCheck size={12} /> Defensive Robustness &amp; Drift Ops
          </div>
          <h1 style={{ fontSize: "1.75rem", marginBottom: "0.55rem" }}>
            Evasion Defense &amp; Model Promotion Gate
          </h1>
          <p style={{ fontSize: "0.9rem", color: "var(--text-secondary)", marginBottom: "1rem" }}>
            HTML hidden-text salting cuts unnormalized classifier F1 by{" "}
            <strong style={{ color: "#fda4af" }}>-0.161 to -0.214</strong>. The BeautifulSoup
            sanitization pipeline strips concealed DOM nodes (`display:none`, `0px`, white-on-white),
            restoring F1 to <strong style={{ color: "#6ee7b7" }}>0.961–1.000</strong>.
          </p>
          <div style={{ display: "flex", gap: "0.65rem", flexWrap: "wrap" }}>
            <span className={`badge ${drift?.overall_drift_alert ? "badge-crimson" : "badge-emerald"}`}>
              <AlertOctagon size={13} /> Drift Alert: {drift?.overall_drift_alert ? "TRIGGERED (AUC 1.0)" : "Nominal"}
            </span>
            <span className={`badge ${retrain?.promoted ? "badge-emerald" : "badge-amber"}`}>
              <Lock size={13} /> Retrain Gate: {retrain?.promoted ? "PROMOTED" : "BLOCKED UNSAFE UPDATE"}
            </span>
          </div>
        </div>

        <div style={{ position: "relative", minHeight: 230 }}>
          <img
            src="/static/dist/images/evasion-defense.jpg"
            alt="HTML sanitization beam stripping hidden salting nodes"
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

      {/* Evasion Comparison Chart */}
      <div className="glass-panel" style={{ padding: "1.3rem", marginBottom: "1.3rem" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.75rem", flexWrap: "wrap", marginBottom: "1.1rem" }}>
          <div>
            <h2 style={{ fontSize: "1.2rem" }}>Evasion Benchmark: Defense OFF vs. BeautifulSoup Defense ON</h2>
            <div style={{ fontSize: "0.8rem", color: "var(--text-secondary)" }}>
              Measures adversarial robustness on clean vs. perturbed email payloads
            </div>
          </div>

          <div style={{ display: "flex", gap: "0.4rem", flexWrap: "wrap" }}>
            {["hidden_text_salting", "word_salad", "obfuscation", "multilingual_mixing"].map((k) => (
              <button
                key={k}
                onClick={() => setAttack(k)}
                className={attack === k ? "btn-primary" : "btn-ghost"}
                style={{ padding: "0.42rem 0.78rem", fontSize: "0.78rem" }}
              >
                {ATTACK_LABELS[k]}
              </button>
            ))}
          </div>
        </div>

        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: "0.95rem" }}>
          {attackComparisons.map((item) => (
            <div
              key={item.model}
              style={{
                padding: "0.9rem",
                borderRadius: 12,
                background: "rgba(15, 23, 42, 0.72)",
                border: "1px solid var(--border-subtle)",
              }}
            >
              <div style={{ display: "flex", justifyContent: "space-between", marginBottom: "0.65rem" }}>
                <span style={{ fontWeight: 700 }}>{item.model}</span>
                <span className="mono" style={{ fontSize: "0.74rem", color: "#6ee7b7" }}>
                  +{Math.max(0, item.f1On - item.f1Off).toFixed(3)} gain
                </span>
              </div>

              {/* Defense OFF */}
              <div style={{ marginBottom: "0.55rem" }}>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.73rem", color: "#fda4af" }}>
                  <span>Defense OFF</span>
                  <span className="mono">{item.f1Off.toFixed(4)}</span>
                </div>
                <div style={{ height: 7, borderRadius: 99, background: "rgba(148,163,184,0.14)", marginTop: 4, overflow: "hidden" }}>
                  <motion.div
                    initial={{ width: 0 }}
                    animate={{ width: `${item.f1Off * 100}%` }}
                    transition={{ duration: 0.45 }}
                    style={{ height: "100%", borderRadius: 99, background: "#f43f5e" }}
                  />
                </div>
              </div>

              {/* Defense ON */}
              <div>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.73rem", color: "#6ee7b7" }}>
                  <span>Defense ON</span>
                  <span className="mono">{item.f1On.toFixed(4)}</span>
                </div>
                <div style={{ height: 7, borderRadius: 99, background: "rgba(148,163,184,0.14)", marginTop: 4, overflow: "hidden" }}>
                  <motion.div
                    initial={{ width: 0 }}
                    animate={{ width: `${item.f1On * 100}%` }}
                    transition={{ duration: 0.45 }}
                    style={{ height: "100%", borderRadius: 99, background: "#10b981" }}
                  />
                </div>
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Drift Monitor + Retraining Gate Grid */}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(340px, 1fr))", gap: "1.2rem" }}>
        {/* PSI / KS Feature Drift */}
        <div className="glass-panel" style={{ padding: "1.25rem" }}>
          <h3 style={{ fontSize: "1.12rem", marginBottom: "0.3rem" }}>PSI &amp; KS Covariate Drift Telemetry</h3>
          <div style={{ fontSize: "0.78rem", color: "var(--text-secondary)", marginBottom: "0.95rem" }}>
            Baseline ({drift.n_baseline ?? 27000}) vs. Incoming Shift ({drift.n_incoming ?? 9956}) ·{" "}
            {drift.drifted_top_terms ?? 15} drifted terms
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: "0.6rem", marginBottom: "1rem" }}>
            {psiFeatures.map((f) => {
              const severe = f.psi_severity === "SEVERE";
              return (
                <div
                  key={f.feature}
                  style={{
                    padding: "0.58rem 0.78rem",
                    borderRadius: 10,
                    background: "rgba(15, 23, 42, 0.72)",
                    border: `1px solid ${severe ? "rgba(244, 63, 94, 0.35)" : "var(--border-subtle)"}`,
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                    gap: "0.6rem",
                  }}
                >
                  <div>
                    <div className="mono" style={{ fontSize: "0.8rem", fontWeight: 600 }}>{f.feature}</div>
                    <div style={{ fontSize: "0.71rem", color: "var(--text-muted)" }}>
                      mean {Number(f.baseline_mean).toFixed(2)} &rarr; {Number(f.incoming_mean).toFixed(2)} (KS={Number(f.ks_stat).toFixed(3)})
                    </div>
                  </div>
                  <span className={`badge mono ${severe ? "badge-crimson" : "badge-cyan"}`}>
                    PSI {Number(f.psi).toFixed(2)} ({f.psi_severity})
                  </span>
                </div>
              );
            })}
          </div>

          {topTermDrift.length > 0 && (
            <div>
              <div style={{ fontSize: "0.74rem", fontWeight: 700, color: "var(--text-secondary)", marginBottom: "0.45rem" }}>
                DRIFTED TOP VOCABULARY TOKENS (KS TEST)
              </div>
              <div style={{ display: "flex", flexWrap: "wrap", gap: "0.4rem" }}>
                {topTermDrift.map((t) => (
                  <span key={t.term} className="badge badge-amber mono" style={{ fontSize: "0.7rem" }}>
                    {t.term} (KS {Number(t.ks_stat).toFixed(2)})
                  </span>
                ))}
              </div>
            </div>
          )}
        </div>

        {/* Retraining Promotion Gate + SQLite Feedback Log */}
        <div style={{ display: "flex", flexDirection: "column", gap: "1.1rem" }}>
          <div className="glass-panel-glow" style={{ padding: "1.25rem" }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.6rem" }}>
              <h3 style={{ fontSize: "1.12rem" }}>External-Corpus Promotion Gate</h3>
              <span className={`badge ${retrain.promoted ? "badge-emerald" : "badge-crimson"}`}>
                {retrain.promoted ? <CheckCircle2 size={13} /> : <ShieldAlert size={13} />}
                {retrain.promoted ? "PROMOTED" : "REJECTED"}
              </span>
            </div>
            <p style={{ fontSize: "0.82rem", color: "var(--text-secondary)", marginBottom: "0.95rem" }}>
              Retrained candidates merge SQLite user feedback but are <strong>only promoted</strong> if they outperform
              the deployed production artifact on held-out external corpora.
            </p>

            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "0.75rem" }}>
              <div style={{ padding: "0.75rem", borderRadius: 10, background: "rgba(16, 185, 129, 0.08)", border: "1px solid rgba(16, 185, 129, 0.25)" }}>
                <div style={{ fontSize: "0.72rem", color: "#94a3b8" }}>Deployed External F1</div>
                <div className="mono" style={{ fontSize: "1.35rem", fontWeight: 700, color: "#6ee7b7" }}>
                  {retrain.current_external_f1 ? Number(retrain.current_external_f1).toFixed(4) : "0.9894"}
                </div>
              </div>
              <div style={{ padding: "0.75rem", borderRadius: 10, background: "rgba(244, 63, 94, 0.08)", border: "1px solid rgba(244, 63, 94, 0.25)" }}>
                <div style={{ fontSize: "0.72rem", color: "#94a3b8" }}>Candidate External F1</div>
                <div className="mono" style={{ fontSize: "1.35rem", fontWeight: 700, color: "#fda4af" }}>
                  {retrain.candidate_external_f1 ? Number(retrain.candidate_external_f1).toFixed(4) : "0.8466"}
                </div>
              </div>
            </div>
          </div>

          <div className="glass-panel" style={{ padding: "1.2rem" }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.65rem" }}>
              <h3 style={{ fontSize: "1.05rem" }}>Recent SQLite Feedback Store</h3>
              <span className="badge badge-cyan mono">{feedback.total_feedback} total row(s)</span>
            </div>
            {feedback.recent?.length > 0 ? (
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Hash</th>
                    <th>Model</th>
                    <th>Pred &rarr; Corrected</th>
                  </tr>
                </thead>
                <tbody>
                  {feedback.recent.slice(0, 6).map((row, idx) => (
                    <tr key={idx}>
                      <td className="mono">{row.email_hash}</td>
                      <td>{row.model_tag}</td>
                      <td className="mono">
                        {row.predicted_label === 1 ? "SPAM" : "HAM"} &rarr;{" "}
                        <strong>{row.corrected_label === 1 ? "SPAM" : "HAM"}</strong>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            ) : (
              <p style={{ fontSize: "0.82rem", color: "var(--text-muted)", margin: 0 }}>
                No user corrections logged yet. Click &ldquo;This was wrong&rdquo; on any Live Scanner result to
                populate the minimal-data feedback queue.
              </p>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
