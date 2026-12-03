import React, { useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Cpu,
  FileUp,
  FlaskConical,
  GitCompare,
  Lock,
  Send,
  Shield,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import { EMAIL_PRESETS } from "../data/presets";

function ThreatGauge({ probability, label, scoreType, rawScore }) {
  const isSpam = label === "SPAM";
  const pct = Math.max(0, Math.min(100, Math.round((probability ?? 0) * 1000) / 10));
  const radius = 78;
  const circumference = Math.PI * radius; // semicircle
  const strokeDashoffset = circumference * (1 - pct / 100);
  const strokeColor = isSpam ? "#f43f5e" : "#10b981";

  return (
    <div style={{ display: "flex", flexDirection: "column", alignItems: "center", padding: "0.5rem 0" }}>
      <svg viewBox="0 0 200 118" style={{ width: 220, height: 130, overflow: "visible" }}>
        <path
          d="M 22 102 A 78 78 0 0 1 178 102"
          fill="none"
          stroke="rgba(148, 163, 184, 0.16)"
          strokeWidth="14"
          strokeLinecap="round"
        />
        <motion.path
          d="M 22 102 A 78 78 0 0 1 178 102"
          fill="none"
          stroke={strokeColor}
          strokeWidth="14"
          strokeLinecap="round"
          strokeDasharray={circumference}
          initial={{ strokeDashoffset: circumference }}
          animate={{ strokeDashoffset }}
          transition={{ duration: 0.75, ease: [0.22, 1, 0.36, 1] }}
          style={{ filter: `drop-shadow(0 0 10px ${strokeColor}66)` }}
        />
        <text
          x="100"
          y="78"
          textAnchor="middle"
          fill={strokeColor}
          fontSize="24"
          fontWeight="700"
          fontFamily="JetBrains Mono, monospace"
        >
          {pct.toFixed(1)}%
        </text>
        <text
          x="100"
          y="98"
          textAnchor="middle"
          fill="#94a3b8"
          fontSize="10"
          fontFamily="Plus Jakarta Sans, sans-serif"
        >
          SPAM CONFIDENCE ({scoreType === "decision_margin" ? `margin ${rawScore}` : `p=${probability}`})
        </text>
      </svg>

      <div
        className={`badge ${isSpam ? "badge-crimson" : "badge-emerald"}`}
        style={{ fontSize: "0.9rem", padding: "0.38rem 1rem", marginTop: -4 }}
      >
        {isSpam ? <ShieldAlert size={16} /> : <ShieldCheck size={16} />}
        <span>VERDICT: {label}</span>
      </div>
    </div>
  );
}

export default function ScannerPage({ overview, onFeedbackRecorded }) {
  const models = overview?.models || [];
  const [emailText, setEmailText] = useState(EMAIL_PRESETS[2].text);
  const [selectedModel, setSelectedModel] = useState("default_best_retention");
  const [defenseOn, setDefenseOn] = useState(true);
  const [loading, setLoading] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [abCompare, setAbCompare] = useState(null);
  const [showTokens, setShowTokens] = useState(false);
  const [feedbackState, setFeedbackState] = useState(null);
  const fileInputRef = useRef(null);

  const runScan = async (overrideDefense = null) => {
    const trimmed = emailText.trim();
    if (!trimmed) {
      setError("Please paste email text / HTML or drop a .eml file first.");
      return;
    }
    setError("");
    setLoading(true);
    setFeedbackState(null);
    setAbCompare(null);

    try {
      const useDef = overrideDefense !== null ? overrideDefense : defenseOn;
      const res = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text: trimmed,
          model_tag: selectedModel,
          defensive_normalization: useDef,
        }),
      });
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({}));
        throw new Error(errBody.detail || `Server returned ${res.status}`);
      }
      const data = await res.json();
      setResult(data);
    } catch (e) {
      setError(e.message || "Prediction request failed.");
    } finally {
      setLoading(false);
    }
  };

  const runAbDefenseCompare = async () => {
    const trimmed = emailText.trim();
    if (!trimmed) {
      setError("Paste HTML or email text first to compare Defense ON vs OFF.");
      return;
    }
    setError("");
    setLoading(true);
    setFeedbackState(null);
    try {
      const [onRes, offRes] = await Promise.all([
        fetch("/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text: trimmed, model_tag: selectedModel, defensive_normalization: true }),
        }),
        fetch("/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text: trimmed, model_tag: selectedModel, defensive_normalization: false }),
        }),
      ]);
      const [onData, offData] = await Promise.all([onRes.json(), offRes.json()]);
      setResult(defenseOn ? onData : offData);
      setAbCompare({ on: onData, off: offData });
    } catch (e) {
      setError(e.message || "A/B comparison failed.");
    } finally {
      setLoading(false);
    }
  };

  const handleEmlUpload = async (file) => {
    if (!file) return;
    setError("");
    setLoading(true);
    setFeedbackState(null);
    setAbCompare(null);
    try {
      const fd = new FormData();
      fd.append("eml_file", file);
      fd.append("model_tag", selectedModel);
      fd.append("defensive_normalization", String(defenseOn));
      const res = await fetch("/api/predict-eml", { method: "POST", body: fd });
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({}));
        throw new Error(errBody.detail || `Upload failed (${res.status})`);
      }
      const data = await res.json();
      if (data.extracted_preview) {
        setEmailText(data.extracted_preview);
      }
      setResult(data);
    } catch (e) {
      setError(e.message || "Could not parse .eml upload.");
    } finally {
      setLoading(false);
    }
  };

  const submitFeedback = async () => {
    if (!result) return;
    const corrected = result.label_int === 1 ? 0 : 1;
    try {
      const res = await fetch("/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          email_hash: result.email_hash,
          model_tag: result.model_tag,
          predicted_label: result.label_int,
          corrected_label: corrected,
          clean_text: result.clean_text,
          metadata: result.metadata,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Feedback request failed");
      setFeedbackState(data);
      if (onFeedbackRecorded) onFeedbackRecorded();
    } catch (e) {
      setError(e.message || "Could not log feedback.");
    }
  };

  const maxContrib = Math.max(
    ...(result?.top_terms || []).map((t) => Math.abs(t.contribution || 0)),
    1e-6
  );

  return (
    <div className="container-xl" style={{ paddingTop: "2rem", paddingBottom: "4rem" }}>
      <div style={{ marginBottom: "1.4rem" }}>
        <div className="badge badge-cyan" style={{ marginBottom: "0.45rem" }}>
          <Sparkles size={12} /> Interactive Inference &amp; Explainability
        </div>
        <h1 style={{ fontSize: "1.85rem", marginBottom: "0.35rem" }}>
          Live Email Threat &amp; Shift Scanner
        </h1>
        <p style={{ color: "var(--text-secondary)", margin: 0, maxWidth: "68ch", fontSize: "0.93rem" }}>
          Test raw text, HTML payloads, or <code>.eml</code> archives across all 6 trained cross-corpus models,
          inspect local contributing tokens, and toggle BeautifulSoup HTML hidden-text stripping live.
        </p>
      </div>

      {/* Presets Strip */}
      <div
        className="glass-panel"
        style={{ padding: "0.9rem 1.05rem", marginBottom: "1.25rem", display: "flex", alignItems: "center", gap: "0.6rem", flexWrap: "wrap" }}
      >
        <span style={{ fontSize: "0.78rem", fontWeight: 700, color: "var(--text-secondary)", display: "inline-flex", alignItems: "center", gap: 5 }}>
          <FlaskConical size={14} color="#22d3ee" /> Quick Presets:
        </span>
        {EMAIL_PRESETS.map((p) => (
          <button
            key={p.id}
            onClick={() => {
              setEmailText(p.text);
              setError("");
            }}
            className="btn-ghost"
            style={{ padding: "0.36rem 0.72rem", fontSize: "0.78rem", borderRadius: 8 }}
          >
            <span>{p.label}</span>
            <span className={`badge badge-${p.tone}`} style={{ fontSize: "0.66rem", padding: "0.1rem 0.42rem" }}>
              {p.badge}
            </span>
          </button>
        ))}
      </div>

      {/* Main Split Workspace */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(360px, 1fr))",
          gap: "1.25rem",
          alignItems: "start",
        }}
      >
        {/* Left: Input + Model Controls */}
        <div className="glass-panel" style={{ padding: "1.25rem", position: "relative" }}>
          {loading && <div className="scan-beam-overlay" />}

          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.65rem" }}>
            <label style={{ fontSize: "0.86rem", fontWeight: 700 }}>
              Raw Email / HTML Body
            </label>
            <span className="mono" style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>
              {emailText.length} chars
            </span>
          </div>

          <textarea
            value={emailText}
            onChange={(e) => setEmailText(e.target.value)}
            rows={10}
            placeholder="Paste email subject, plain text, or raw HTML body..."
            style={{
              width: "100%",
              borderRadius: 12,
              border: "1px solid var(--border-subtle)",
              background: "rgba(5, 8, 17, 0.85)",
              color: "var(--text-primary)",
              padding: "0.9rem",
              fontFamily: "var(--font-mono)",
              fontSize: "0.82rem",
              resize: "vertical",
              outline: "none",
              marginBottom: "0.9rem",
            }}
          />

          {/* Drag & Drop .eml Dropzone */}
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragOver(true);
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragOver(false);
              const f = e.dataTransfer?.files?.[0];
              if (f) handleEmlUpload(f);
            }}
            onClick={() => fileInputRef.current?.click()}
            style={{
              border: `1.5px dashed ${dragOver ? "#22d3ee" : "rgba(148, 163, 184, 0.25)"}`,
              background: dragOver ? "rgba(34, 211, 238, 0.08)" : "rgba(15, 23, 42, 0.48)",
              borderRadius: 12,
              padding: "0.75rem 1rem",
              cursor: "pointer",
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: "0.75rem",
              marginBottom: "1rem",
              transition: "all 0.16s ease",
            }}
          >
            <div style={{ display: "flex", alignItems: "center", gap: "0.65rem" }}>
              <FileUp size={18} color="#22d3ee" />
              <div>
                <div style={{ fontSize: "0.82rem", fontWeight: 600 }}>
                  Drop or upload a <code>.eml</code> RFC-5322 email file
                </div>
                <div style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>
                  Extracts headers, text/plain &amp; text/html MIME parts automatically
                </div>
              </div>
            </div>
            <input
              ref={fileInputRef}
              type="file"
              accept=".eml,message/rfc822"
              style={{ display: "none" }}
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) handleEmlUpload(f);
              }}
            />
            <span className="badge badge-cyan">Browse .eml</span>
          </div>

          {/* Model Selection & Defense Switch */}
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fit, minmax(210px, 1fr))",
              gap: "0.85rem",
              marginBottom: "1.05rem",
            }}
          >
            <div>
              <label style={{ display: "block", fontSize: "0.78rem", color: "var(--text-secondary)", marginBottom: 6 }}>
                <Cpu size={13} style={{ verticalAlign: "-2px" }} /> Classifier Artifact
              </label>
              <select
                value={selectedModel}
                onChange={(e) => setSelectedModel(e.target.value)}
                style={{
                  width: "100%",
                  padding: "0.62rem 0.75rem",
                  borderRadius: 10,
                  background: "rgba(5, 8, 17, 0.9)",
                  border: "1px solid var(--border-subtle)",
                  color: "var(--text-primary)",
                  fontSize: "0.82rem",
                }}
              >
                {models.length > 0 ? (
                  models.map((m) => (
                    <option key={m.tag} value={m.tag}>
                      {m.model_name} ({m.feature_config}, Src {m.source_corpus}
                      {m.is_default ? ` · DEFAULT ${m.mean_cross_rrs_pct}% RRS` : ""})
                    </option>
                  ))
                ) : (
                  <option value="default_best_retention">XGBoost (Text, Source B · Default 96.36% RRS)</option>
                )}
              </select>
            </div>

            <div
              onClick={() => setDefenseOn((prev) => !prev)}
              style={{
                padding: "0.62rem 0.85rem",
                borderRadius: 10,
                border: `1px solid ${defenseOn ? "rgba(16, 185, 129, 0.4)" : "rgba(244, 63, 94, 0.35)"}`,
                background: defenseOn ? "rgba(16, 185, 129, 0.08)" : "rgba(244, 63, 94, 0.08)",
                cursor: "pointer",
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                gap: "0.6rem",
              }}
            >
              <div>
                <div style={{ fontSize: "0.8rem", fontWeight: 700, color: defenseOn ? "#6ee7b7" : "#fda4af" }}>
                  HTML Defense: {defenseOn ? "ENABLED" : "BYPASSED"}
                </div>
                <div style={{ fontSize: "0.7rem", color: "var(--text-secondary)" }}>
                  Strip hidden text &amp; normalize leetspeak
                </div>
              </div>
              <div
                style={{
                  width: 40,
                  height: 22,
                  borderRadius: 99,
                  background: defenseOn ? "#10b981" : "#475569",
                  position: "relative",
                  flexShrink: 0,
                  transition: "background 0.2s",
                }}
              >
                <span
                  style={{
                    position: "absolute",
                    top: 3,
                    left: defenseOn ? 21 : 3,
                    width: 16,
                    height: 16,
                    borderRadius: "50%",
                    background: "#fff",
                    transition: "left 0.18s ease",
                  }}
                />
              </div>
            </div>
          </div>

          {error && (
            <div className="badge badge-crimson" style={{ width: "100%", borderRadius: 10, padding: "0.6rem 0.85rem", marginBottom: "0.9rem" }}>
              <AlertTriangle size={15} /> {error}
            </div>
          )}

          {/* Action Buttons */}
          <div style={{ display: "flex", gap: "0.75rem", flexWrap: "wrap" }}>
            <button className="btn-primary" disabled={loading} onClick={() => runScan()} style={{ flex: 1 }}>
              <Send size={16} />
              {loading ? "Analyzing Payload..." : "Run Classification"}
            </button>
            <button
              className="btn-ghost"
              disabled={loading}
              onClick={runAbDefenseCompare}
              title="Compare prediction with HTML Defense ON vs OFF"
            >
              <GitCompare size={16} />
              Compare Defense ON vs OFF
            </button>
          </div>
        </div>

        {/* Right: Results, Explainability, Warning Flags & Feedback */}
        <div style={{ display: "flex", flexDirection: "column", gap: "1.1rem" }}>
          <AnimatePresence mode="wait">
            {!result ? (
              <motion.div
                key="empty"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                className="glass-panel"
                style={{ padding: "2.4rem 1.5rem", textAlign: "center" }}
              >
                <Shield size={42} color="#22d3ee" style={{ marginBottom: "0.75rem", opacity: 0.85 }} />
                <h3 style={{ fontSize: "1.15rem", marginBottom: "0.4rem" }}>Ready to Inspect Incoming Mail</h3>
                <p style={{ color: "var(--text-secondary)", fontSize: "0.88rem", margin: 0 }}>
                  Click <strong>Run Classification</strong> (or <strong>Compare Defense ON vs OFF</strong> on the
                  pre-loaded Hidden-Text HTML Attack) to view real-time probability, warning flags, and token attributions.
                </p>
              </motion.div>
            ) : (
              <motion.div
                key={`${result.email_hash}-${result.label}-${result.defensive_normalization}`}
                initial={{ opacity: 0, y: 14 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -10 }}
                transition={{ duration: 0.28 }}
                style={{ display: "flex", flexDirection: "column", gap: "1rem" }}
              >
                {/* Verdict Card */}
                <div className="glass-panel-glow" style={{ padding: "1.25rem" }}>
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.5rem" }}>
                    <span className="mono" style={{ fontSize: "0.73rem", color: "var(--text-secondary)" }}>
                      SHA-256: {result.email_hash.slice(0, 16)}...
                    </span>
                    <span className="badge badge-cyan mono">
                      {result.model_meta?.model_name || result.model_tag} · {result.inference_ms ?? "<10"} ms
                    </span>
                  </div>

                  <ThreatGauge
                    probability={result.spam_probability}
                    label={result.label}
                    scoreType={result.score_type}
                    rawScore={result.raw_score}
                  />

                  {/* Side-by-Side A/B Defense Result if triggered */}
                  {abCompare && (
                    <div
                      style={{
                        marginTop: "0.85rem",
                        padding: "0.75rem",
                        borderRadius: 12,
                        background: "rgba(15, 23, 42, 0.72)",
                        border: "1px solid rgba(34, 211, 238, 0.28)",
                        display: "grid",
                        gridTemplateColumns: "1fr 1fr",
                        gap: "0.75rem",
                      }}
                    >
                      <div>
                        <div style={{ fontSize: "0.72rem", color: "#6ee7b7", fontWeight: 700 }}>Defense ENABLED</div>
                        <div className="mono" style={{ fontSize: "0.95rem", fontWeight: 700 }}>
                          {abCompare.on.label} ({(abCompare.on.spam_probability * 100).toFixed(1)}%)
                        </div>
                        <div style={{ fontSize: "0.71rem", color: "var(--text-muted)" }}>
                          {abCompare.on.hidden_chars_removed || 0} hidden chars stripped
                        </div>
                      </div>
                      <div>
                        <div style={{ fontSize: "0.72rem", color: "#fda4af", fontWeight: 700 }}>Defense BYPASSED</div>
                        <div className="mono" style={{ fontSize: "0.95rem", fontWeight: 700 }}>
                          {abCompare.off.label} ({(abCompare.off.spam_probability * 100).toFixed(1)}%)
                        </div>
                        <div style={{ fontSize: "0.71rem", color: "var(--text-muted)" }}>
                          Raw unstripped HTML payload
                        </div>
                      </div>
                    </div>
                  )}

                  {/* Warning Flags */}
                  <div style={{ marginTop: "0.9rem" }}>
                    <div style={{ fontSize: "0.76rem", fontWeight: 700, color: "var(--text-secondary)", marginBottom: "0.45rem" }}>
                      SECURITY &amp; ARTIFACT FLAGS
                    </div>
                    {result.warning_flags?.length > 0 ? (
                      <div style={{ display: "flex", flexWrap: "wrap", gap: "0.45rem" }}>
                        {result.warning_flags.map((w, idx) => (
                          <span key={idx} className="badge badge-amber">
                            <AlertTriangle size={12} /> {w}
                          </span>
                        ))}
                      </div>
                    ) : (
                      <span className="badge badge-emerald">
                        <CheckCircle2 size={12} /> No evasion or placeholder anomalies flagged
                      </span>
                    )}
                  </div>
                </div>

                {/* Metadata + Top Contributing Terms */}
                <div className="glass-panel" style={{ padding: "1.2rem" }}>
                  <div style={{ fontSize: "0.78rem", fontWeight: 700, color: "var(--text-secondary)", marginBottom: "0.65rem" }}>
                    EXTRACTED RAW METADATA (PRE-CLEANING)
                  </div>
                  <div style={{ display: "grid", gridTemplateColumns: "repeat(6, 1fr)", gap: "0.45rem", marginBottom: "1.1rem" }}>
                    {[
                      ["URLs", result.metadata?.url_count],
                      ["Emails", result.metadata?.email_count],
                      ["Digits", result.metadata?.digit_count],
                      ["!", result.metadata?.exclamation_count],
                      ["$", result.metadata?.dollar_count],
                      ["#", result.metadata?.hash_count],
                    ].map(([k, v]) => (
                      <div
                        key={k}
                        style={{
                          textAlign: "center",
                          padding: "0.45rem 0.25rem",
                          borderRadius: 9,
                          background: "rgba(15, 23, 42, 0.72)",
                          border: "1px solid var(--border-subtle)",
                        }}
                      >
                        <div style={{ fontSize: "0.68rem", color: "var(--text-muted)" }}>{k}</div>
                        <div className="mono" style={{ fontSize: "0.95rem", fontWeight: 700, color: v > 0 ? "#67e8f9" : "var(--text-secondary)" }}>
                          {v ?? 0}
                        </div>
                      </div>
                    ))}
                  </div>

                  <div style={{ fontSize: "0.78rem", fontWeight: 700, color: "var(--text-secondary)", marginBottom: "0.65rem" }}>
                    TOP LOCAL FEATURE ATTRIBUTIONS
                  </div>
                  {result.top_terms?.length > 0 ? (
                    <div style={{ display: "flex", flexDirection: "column", gap: "0.48rem" }}>
                      {result.top_terms.map((t, i) => {
                        const pct = Math.max(8, (Math.abs(t.contribution) / maxContrib) * 100);
                        const barColor =
                          t.direction === "spam_indicator"
                            ? "#f43f5e"
                            : t.direction === "ham_indicator"
                            ? "#10b981"
                            : "#22d3ee";
                        return (
                          <div key={i} style={{ display: "grid", gridTemplateColumns: "120px 1fr 78px", gap: "0.6rem", alignItems: "center" }}>
                            <span className="mono" style={{ fontSize: "0.76rem", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                              {t.feature}
                            </span>
                            <div style={{ height: 8, borderRadius: 99, background: "rgba(148,163,184,0.12)", overflow: "hidden" }}>
                              <motion.div
                                initial={{ width: 0 }}
                                animate={{ width: `${pct}%` }}
                                transition={{ duration: 0.45, delay: i * 0.04 }}
                                style={{ height: "100%", borderRadius: 99, background: barColor }}
                              />
                            </div>
                            <span className="mono" style={{ fontSize: "0.72rem", color: "var(--text-secondary)", textAlign: "right" }}>
                              {t.contribution}
                            </span>
                          </div>
                        );
                      })}
                    </div>
                  ) : (
                    <div style={{ fontSize: "0.82rem", color: "var(--text-muted)" }}>
                      No active vocabulary weights matched for this short input.
                    </div>
                  )}

                  {/* Collapsible Sanitizer Output */}
                  <button
                    onClick={() => setShowTokens((s) => !s)}
                    style={{
                      marginTop: "0.95rem",
                      background: "transparent",
                      border: "none",
                      color: "#67e8f9",
                      cursor: "pointer",
                      fontSize: "0.78rem",
                      fontWeight: 600,
                      display: "inline-flex",
                      alignItems: "center",
                      gap: 5,
                      padding: 0,
                    }}
                  >
                    {showTokens ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
                    {showTokens ? "Hide Normalized Token Stream" : "Inspect Sanitized Text & Stemmed Tokens"}
                  </button>

                  {showTokens && (
                    <div
                      style={{
                        marginTop: "0.65rem",
                        padding: "0.75rem",
                        borderRadius: 10,
                        background: "rgba(5, 8, 17, 0.85)",
                        border: "1px solid var(--border-subtle)",
                        fontSize: "0.74rem",
                      }}
                    >
                      <div style={{ color: "#94a3b8", marginBottom: 4 }}>Visible Text After HTML Strip:</div>
                      <div className="mono" style={{ color: "#e2e8f0", marginBottom: "0.6rem", wordBreak: "break-word" }}>
                        {result.sanitized_visible_text || "(empty)"}
                      </div>
                      <div style={{ color: "#94a3b8", marginBottom: 4 }}>Stemmed Pipeline Tokens:</div>
                      <div className="mono" style={{ color: "#67e8f9", wordBreak: "break-word" }}>
                        {result.clean_text || "(empty)"}
                      </div>
                    </div>
                  )}
                </div>

                {/* Misclassification Feedback Card */}
                <div
                  className="glass-panel"
                  style={{
                    padding: "1rem 1.2rem",
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    gap: "0.85rem",
                    flexWrap: "wrap",
                  }}
                >
                  <div style={{ maxWidth: "44ch" }}>
                    <div style={{ fontSize: "0.84rem", fontWeight: 700, display: "flex", alignItems: "center", gap: 6 }}>
                      <Lock size={14} color="#f59e0b" /> Report Misclassification
                    </div>
                    <div style={{ fontSize: "0.74rem", color: "var(--text-secondary)" }}>
                      Logs only SHA-256 hash, sanitized tokens &amp; corrected label in SQLite for gated retraining.
                    </div>
                  </div>
                  {feedbackState ? (
                    <span className="badge badge-emerald">
                      <CheckCircle2 size={14} /> Logged Feedback #{feedbackState.feedback_id}
                    </span>
                  ) : (
                    <button
                      className="btn-ghost"
                      onClick={submitFeedback}
                      style={{ borderColor: "rgba(245, 158, 11, 0.45)", color: "#fcd34d", fontSize: "0.82rem" }}
                    >
                      This was wrong &mdash; mark as {result.label === "SPAM" ? "HAM" : "SPAM"}
                    </button>
                  )}
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </div>
      </div>
    </div>
  );
}
