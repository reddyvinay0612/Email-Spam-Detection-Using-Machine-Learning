import React, { useRef, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Cpu,
  FileUp,
  GitCompare,
  Lock,
  Send,
  Shield,
  ShieldAlert,
  ShieldCheck,
} from "lucide-react";
import { EMAIL_PRESETS } from "../data/presets";

function ThreatGauge({ probability, label, scoreType, rawScore }) {
  const isSpam = label === "SPAM";
  const pct = Math.max(0, Math.min(100, Math.round((probability ?? 0) * 1000) / 10));
  const radius = 78;
  const circumference = Math.PI * radius;
  const strokeDashoffset = circumference * (1 - pct / 100);
  const strokeColor = isSpam ? "#ef4444" : "#10b981";

  return (
    <div style={{ display: "flex", flexDirection: "column", alignItems: "center", padding: "0.4rem 0" }}>
      <svg viewBox="0 0 200 116" style={{ width: 220, height: 128, overflow: "visible" }}>
        <path
          d="M 22 102 A 78 78 0 0 1 178 102"
          fill="none"
          stroke="rgba(148, 163, 184, 0.16)"
          strokeWidth="14"
          strokeLinecap="round"
        />
        <path
          d="M 22 102 A 78 78 0 0 1 178 102"
          fill="none"
          stroke={strokeColor}
          strokeWidth="14"
          strokeLinecap="round"
          strokeDasharray={circumference}
          strokeDashoffset={strokeDashoffset}
          style={{ transition: "stroke-dashoffset 0.45s ease" }}
        />
        <text
          x="100"
          y="78"
          textAnchor="middle"
          fill={strokeColor}
          fontSize="24"
          fontWeight="700"
          fontFamily="IBM Plex Mono, monospace"
        >
          {pct.toFixed(1)}%
        </text>
        <text
          x="100"
          y="98"
          textAnchor="middle"
          fill="#94a3b8"
          fontSize="10"
          fontFamily="IBM Plex Sans, sans-serif"
        >
          SPAM SCORE ({scoreType === "decision_margin" ? `margin ${rawScore}` : `p=${probability}`})
        </text>
      </svg>

      <div
        className={`tag ${isSpam ? "tag-crimson" : "tag-emerald"}`}
        style={{ fontSize: "0.88rem", padding: "0.35rem 0.95rem", marginTop: -2 }}
      >
        {isSpam ? <ShieldAlert size={15} /> : <ShieldCheck size={15} />}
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
      setError("Paste email text / HTML or upload a .eml file first.");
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
      setResult(await res.json());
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
      setError(e.message || "Comparison failed.");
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
      setError(e.message || "Could not parse .eml file.");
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
      <div style={{ marginBottom: "1.25rem" }}>
        <span className="tag tag-sky" style={{ marginBottom: "0.4rem" }}>Live Inference &amp; Explainability</span>
        <h1 style={{ fontSize: "1.7rem", marginBottom: "0.3rem" }}>Email Scanner &amp; Sanitization Inspector</h1>
        <p style={{ color: "var(--text-secondary)", margin: 0, maxWidth: "68ch", fontSize: "0.9rem" }}>
          Inspect raw email text, HTML bodies, or <code>.eml</code> files across all trained cross-corpus models,
          review local feature attributions, and compare BeautifulSoup hidden-text stripping ON vs. OFF.
        </p>
      </div>

      {/* Presets Strip */}
      <div
        className="panel"
        style={{ padding: "0.8rem 1rem", marginBottom: "1.15rem", display: "flex", alignItems: "center", gap: "0.55rem", flexWrap: "wrap" }}
      >
        <span style={{ fontSize: "0.78rem", fontWeight: 700, color: "var(--text-secondary)" }}>
          Sample Payloads:
        </span>
        {EMAIL_PRESETS.map((p) => (
          <button
            key={p.id}
            onClick={() => {
              setEmailText(p.text);
              setError("");
            }}
            className="btn-secondary"
            style={{ padding: "0.34rem 0.68rem", fontSize: "0.77rem" }}
          >
            <span>{p.label}</span>
          </button>
        ))}
      </div>

      {/* Main Split Grid */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(360px, 1fr))",
          gap: "1.2rem",
          alignItems: "start",
        }}
      >
        {/* Left: Input & Controls */}
        <div className="panel" style={{ padding: "1.2rem" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.55rem" }}>
            <label htmlFor="email-body-input" style={{ fontSize: "0.85rem", fontWeight: 700 }}>
              Raw Email / HTML Body
            </label>
            <span className="mono" style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>
              {emailText.length} chars
            </span>
          </div>

          <textarea
            id="email-body-input"
            value={emailText}
            onChange={(e) => setEmailText(e.target.value)}
            rows={10}
            placeholder="Paste email subject, plain text, or raw HTML body..."
            style={{
              width: "100%",
              borderRadius: 8,
              border: "1px solid var(--border)",
              background: "var(--bg-base)",
              color: "var(--text-primary)",
              padding: "0.85rem",
              fontFamily: "var(--font-mono)",
              fontSize: "0.81rem",
              resize: "vertical",
              outline: "none",
              marginBottom: "0.85rem",
            }}
          />

          {/* .eml Dropzone */}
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
              border: `1.5px dashed ${dragOver ? "var(--sky)" : "var(--border-strong)"}`,
              background: dragOver ? "rgba(56, 189, 248, 0.08)" : "var(--bg-subtle)",
              borderRadius: 8,
              padding: "0.7rem 0.9rem",
              cursor: "pointer",
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: "0.75rem",
              marginBottom: "0.95rem",
            }}
          >
            <div style={{ display: "flex", alignItems: "center", gap: "0.6rem" }}>
              <FileUp size={17} color="#38bdf8" />
              <div>
                <div style={{ fontSize: "0.81rem", fontWeight: 600 }}>Upload or drop a .eml file</div>
                <div style={{ fontSize: "0.71rem", color: "var(--text-muted)" }}>
                  Parses RFC-5322 Subject and text/plain or text/html body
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
            <span className="tag tag-sky">Browse .eml</span>
          </div>

          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(210px, 1fr))", gap: "0.8rem", marginBottom: "1rem" }}>
            <div>
              <label htmlFor="model-select" style={{ display: "block", fontSize: "0.76rem", color: "var(--text-secondary)", marginBottom: 6 }}>
                <Cpu size={12} style={{ verticalAlign: "-2px" }} /> Classifier Model
              </label>
              <select
                id="model-select"
                value={selectedModel}
                onChange={(e) => setSelectedModel(e.target.value)}
                style={{
                  width: "100%",
                  padding: "0.58rem 0.72rem",
                  borderRadius: 8,
                  background: "var(--bg-base)",
                  border: "1px solid var(--border)",
                  color: "var(--text-primary)",
                  fontSize: "0.81rem",
                }}
              >
                {models.length > 0 ? (
                  models.map((m) => (
                    <option key={m.tag} value={m.tag}>
                      {m.model_name} ({m.feature_config}, Src {m.source_corpus}
                      {m.is_default ? ` | DEFAULT ${m.mean_cross_rrs_pct}% RRS` : ""})
                    </option>
                  ))
                ) : (
                  <option value="default_best_retention">XGBoost (Text, Source B | Default)</option>
                )}
              </select>
            </div>

            <div
              onClick={() => setDefenseOn((prev) => !prev)}
              role="switch"
              aria-checked={defenseOn}
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === " " || e.key === "Enter") setDefenseOn((prev) => !prev);
              }}
              style={{
                padding: "0.58rem 0.8rem",
                borderRadius: 8,
                border: `1px solid ${defenseOn ? "rgba(16, 185, 129, 0.4)" : "rgba(239, 68, 68, 0.35)"}`,
                background: defenseOn ? "rgba(16, 185, 129, 0.08)" : "rgba(239, 68, 68, 0.08)",
                cursor: "pointer",
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                gap: "0.6rem",
              }}
            >
              <div>
                <div style={{ fontSize: "0.78rem", fontWeight: 700, color: defenseOn ? "#6ee7b7" : "#fca5a5" }}>
                  HTML Defense: {defenseOn ? "ENABLED" : "OFF"}
                </div>
                <div style={{ fontSize: "0.7rem", color: "var(--text-secondary)" }}>
                  Strip hidden text &amp; leetspeak
                </div>
              </div>
              <div
                style={{
                  width: 38,
                  height: 20,
                  borderRadius: 99,
                  background: defenseOn ? "#10b981" : "#475569",
                  position: "relative",
                  flexShrink: 0,
                }}
              >
                <span
                  style={{
                    position: "absolute",
                    top: 2,
                    left: defenseOn ? 20 : 2,
                    width: 16,
                    height: 16,
                    borderRadius: "50%",
                    background: "#fff",
                    transition: "left 0.15s ease",
                  }}
                />
              </div>
            </div>
          </div>

          {error && (
            <div className="tag tag-crimson" style={{ width: "100%", padding: "0.55rem 0.8rem", marginBottom: "0.85rem" }}>
              <AlertTriangle size={14} /> {error}
            </div>
          )}

          <div style={{ display: "flex", gap: "0.7rem", flexWrap: "wrap" }}>
            <button className="btn-primary" disabled={loading} onClick={() => runScan()} style={{ flex: 1 }}>
              <Send size={15} />
              {loading ? "Evaluating..." : "Run Classification"}
            </button>
            <button className="btn-secondary" disabled={loading} onClick={runAbDefenseCompare}>
              <GitCompare size={15} />
              Compare Defense ON vs OFF
            </button>
          </div>
        </div>

        {/* Right: Results */}
        <div style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
          {!result ? (
            <div className="panel" style={{ padding: "2.2rem 1.4rem", textAlign: "center" }}>
              <Shield size={36} color="#38bdf8" style={{ marginBottom: "0.65rem" }} />
              <h3 style={{ fontSize: "1.08rem", marginBottom: "0.35rem" }}>No Classification Executed Yet</h3>
              <p style={{ color: "var(--text-secondary)", fontSize: "0.86rem", margin: 0 }}>
                Run classification or compare HTML defense ON vs. OFF to inspect probabilities, security flags, raw
                metadata counts, and top local attributions.
              </p>
            </div>
          ) : (
            <>
              <div className="panel-elevated" style={{ padding: "1.2rem" }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.5rem" }}>
                  <span className="mono" style={{ fontSize: "0.72rem", color: "var(--text-secondary)" }}>
                    SHA-256: {result.email_hash.slice(0, 16)}...
                  </span>
                  <span className="tag tag-sky mono">
                    {result.model_meta?.model_name || result.model_tag} | {result.inference_ms ?? 0} ms
                  </span>
                </div>

                <ThreatGauge
                  probability={result.spam_probability}
                  label={result.label}
                  scoreType={result.score_type}
                  rawScore={result.raw_score}
                />

                {abCompare && (
                  <div
                    style={{
                      marginTop: "0.85rem",
                      padding: "0.75rem",
                      borderRadius: 8,
                      background: "var(--bg-subtle)",
                      border: "1px solid var(--border-strong)",
                      display: "grid",
                      gridTemplateColumns: "1fr 1fr",
                      gap: "0.75rem",
                    }}
                  >
                    <div>
                      <div style={{ fontSize: "0.72rem", color: "#6ee7b7", fontWeight: 700 }}>Defense ENABLED</div>
                      <div className="mono" style={{ fontSize: "0.94rem", fontWeight: 700 }}>
                        {abCompare.on.label} ({(abCompare.on.spam_probability * 100).toFixed(1)}%)
                      </div>
                      <div style={{ fontSize: "0.71rem", color: "var(--text-muted)" }}>
                        {abCompare.on.hidden_chars_removed || 0} hidden chars stripped
                      </div>
                    </div>
                    <div>
                      <div style={{ fontSize: "0.72rem", color: "#fca5a5", fontWeight: 700 }}>Defense OFF</div>
                      <div className="mono" style={{ fontSize: "0.94rem", fontWeight: 700 }}>
                        {abCompare.off.label} ({(abCompare.off.spam_probability * 100).toFixed(1)}%)
                      </div>
                      <div style={{ fontSize: "0.71rem", color: "var(--text-muted)" }}>Unstripped HTML payload</div>
                    </div>
                  </div>
                )}

                <div style={{ marginTop: "0.9rem" }}>
                  <div style={{ fontSize: "0.74rem", fontWeight: 700, color: "var(--text-secondary)", marginBottom: "0.4rem" }}>
                    WARNING FLAGS
                  </div>
                  {result.warning_flags?.length > 0 ? (
                    <div style={{ display: "flex", flexWrap: "wrap", gap: "0.4rem" }}>
                      {result.warning_flags.map((w, idx) => (
                        <span key={idx} className="tag tag-amber">
                          <AlertTriangle size={12} /> {w}
                        </span>
                      ))}
                    </div>
                  ) : (
                    <span className="tag tag-emerald">
                      <CheckCircle2 size={12} /> No evasion or placeholder anomalies detected
                    </span>
                  )}
                </div>
              </div>

              <div className="panel" style={{ padding: "1.15rem" }}>
                <div style={{ fontSize: "0.75rem", fontWeight: 700, color: "var(--text-secondary)", marginBottom: "0.55rem" }}>
                  EXTRACTED RAW METADATA
                </div>
                <div style={{ display: "grid", gridTemplateColumns: "repeat(6, 1fr)", gap: "0.4rem", marginBottom: "1rem" }}>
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
                        padding: "0.42rem 0.25rem",
                        borderRadius: 6,
                        background: "var(--bg-subtle)",
                        border: "1px solid var(--border)",
                      }}
                    >
                      <div style={{ fontSize: "0.68rem", color: "var(--text-muted)" }}>{k}</div>
                      <div className="mono" style={{ fontSize: "0.92rem", fontWeight: 700, color: v > 0 ? "var(--sky)" : "var(--text-secondary)" }}>
                        {v ?? 0}
                      </div>
                    </div>
                  ))}
                </div>

                <div style={{ fontSize: "0.75rem", fontWeight: 700, color: "var(--text-secondary)", marginBottom: "0.55rem" }}>
                  TOP CONTRIBUTING FEATURES
                </div>
                {result.top_terms?.length > 0 ? (
                  <div style={{ display: "flex", flexDirection: "column", gap: "0.42rem" }}>
                    {result.top_terms.map((t, i) => {
                      const pct = Math.max(6, (Math.abs(t.contribution) / maxContrib) * 100);
                      const barColor =
                        t.direction === "spam_indicator"
                          ? "#ef4444"
                          : t.direction === "ham_indicator"
                          ? "#10b981"
                          : "#38bdf8";
                      return (
                        <div key={i} style={{ display: "grid", gridTemplateColumns: "120px 1fr 78px", gap: "0.55rem", alignItems: "center" }}>
                          <span className="mono" style={{ fontSize: "0.76rem", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                            {t.feature}
                          </span>
                          <div style={{ height: 7, borderRadius: 4, background: "rgba(148,163,184,0.14)", overflow: "hidden" }}>
                            <div style={{ width: `${pct}%`, height: "100%", background: barColor, transition: "width 0.3s ease" }} />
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
                    No active vocabulary features matched.
                  </div>
                )}

                <button
                  onClick={() => setShowTokens((s) => !s)}
                  style={{
                    marginTop: "0.85rem",
                    background: "transparent",
                    border: "none",
                    color: "var(--sky)",
                    cursor: "pointer",
                    fontSize: "0.78rem",
                    fontWeight: 600,
                    display: "inline-flex",
                    alignItems: "center",
                    gap: 4,
                    padding: 0,
                  }}
                >
                  {showTokens ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
                  {showTokens ? "Hide Sanitized Token Output" : "Inspect Sanitized Text & Stemmed Tokens"}
                </button>

                {showTokens && (
                  <div
                    style={{
                      marginTop: "0.55rem",
                      padding: "0.7rem",
                      borderRadius: 8,
                      background: "var(--bg-base)",
                      border: "1px solid var(--border)",
                      fontSize: "0.74rem",
                    }}
                  >
                    <div style={{ color: "var(--text-muted)", marginBottom: 4 }}>Visible Text After HTML Strip:</div>
                    <div className="mono" style={{ color: "var(--text-primary)", marginBottom: "0.55rem", wordBreak: "break-word" }}>
                      {result.sanitized_visible_text || "(empty)"}
                    </div>
                    <div style={{ color: "var(--text-muted)", marginBottom: 4 }}>Stemmed Tokens Sent to Model:</div>
                    <div className="mono" style={{ color: "var(--sky)", wordBreak: "break-word" }}>
                      {result.clean_text || "(empty)"}
                    </div>
                  </div>
                )}
              </div>

              <div
                className="panel"
                style={{
                  padding: "0.95rem 1.15rem",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: "0.85rem",
                  flexWrap: "wrap",
                }}
              >
                <div style={{ maxWidth: "46ch" }}>
                  <div style={{ fontSize: "0.83rem", fontWeight: 700, display: "flex", alignItems: "center", gap: 6 }}>
                    <Lock size={14} color="#f59e0b" /> Report Misclassification
                  </div>
                  <div style={{ fontSize: "0.74rem", color: "var(--text-secondary)" }}>
                    Logs SHA-256 hash, sanitized tokens, metadata counts, and corrected label in SQLite only.
                  </div>
                </div>
                {feedbackState ? (
                  <span className="tag tag-emerald">
                    <CheckCircle2 size={13} /> Recorded #{feedbackState.feedback_id}
                  </span>
                ) : (
                  <button
                    className="btn-secondary"
                    onClick={submitFeedback}
                    style={{ borderColor: "rgba(245, 158, 11, 0.45)", color: "#fcd34d", fontSize: "0.8rem" }}
                  >
                    Report Wrong Prediction (Mark {result.label === "SPAM" ? "HAM" : "SPAM"})
                  </button>
                )}
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
