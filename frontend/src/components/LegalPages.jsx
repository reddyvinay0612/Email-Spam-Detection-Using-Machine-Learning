import React from "react";
import { FileText, Lock, ShieldCheck } from "lucide-react";

export function PrivacyPolicyPage() {
  return (
    <div className="container-xl" style={{ paddingTop: "2rem", paddingBottom: "4rem", maxWidth: 880 }}>
      <div className="panel" style={{ padding: "1.75rem" }}>
        <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", marginBottom: "0.6rem" }}>
          <Lock size={17} color="#38bdf8" />
          <span className="tag tag-sky">Privacy Policy</span>
        </div>
        <h1 style={{ fontSize: "1.65rem", marginBottom: "0.5rem" }}>Privacy Policy</h1>
        <div className="mono" style={{ fontSize: "0.76rem", color: "var(--text-muted)", marginBottom: "1.4rem" }}>
          Effective Date: December 3, 2026 | Application: Robust Spam Email Detection
        </div>

        <div style={{ display: "grid", gap: "1.15rem", fontSize: "0.9rem", color: "var(--text-secondary)" }}>
          <section>
            <h2 style={{ fontSize: "1.05rem", marginBottom: "0.35rem" }}>1. Email Scanning &amp; In-Memory Processing</h2>
            <p style={{ margin: 0 }}>
              Email text, HTML payloads, and uploaded <code>.eml</code> files submitted via the Scanner UI or{" "}
              <code>POST /predict</code> and <code>POST /api/predict-eml</code> endpoints are processed strictly in
              memory to extract numeric metadata counts, sanitize HTML tags, and return classification scores. Raw email
              headers, sender addresses, attachments, and raw email bodies are not stored on disk after the HTTP
              response completes.
            </p>
          </section>

          <section>
            <h2 style={{ fontSize: "1.05rem", marginBottom: "0.35rem" }}>2. Misclassification Feedback Storage</h2>
            <p style={{ margin: 0 }}>
              If you explicitly click &ldquo;Report Wrong Prediction&rdquo; (or call <code>POST /feedback</code>), the
              backend writes only minimal data to the local SQLite database (<code>app/feedback.db</code>): (a) an
              irreversible SHA-256 hash of the submitted message, (b) sanitized Porter-stemmed token text, (c) six
              non-identifying numeric counts (<code>url_count</code>, <code>email_count</code>, <code>digit_count</code>,{" "}
              <code>exclamation_count</code>, <code>dollar_count</code>, <code>hash_count</code>), (d) the model tag
              plus predicted and corrected integer labels (0 or 1), and (e) the UTC timestamp.
            </p>
          </section>

          <section>
            <h2 style={{ fontSize: "1.05rem", marginBottom: "0.35rem" }}>3. No Third-Party Data Sharing or Tracking</h2>
            <p style={{ margin: 0 }}>
              This service does not set advertising cookies, run third-party behavioral analytics, or transmit scanned
              email payloads to external APIs. When deployed behind a user-configured custom domain and reverse proxy
              (such as Caddy or Nginx), standard HTTP access logs remain under the host operator&apos;s control.
            </p>
          </section>

          <section>
            <h2 style={{ fontSize: "1.05rem", marginBottom: "0.35rem" }}>4. Data Deletion</h2>
            <p style={{ margin: 0 }}>
              Operators running this repository locally or in Docker can remove all recorded feedback entries at any
              time by deleting <code>app/feedback.db</code>.
            </p>
          </section>
        </div>
      </div>
    </div>
  );
}

export function TermsPage({ customDomain }) {
  return (
    <div className="container-xl" style={{ paddingTop: "2rem", paddingBottom: "4rem", maxWidth: 880 }}>
      <div className="panel" style={{ padding: "1.75rem" }}>
        <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", marginBottom: "0.6rem" }}>
          <FileText size={17} color="#38bdf8" />
          <span className="tag tag-sky">Terms and Conditions</span>
        </div>
        <h1 style={{ fontSize: "1.65rem", marginBottom: "0.5rem" }}>Terms and Conditions</h1>
        <div className="mono" style={{ fontSize: "0.76rem", color: "var(--text-muted)", marginBottom: "1.4rem" }}>
          Effective Date: December 3, 2026 | Domain State:{" "}
          {customDomain ? customDomain : "Local Staging (Custom Domain Not Connected)"}
        </div>

        <div style={{ display: "grid", gap: "1.15rem", fontSize: "0.9rem", color: "var(--text-secondary)" }}>
          <section>
            <h2 style={{ fontSize: "1.05rem", marginBottom: "0.35rem" }}>1. Research &amp; Defensive Scope</h2>
            <p style={{ margin: 0 }}>
              This software is provided as an educational and research evaluation workbench for cross-corpus spam
              detection, covariate-shift measurement, and defensive HTML sanitization. It is strictly defensive and
              contains no tooling for sending, distributing, or optimizing unsolicited email campaigns.
            </p>
          </section>

          <section>
            <h2 style={{ fontSize: "1.05rem", marginBottom: "0.35rem" }}>2. No Warranty or Production Guarantee</h2>
            <p style={{ margin: 0 }}>
              Predictions, confidence probabilities, and drift alerts are advisory only and depend on the corpora used
              during training (Datasets A, B, and sub-corpora). As demonstrated in the benchmark tables, classifier
              performance can degrade under domain or temporal shift. The software is provided &ldquo;as is&rdquo;
              without warranty of uninterrupted security or zero false positives/negatives.
            </p>
          </section>

          <section>
            <h2 style={{ fontSize: "1.05rem", marginBottom: "0.35rem" }}>3. Dataset Provenance &amp; Licensing</h2>
            <p style={{ margin: 0 }}>
              Raw training corpora are acquired locally by the user via Kaggle (Dataset A under MIT license; Datasets B
              and C under CC BY-SA 4.0) and are not redistributed inside this repository or container image. Users are
              responsible for complying with upstream dataset licenses.
            </p>
          </section>

          <section>
            <h2 style={{ fontSize: "1.05rem", marginBottom: "0.35rem" }}>4. Custom Domain &amp; Deployment Gate</h2>
            <p style={{ margin: 0, display: "flex", alignItems: "flex-start", gap: 6 }}>
              <ShieldCheck size={16} color="#10b981" style={{ flexShrink: 0, marginTop: 3 }} />
              <span>
                Public production launch requires connecting an operator-owned custom domain with HTTPS/TLS termination
                (configured via <code>CUSTOM_DOMAIN</code>, <code>ALLOWED_HOSTS</code>, and the included{" "}
                <code>Caddyfile</code>).
              </span>
            </p>
          </section>
        </div>
      </div>
    </div>
  );
}
