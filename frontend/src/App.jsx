import React, { useCallback, useEffect, useState } from "react";
import Navbar from "./components/Navbar";
import HeroOverviewPage from "./components/HeroOverviewPage";
import ScannerPage from "./components/ScannerPage";
import ShiftObservatoryPage from "./components/ShiftObservatoryPage";
import SecurityDriftPage from "./components/SecurityDriftPage";
import ResearchGalleryPage from "./components/ResearchGalleryPage";
import { PrivacyPolicyPage, TermsPage } from "./components/LegalPages";

function routeFromPathname(pathname) {
  if (pathname.startsWith("/check")) return "check";
  if (pathname.startsWith("/shift")) return "shift";
  if (pathname.startsWith("/security")) return "security";
  if (pathname.startsWith("/research") || pathname.startsWith("/about")) return "research";
  if (pathname.startsWith("/privacy")) return "privacy";
  if (pathname.startsWith("/terms")) return "terms";
  return "overview";
}

export default function App() {
  const [activeTab, setActiveTab] = useState(() => routeFromPathname(window.location.pathname));
  const [overview, setOverview] = useState(null);
  const [healthOk, setHealthOk] = useState(true);

  const fetchOverview = useCallback(async () => {
    try {
      const [ovRes, hRes] = await Promise.all([fetch("/api/overview"), fetch("/health")]);
      if (ovRes.ok) {
        setOverview(await ovRes.json());
      }
      if (hRes.ok) {
        const h = await hRes.json();
        setHealthOk(h.status === "ok");
      }
    } catch {
      setHealthOk(false);
    }
  }, []);

  useEffect(() => {
    fetchOverview();
    const onPop = () => setActiveTab(routeFromPathname(window.location.pathname));
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, [fetchOverview]);

  const handleNavigate = (tabId, path) => {
    setActiveTab(tabId);
    if (path && window.location.pathname !== path) {
      window.history.pushState({}, "", path);
    }
    window.scrollTo({ top: 0, behavior: "auto" });
  };

  return (
    <div className="app-shell">
      <Navbar
        activeTab={activeTab}
        onNavigate={handleNavigate}
        modelCount={overview?.models?.length}
        feedbackCount={overview?.feedback?.total_feedback}
        healthOk={healthOk}
        customDomain={overview?.custom_domain}
      />

      <main style={{ flex: 1 }}>
        {activeTab === "overview" && (
          <HeroOverviewPage overview={overview} onNavigate={handleNavigate} />
        )}
        {activeTab === "check" && (
          <ScannerPage overview={overview} onFeedbackRecorded={fetchOverview} />
        )}
        {activeTab === "shift" && <ShiftObservatoryPage overview={overview} />}
        {activeTab === "security" && <SecurityDriftPage overview={overview} />}
        {activeTab === "research" && <ResearchGalleryPage overview={overview} />}
        {activeTab === "privacy" && <PrivacyPolicyPage />}
        {activeTab === "terms" && <TermsPage customDomain={overview?.custom_domain} />}
      </main>

      <footer
        style={{
          borderTop: "1px solid var(--border)",
          padding: "1.1rem 1.5rem",
          background: "var(--bg-surface)",
          color: "var(--text-secondary)",
          fontSize: "0.8rem",
        }}
      >
        <div
          className="container-xl"
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            gap: "1rem",
            flexWrap: "wrap",
          }}
        >
          <div>
            Robust Spam Email Detection | Reproducible Cross-Corpus Evaluation (Seed 42) |{" "}
            <span className="mono">
              Domain: {overview?.custom_domain ? overview.custom_domain : "Local Staging (Pre-Launch)"}
            </span>
          </div>
          <div style={{ display: "flex", gap: "1.1rem", alignItems: "center" }}>
            <button className="footer-link" onClick={() => handleNavigate("privacy", "/privacy")}>
              Privacy Policy
            </button>
            <button className="footer-link" onClick={() => handleNavigate("terms", "/terms")}>
              Terms and Conditions
            </button>
            <a className="footer-link" href="/docs" target="_blank" rel="noreferrer">
              API Docs
            </a>
          </div>
        </div>
      </footer>
    </div>
  );
}
