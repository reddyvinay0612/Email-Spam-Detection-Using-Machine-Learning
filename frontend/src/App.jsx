import React, { useCallback, useEffect, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import Navbar from "./components/Navbar";
import HeroOverviewPage from "./components/HeroOverviewPage";
import ScannerPage from "./components/ScannerPage";
import ShiftObservatoryPage from "./components/ShiftObservatoryPage";
import SecurityDriftPage from "./components/SecurityDriftPage";
import ResearchGalleryPage from "./components/ResearchGalleryPage";

function routeFromPathname(pathname) {
  if (pathname.startsWith("/check")) return "check";
  if (pathname.startsWith("/shift")) return "shift";
  if (pathname.startsWith("/security")) return "security";
  if (pathname.startsWith("/research") || pathname.startsWith("/about")) return "research";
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
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  return (
    <>
      <div className="app-backdrop" />
      <div className="app-grid-overlay" />
      <div className="app-shell">
        <Navbar
          activeTab={activeTab}
          onNavigate={handleNavigate}
          modelCount={overview?.models?.length}
          feedbackCount={overview?.feedback?.total_feedback}
          healthOk={healthOk}
        />

        <main style={{ flex: 1 }}>
          <AnimatePresence mode="wait">
            <motion.div
              key={activeTab}
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -8 }}
              transition={{ duration: 0.22 }}
            >
              {activeTab === "overview" && (
                <HeroOverviewPage overview={overview} onNavigate={handleNavigate} />
              )}
              {activeTab === "check" && (
                <ScannerPage overview={overview} onFeedbackRecorded={fetchOverview} />
              )}
              {activeTab === "shift" && <ShiftObservatoryPage overview={overview} />}
              {activeTab === "security" && <SecurityDriftPage overview={overview} />}
              {activeTab === "research" && <ResearchGalleryPage overview={overview} />}
            </motion.div>
          </AnimatePresence>
        </main>

        <footer
          style={{
            borderTop: "1px solid rgba(148, 163, 184, 0.1)",
            padding: "1.1rem 1.5rem",
            color: "var(--text-muted)",
            fontSize: "0.78rem",
            textAlign: "center",
          }}
        >
          Robust Spam Shift Observatory &middot; Classical ML + Dense Embeddings + Defensive HTML Stripper &middot; Seed 42
        </footer>
      </div>
    </>
  );
}
