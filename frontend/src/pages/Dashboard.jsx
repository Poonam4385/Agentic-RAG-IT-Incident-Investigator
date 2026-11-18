import { Activity, Clock3, FileSearch, RefreshCw, Server } from "lucide-react";
import { Link, useOutletContext } from "react-router-dom";
import StatusBadge from "../components/common/StatusBadge.jsx";
import StatCard from "../components/dashboard/StatCard.jsx";
import { useInvestigationSession } from "../context/InvestigationContext.jsx";
import { formatDate } from "../utils/formatters.js";

function formatStatus(status) {
  return status
    ? status.replaceAll("_", " ").replace(/\b\w/g, (letter) => letter.toUpperCase())
    : "Unavailable";
}

export default function Dashboard() {
  const { health } = useOutletContext();
  const { latest } = useInvestigationSession();
  const latestResponse = latest?.response;
  const latestReport = latestResponse?.report;
  const evidenceCount = latestReport?.evidence_references?.length;
  const metrics = [
    {
      label: "Backend API",
      value: formatStatus(health?.status),
      detail: health?.lastChecked
        ? `Checked ${formatDate(health.lastChecked)}`
        : "Health check pending",
      icon: Server,
      tone: "teal",
    },
    {
      label: "Session result",
      value: latestResponse ? "Available" : "None",
      detail: "Latest report only; not persistent",
      icon: Activity,
      tone: "blue",
    },
    {
      label: "Latest result",
      value: latestResponse ? formatStatus(latestResponse.status) : "None",
      detail: latestResponse ? "Current browser session" : "No report submitted yet",
      icon: Clock3,
      tone: "purple",
    },
    {
      label: "Evidence references",
      value: Number.isInteger(evidenceCount) ? String(evidenceCount) : "—",
      detail: latestReport ? "In the latest report" : "No report available",
      icon: FileSearch,
      tone: "orange",
    },
  ];

  return (
    <main className="page-content dashboard-page">
      <div className="page-heading dashboard-heading">
        <div>
          <div className="eyebrow"><span className="eyebrow-dot" /> INVESTIGATION OVERVIEW</div>
          <h1>Welcome back, operator <span className="wave">✦</span></h1>
          <p>Backend status and the latest investigation in this browser session.</p>
        </div>
        <div className="heading-actions">
          <StatusBadge status={health?.status || "unavailable"} label={`API ${formatStatus(health?.status)}`} />
          <button
            className="button button-secondary"
            onClick={health?.refresh}
            disabled={!health?.refresh || health.status === "checking"}
            aria-label="Refresh API status"
          >
            <RefreshCw size={15} className={health?.status === "checking" ? "spin" : ""} />
            Refresh status
          </button>
          <Link className="button button-primary" to="/investigations/new">
            <Activity size={15} /> New investigation
          </Link>
        </div>
      </div>

      <section className="kpi-grid dashboard-kpi-grid" aria-label="Current session summary">
        {metrics.map((metric) => (
          <StatCard key={metric.label} {...metric} />
        ))}
      </section>

      <section className="panel latest-session-panel">
        <div className="panel-heading">
          <div>
            <h2>Latest investigation</h2>
            <p>Held in browser memory for this session only.</p>
          </div>
          {latestResponse && <StatusBadge status={latestResponse.status} />}
        </div>
        {latestResponse && latestReport ? (
          <div className="latest-session-content">
            <div>
              <strong>{latestReport.incident_overview?.title || latestReport.title}</strong>
              <p>{latestReport.executive_summary?.description || latestReport.incident_summary}</p>
              <small>
                {latestReport.incident_id || "Incident ID not provided"} · Generated{" "}
                {formatDate(latestReport.generated_at)}
              </small>
            </div>
            <Link
              className="button button-secondary"
              to={`/investigations/${encodeURIComponent(latestResponse.investigation_id)}`}
            >
              View result
            </Link>
          </div>
        ) : (
          <div className="empty-table">No investigation has been submitted in this session yet.</div>
        )}
      </section>

      <section className="panel dashboard-data-scope">
        <div className="panel-heading">
          <div>
            <h2>Historical analytics</h2>
            <p>Not available from the current backend API.</p>
          </div>
          <StatusBadge status="pending" label="Not configured" />
        </div>
        <p>
          Incident totals, trends, service health charts, and recent incident lists require
          persistent history and a dashboard endpoint. This page does not substitute sample
          values for missing backend data.
        </p>
      </section>
    </main>
  );
}
