import { useMemo, useState } from "react";
import { Search } from "lucide-react";
import { Link } from "react-router-dom";
import PageHeader from "../components/common/PageHeader.jsx";
import EmptyState from "../components/common/EmptyState.jsx";
import StatusBadge from "../components/common/StatusBadge.jsx";
import { useInvestigationSession } from "../context/InvestigationContext.jsx";
import { formatDate } from "../utils/formatters.js";

export default function Incidents() {
  const { latest } = useInvestigationSession();
  const [query, setQuery] = useState("");
  const response = latest?.response;
  const incident = response?.incident_metadata;
  const report = response?.report;
  const visible = useMemo(() => {
    if (!response) return false;
    const searchable = [
      incident?.incident_id,
      incident?.description,
      incident?.affected_service,
      report?.title,
    ].filter(Boolean).join(" ").toLowerCase();
    return searchable.includes(query.trim().toLowerCase());
  }, [response, incident, report, query]);

  return (
    <main className="page-content">
      <PageHeader
        eyebrow="CURRENT SESSION"
        title="Incidents"
        description="Only the latest investigation in this browser session is available. The backend has no history endpoint or persistence."
        actions={<Link className="button button-primary" to="/investigations/new">New investigation</Link>}
      />
      <section className="panel list-panel">
        <div className="list-toolbar">
          <label className="search-field">
            <Search size={16} />
            <input
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder="Search the current result"
              aria-label="Search current investigation"
            />
          </label>
        </div>
        {visible ? (
          <div className="table-scroll">
            <table className="data-table">
              <thead><tr><th>Incident</th><th>Service</th><th>Severity</th><th>Status</th><th>Report generated</th><th /></tr></thead>
              <tbody>
                <tr>
                  <td>
                    <strong>{report.incident_overview?.title || report.title}</strong>
                    <span className="muted-cell">{incident.incident_id || response.investigation_id}</span>
                  </td>
                  <td>{incident.affected_service || "Not provided"}</td>
                  <td>{incident.severity || "Not provided"}</td>
                  <td><StatusBadge status={response.status} /></td>
                  <td>{formatDate(report.generated_at)}</td>
                  <td><Link className="text-link" to={`/investigations/${encodeURIComponent(response.investigation_id)}`}>Open result</Link></td>
                </tr>
              </tbody>
            </table>
          </div>
        ) : (
          <EmptyState
            title={response ? "No current result matches" : "No investigation in this session"}
            description={response ? "Adjust the search to find the current session result." : "Submit an incident to see its returned report here. No historical records are stored."}
            action={!response && <Link className="button button-primary" to="/investigations/new">Start an investigation</Link>}
          />
        )}
      </section>
    </main>
  );
}
