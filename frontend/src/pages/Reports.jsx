import { Link } from "react-router-dom";
import PageHeader from "../components/common/PageHeader.jsx";
import EmptyState from "../components/common/EmptyState.jsx";
import StatusBadge from "../components/common/StatusBadge.jsx";
import { useInvestigationSession } from "../context/InvestigationContext.jsx";
import { formatDate } from "../utils/formatters.js";

export default function Reports() {
  const { latest } = useInvestigationSession();
  const response = latest?.response;
  const report = response?.report;

  return (
    <main className="page-content">
      <PageHeader
        eyebrow="CURRENT SESSION"
        title="Reports"
        description="Reports are held in browser memory for this session only. There is no report-history API."
      />
      <section className="panel list-panel">
        {response && report ? (
          <div className="table-scroll">
            <table className="data-table">
              <thead><tr><th>Report ID</th><th>Incident ID</th><th>Service</th><th>Status</th><th>Generated</th><th /></tr></thead>
              <tbody>
                <tr>
                  <td>{report.report_id}</td>
                  <td>{report.incident_id || "Not provided"}</td>
                  <td>{response.incident_metadata.affected_service || "Not provided"}</td>
                  <td><StatusBadge status={report.report_status} /></td>
                  <td>{formatDate(report.generated_at)}</td>
                  <td>
                    <Link className="text-link" to={`/investigations/${encodeURIComponent(response.investigation_id)}/report`}>
                      View report
                    </Link>
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        ) : (
          <EmptyState
            title="No report in this session"
            description="A returned report will appear here after an investigation. Reports are not persisted across browser reloads."
            action={<Link className="button button-primary" to="/investigations/new">New investigation</Link>}
          />
        )}
      </section>
    </main>
  );
}
