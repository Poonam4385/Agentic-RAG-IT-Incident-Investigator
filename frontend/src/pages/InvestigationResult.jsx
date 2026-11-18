import { AlertTriangle, FileText } from "lucide-react";
import { Link, useParams } from "react-router-dom";
import PageHeader from "../components/common/PageHeader.jsx";
import DataUnavailable from "../components/common/DataUnavailable.jsx";
import StatusBadge from "../components/common/StatusBadge.jsx";
import EvidencePanel from "../components/investigation/EvidencePanel.jsx";
import { useInvestigation } from "../hooks/useInvestigation.js";
import { formatDate } from "../utils/formatters.js";

export default function InvestigationResult() {
  const { id } = useParams();
  const { investigation, lastUpdated, error } = useInvestigation(id);
  const report = investigation?.report;
  const incident = investigation?.incident_metadata;
  const summary = report?.executive_summary;

  return (
    <main className="page-content result-page">
      <PageHeader
        eyebrow="INVESTIGATION RESULT"
        title={report?.incident_overview?.title || report?.title || "Investigation details"}
        description={incident?.description || `Investigation ${id}`}
        actions={
          investigation && (
            <Link className="button button-primary" to={`/investigations/${encodeURIComponent(id)}/report`}>
              <FileText size={14} /> Full report
            </Link>
          )
        }
      />
      {error && <DataUnavailable title="Result not available" message={error} />}
      {investigation && report && (
        <>
          {(investigation.warnings.length > 0 || investigation.limitations.length > 0) && (
            <div className="inline-notice notice-warning">
              <AlertTriangle size={17} />
              <div>
                <strong>Review the investigation caveats</strong>
                <span>
                  {investigation.warnings.length} warning(s), {investigation.limitations.length} limitation(s) are included in the report.
                </span>
              </div>
            </div>
          )}
          <section className="panel incident-overview">
            <div className="incident-overview-title">
              <div>
                <span className="muted-cell">INVESTIGATION ID</span>
                <strong>{investigation.investigation_id}</strong>
              </div>
              <StatusBadge status={investigation.status} />
            </div>
            <div className="incident-meta-grid">
              <div><span>Incident ID</span><strong>{incident?.incident_id || report.incident_id || "Not provided"}</strong></div>
              <div><span>Affected service</span><strong>{incident?.affected_service || "Not provided"}</strong></div>
              <div><span>Severity</span><strong>{incident?.severity || "Not provided"}</strong></div>
              <div><span>Report generated</span><strong>{formatDate(report.generated_at)}</strong></div>
            </div>
            {lastUpdated && <div className="updated-note">Received in this browser session at {formatDate(lastUpdated)}. Investigation history is not persisted.</div>}
          </section>
          {summary && (
            <section className="panel session-summary">
              <div className="panel-heading"><div><h2>Executive summary</h2><p>Summary from the validated report</p></div></div>
              <p>{summary.description}</p>
              <p><strong>Outcome:</strong> {summary.outcome}</p>
              {summary.root_cause_summary && <p><strong>Probable cause:</strong> {summary.root_cause_summary}</p>}
              {summary.operational_impact && <p><strong>Supported impact:</strong> {summary.operational_impact}</p>}
            </section>
          )}
          <EvidencePanel report={report} />
          {investigation.supervisor_decision && (
            <section className="panel session-summary">
              <div className="panel-heading"><div><h2>Supervisor decision</h2><p>Decision returned by the backend</p></div><StatusBadge status={investigation.supervisor_decision.status} /></div>
              <p>{investigation.supervisor_decision.summary}</p>
            </section>
          )}
          <div className="result-footer">
            <span>Recommendations are advisory; no infrastructure action is executed by this application.</span>
            <Link to={`/investigations/${encodeURIComponent(id)}/report`}><FileText size={13} /> Read complete report</Link>
          </div>
        </>
      )}
    </main>
  );
}
