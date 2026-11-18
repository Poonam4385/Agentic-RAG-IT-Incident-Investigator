import { AlertTriangle, FileText } from "lucide-react";
import EmptyState from "../common/EmptyState.jsx";
import StatusBadge from "../common/StatusBadge.jsx";
import EvidencePanel from "./EvidencePanel.jsx";
import RecommendationPanel from "./RecommendationPanel.jsx";
import { formatDate, humanize } from "../../utils/formatters.js";

function EvidenceLinks({ ids = [] }) {
  if (!ids.length) return <span>None provided</span>;
  return (
    <ul className="report-reference-list">
      {ids.map((id) => (
        <li key={id}><a href={`#evidence-${encodeURIComponent(id)}`}>{id}</a></li>
      ))}
    </ul>
  );
}

function TextList({ items, empty = "None reported." }) {
  if (!items?.length) return <p className="report-empty-copy">{empty}</p>;
  return <ul>{items.map((item, index) => <li key={index}>{item}</li>)}</ul>;
}

function Timeline({ events, limitation }) {
  if (!events?.length) {
    return <p className="report-empty-copy">{limitation || "No timestamped timeline events were included."}</p>;
  }
  return (
    <ol className="report-timeline">
      {events.map((event) => (
        <li key={event.event_id}>
          <div className="report-timeline-marker" />
          <div className="report-timeline-content">
            <div className="report-timeline-meta">
              <strong>{event.timestamp ? formatDate(event.timestamp) : "Timestamp unavailable"}</strong>
              <span>{humanize(event.event_type)}</span>
            </div>
            <p>{event.description}</p>
            <small>{event.service || "Service not specified"} · Source: {event.source}</small>
            <EvidenceLinks ids={event.evidence_ids} />
          </div>
        </li>
      ))}
    </ol>
  );
}

function Finding({ finding, primary }) {
  return (
    <article className="rca-finding" id={`finding-${encodeURIComponent(finding.finding_id)}`}>
      <div className="rca-finding-heading">
        <div>
          <span className="recommendation-id">{finding.finding_id}</span>
          <h4>{primary ? "Primary probable finding" : "Finding"}</h4>
        </div>
        <span className="confidence-label">{Math.round(finding.confidence * 100)}% confidence</span>
      </div>
      <p><strong>{finding.summary}</strong></p>
      <p>{finding.root_cause}</p>
      <p>{finding.causal_reasoning}</p>
      {finding.affected_services.length > 0 && (
        <p><strong>Affected services:</strong> {finding.affected_services.join(", ")}</p>
      )}
      {finding.contributing_factors.length > 0 && (
        <div><strong>Contributing factors</strong><TextList items={finding.contributing_factors} /></div>
      )}
      <div className="finding-evidence-grid">
        <div><strong>Supporting evidence</strong><EvidenceLinks ids={finding.supporting_evidence_ids} /></div>
        <div><strong>Contradicting evidence</strong><EvidenceLinks ids={finding.contradicting_evidence_ids} /></div>
      </div>
      <small>{finding.confidence_explanation}</small>
    </article>
  );
}

function RootCauseAnalysis({ section }) {
  if (!section) {
    return <EmptyState compact title="Root-cause section unavailable" description="No RCA section was included in this report." />;
  }

  const primaryId = section.primary_finding_id;
  const primary = section.findings.find((finding) => finding.finding_id === primaryId);
  return (
    <section className="report-section">
      <div className="report-section-heading">
        <h3>Root cause analysis</h3>
        <StatusBadge status={section.status} />
      </div>
      {section.unavailable_reason && <p>{section.unavailable_reason}</p>}
      {primary ? (
        <div className="root-cause-card root-cause-unverified">
          <div className="root-cause-heading"><AlertTriangle size={17} /><strong>Probable cause · not independently verified</strong></div>
          <Finding finding={primary} primary />
        </div>
      ) : (
        <p className="report-empty-copy">No confirmed root cause was established in this investigation.</p>
      )}
      {section.findings.filter((finding) => finding.finding_id !== primaryId).map((finding) => (
        <Finding key={finding.finding_id} finding={finding} primary={false} />
      ))}
      {section.confidence !== null && section.confidence !== undefined && (
        <p><strong>Overall RCA confidence:</strong> {Math.round(section.confidence * 100)}%</p>
      )}
      {section.confidence_explanation && <p>{section.confidence_explanation}</p>}
      {section.alternative_hypotheses.length > 0 && (
        <div className="hypotheses-list">
          <h4>Alternative hypotheses</h4>
          {section.alternative_hypotheses.map((hypothesis) => (
            <article key={hypothesis.hypothesis_id} className="hypothesis-card">
              <div><strong>{hypothesis.hypothesis_id}</strong><StatusBadge status={hypothesis.status} /></div>
              <p>{hypothesis.description}</p>
              <p>Confidence: {Math.round(hypothesis.confidence * 100)}%</p>
              <div className="finding-evidence-grid">
                <div><strong>Supporting evidence</strong><EvidenceLinks ids={hypothesis.supporting_evidence_ids} /></div>
                <div><strong>Contradicting evidence</strong><EvidenceLinks ids={hypothesis.contradicting_evidence_ids} /></div>
              </div>
            </article>
          ))}
        </div>
      )}
      {section.limitations.length > 0 && (
        <div><h4>Investigation limitations</h4><TextList items={section.limitations} /></div>
      )}
    </section>
  );
}

export default function RCAReport({ report, incident }) {
  if (!report) {
    return <EmptyState title="No structured report returned" description="A report appears when the backend includes it in the investigation response." />;
  }

  const summary = report.executive_summary;
  const overview = report.incident_overview;
  const conclusion = report.conclusion;

  return (
    <article className="panel rca-report">
      <header className="report-header">
        <div>
          <div className="eyebrow"><FileText size={13} /> INCIDENT INVESTIGATION REPORT</div>
          <h2>{report.title}</h2>
          <p>
            {report.incident_id || incident?.incident_id || "Incident ID unavailable"}
            {" · "}
            {report.affected_service || incident?.affected_service || "Service not specified"}
            {" · Generated "}
            {formatDate(report.generated_at)}
          </p>
        </div>
        <StatusBadge status={report.report_status} />
      </header>

      {summary ? (
        <section className="report-section report-executive-summary">
          <h3>Executive summary</h3>
          <div className="report-facts">
            <section><span>Severity</span><strong>{summary.severity || "Not provided"}</strong></section>
            <section><span>Incident status</span><strong>{humanize(summary.incident_status)}</strong></section>
            <section><span>Affected services</span><strong>{summary.affected_services.length ? summary.affected_services.join(", ") : "Not provided"}</strong></section>
          </div>
          <p>{summary.description}</p>
          <p><strong>Investigation outcome:</strong> {summary.outcome}</p>
          {summary.root_cause_summary && <p><strong>Probable root cause:</strong> {summary.root_cause_summary}</p>}
          {summary.operational_impact && <p><strong>Supported operational impact:</strong> {summary.operational_impact}</p>}
          {!summary.operational_impact && <p className="report-empty-copy">No business or operational impact was stated in the validated report.</p>}
          {summary.key_recommendation_ids.length > 0 && (
            <p><strong>Key recommendation IDs:</strong> {summary.key_recommendation_ids.join(", ")}</p>
          )}
        </section>
      ) : (
        <EmptyState compact title="Executive summary unavailable" description="The report did not include an executive summary." />
      )}

      <section className="report-section">
        <h3>Incident overview</h3>
        {overview ? (
          <div className="report-overview-grid">
            <p><strong>Title:</strong> {overview.title}</p>
            <p><strong>Description:</strong> {overview.description}</p>
            <p><strong>Severity:</strong> {overview.severity || "Not provided"}</p>
            <p><strong>Environment:</strong> {overview.environment || "Not provided"}</p>
            <p><strong>Affected services:</strong> {overview.affected_services.length ? overview.affected_services.join(", ") : "Not provided"}</p>
            <p><strong>Reported symptoms:</strong> {overview.reported_symptoms.length ? overview.reported_symptoms.join(", ") : "Not provided"}</p>
            <p><strong>Scope:</strong> {overview.scope.length ? overview.scope.join(", ") : "Not provided"}</p>
            <p><strong>Start:</strong> {formatDate(overview.start_time)}</p>
            <p><strong>End:</strong> {formatDate(overview.end_time)}</p>
            <p><strong>Investigation status:</strong> {humanize(overview.investigation_status)}</p>
          </div>
        ) : <p className="report-empty-copy">Incident overview was not included.</p>}
      </section>

      <section className="report-section">
        <h3>Incident timeline</h3>
        <Timeline events={report.timeline} limitation={report.timeline_limitation} />
      </section>

      <section className="report-section">
        <h3>Evidence analysis by source</h3>
        {report.evidence_analysis.length ? (
          <div className="report-evidence-groups">
            {report.evidence_analysis.map((group) => (
              <details key={`${group.source_type}-${group.source_classification}`}>
                <summary>{humanize(group.source_type)} · {humanize(group.source_classification)} ({group.evidence_ids.length})</summary>
                <p>Evidence IDs: {group.evidence_ids.join(", ") || "None"}</p>
                <p>Services: {group.affected_services.join(", ") || "Not specified"}</p>
                <TextList items={group.observation_summaries} empty="No observation summaries provided." />
                <p>Confirmed fact references: {group.confirmed_fact_ids.join(", ") || "None"}</p>
                <p>Hypothesis references: {group.hypothesis_ids.join(", ") || "None"}</p>
                <p>Contradictory evidence IDs: {group.contradictory_evidence_ids.join(", ") || "None"}</p>
              </details>
            ))}
          </div>
        ) : <p className="report-empty-copy">No source-grouped evidence analysis was included.</p>}
      </section>

      <EvidencePanel report={report} />
      <RootCauseAnalysis section={report.root_cause_analysis} />
      <RecommendationPanel sections={report.recommendation_sections} />

      <section className="report-section">
        <h3>Risks and unresolved issues</h3>
        <TextList items={report.unresolved_issues} empty="No unresolved issues were reported." />
        {report.evidence_gaps.length > 0 && (
          <details>
            <summary>Evidence gaps ({report.evidence_gaps.length})</summary>
            <pre className="report-json">{JSON.stringify(report.evidence_gaps, null, 2)}</pre>
          </details>
        )}
      </section>

      <section className="report-section">
        <h3>Conclusion</h3>
        {conclusion ? (
          <>
            <p>{conclusion.outcome}</p>
            <p><strong>Root cause established:</strong> {conclusion.root_cause_established ? "Yes, according to the report" : "No"}</p>
            <div className="report-conclusion-grid">
              <div><strong>Most important findings</strong><TextList items={conclusion.most_important_findings} /></div>
              <div><strong>Recommended next steps</strong><TextList items={conclusion.next_steps} /></div>
              <div><strong>Remaining uncertainty</strong><TextList items={conclusion.remaining_uncertainty} /></div>
            </div>
          </>
        ) : <p className="report-empty-copy">Conclusion was not included in the report.</p>}
      </section>

      <section className="report-section">
        <h3>Warnings and limitations</h3>
        <TextList items={report.warnings} empty="No warnings reported." />
        <TextList items={report.limitations} empty="No additional limitations reported." />
        {report.errors.length > 0 && <div><h4>Investigation errors</h4><TextList items={report.errors} /></div>}
        {report.timeline_limitation && <p>{report.timeline_limitation}</p>}
      </section>

      <details className="report-raw-details">
        <summary>Complete structured report data</summary>
        <pre className="report-json">{JSON.stringify(report, null, 2)}</pre>
      </details>
    </article>
  );
}
