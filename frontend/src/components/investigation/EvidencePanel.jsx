import { useMemo, useState } from "react";
import EmptyState from "../common/EmptyState.jsx";
import { formatDate, humanize } from "../../utils/formatters.js";

const sourceOrder = [
  "application_logs",
  "service_metrics",
  "prometheus",
  "grafana",
  "historical_rag",
];

function referenceId(evidenceId) {
  return `evidence-${encodeURIComponent(evidenceId)}`;
}

function EvidenceReference({ evidence }) {
  return (
    <article
      className={`evidence-reference evidence-${evidence.source_classification}`}
      id={referenceId(evidence.evidence_id)}
      key={evidence.evidence_id}
    >
      <div className="evidence-reference-heading">
        <strong>{evidence.evidence_id}</strong>
        <span className={`evidence-classification classification-${evidence.source_classification}`}>
          {evidence.source_classification === "historical" ? "Historical context" : "Current observation"}
        </span>
      </div>
      <p>{evidence.description}</p>
      <div className="evidence-reference-meta">
        <span>{humanize(evidence.source_type)}</span>
        <span>Source: {evidence.source_name}</span>
        {evidence.service && <span>Service: {evidence.service}</span>}
        <span>Timestamp: {formatDate(evidence.observed_at)}</span>
      </div>
      {(evidence.associated_finding_ids.length > 0 ||
        evidence.associated_recommendation_ids.length > 0) && (
        <details className="evidence-links">
          <summary>Related findings and recommendations</summary>
          {evidence.associated_finding_ids.length > 0 && (
            <p>Findings: {evidence.associated_finding_ids.join(", ")}</p>
          )}
          {evidence.associated_recommendation_ids.length > 0 && (
            <p>Recommendations: {evidence.associated_recommendation_ids.join(", ")}</p>
          )}
        </details>
      )}
    </article>
  );
}

export default function EvidencePanel({ report }) {
  const [classification, setClassification] = useState("current");
  const references = report?.evidence_references || [];
  const groups = report?.evidence_analysis || [];
  const shownReferences = useMemo(
    () =>
      references.filter(
        (reference) => reference.source_classification === classification,
      ),
    [references, classification],
  );
  const shownGroups = useMemo(
    () =>
      [...groups]
        .filter((group) => group.source_classification === classification)
        .sort(
          (left, right) =>
            sourceOrder.indexOf(left.source_type) -
            sourceOrder.indexOf(right.source_type),
        ),
    [groups, classification],
  );

  return (
    <section className="panel evidence-panel" aria-label="Evidence explorer">
      <div className="panel-heading">
        <div>
          <h2>Evidence explorer</h2>
          <p>Evidence classification is preserved from the validated report.</p>
        </div>
        <span className="evidence-count">{shownReferences.length} references</span>
      </div>
      <div className="evidence-tabs" role="tablist" aria-label="Evidence classification">
        <button
          type="button"
          role="tab"
          aria-selected={classification === "current"}
          className={`evidence-tab ${classification === "current" ? "active" : ""}`}
          onClick={() => setClassification("current")}
        >
          Current evidence
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={classification === "historical"}
          className={`evidence-tab ${classification === "historical" ? "active" : ""}`}
          onClick={() => setClassification("historical")}
        >
          Historical context
        </button>
      </div>
      {classification === "historical" && (
        <p className="historical-evidence-note">
          Historical incidents are reference material, not observations from this incident.
        </p>
      )}
      {shownGroups.map((group) => (
        <section className="evidence-source-group" key={`${group.source_type}-${group.source_classification}`}>
          <h3>{humanize(group.source_type)}</h3>
          {group.affected_services.length > 0 && (
            <p className="evidence-group-services">
              Affected services: {group.affected_services.join(", ")}
            </p>
          )}
          {group.observation_summaries.map((summary, index) => (
            <p className="evidence-observation" key={`${group.source_type}-summary-${index}`}>
              {summary}
            </p>
          ))}
          {group.confirmed_fact_ids.length > 0 && (
            <p className="evidence-fact-ids">
              Confirmed fact references: {group.confirmed_fact_ids.join(", ")}
            </p>
          )}
          {group.hypothesis_ids.length > 0 && (
            <p className="evidence-hypothesis-ids">
              Hypothesis references: {group.hypothesis_ids.join(", ")}
            </p>
          )}
          {group.contradictory_evidence_ids.length > 0 && (
            <p className="evidence-conflict-ids">
              Contradictory evidence: {group.contradictory_evidence_ids.join(", ")}
            </p>
          )}
        </section>
      ))}
      <div className="evidence-reference-list">
        {shownReferences.length > 0 ? (
          shownReferences.map((evidence) => (
            <EvidenceReference key={evidence.evidence_id} evidence={evidence} />
          ))
        ) : (
          <EmptyState
            compact
            title={`No ${classification} evidence references`}
            description="No evidence records of this classification were included in the report."
          />
        )}
      </div>
    </section>
  );
}
