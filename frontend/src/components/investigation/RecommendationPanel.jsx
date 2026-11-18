import EmptyState from "../common/EmptyState.jsx";

const categories = [
  ["corrective_actions", "Immediate corrective actions"],
  ["preventive_actions", "Preventive actions"],
  ["diagnostic_actions", "Diagnostic and verification actions"],
];

function EvidenceLinks({ ids }) {
  if (!ids?.length) return <span>None provided</span>;
  return (
    <ul className="recommendation-evidence">
      {ids.map((id) => (
        <li key={id}>
          <a href={`#evidence-${encodeURIComponent(id)}`}>{id}</a>
        </li>
      ))}
    </ul>
  );
}

function RecommendationCard({ item }) {
  return (
    <article className="recommendation-card">
      <div className="recommendation-card-heading">
        <div>
          <span className="recommendation-id">{item.recommendation_id}</span>
          <h4>{item.title}</h4>
        </div>
        <span className={`severity-pill severity-${item.priority}`}>
          {item.priority}
        </span>
      </div>
      <p>{item.description}</p>
      <dl className="recommendation-details">
        <div><dt>Urgency</dt><dd>{item.urgency.replaceAll("_", " ")}</dd></div>
        <div><dt>Implementation risk</dt><dd>{item.implementation_risk}</dd></div>
        <div><dt>Implementation effort</dt><dd>{item.implementation_effort}</dd></div>
        <div><dt>Expected impact</dt><dd>{item.expected_impact}</dd></div>
        <div><dt>Confidence</dt><dd>{Math.round(item.confidence * 100)}%</dd></div>
        <div><dt>Human approval</dt><dd>{item.requires_human_approval ? "Required" : "Not required"}</dd></div>
      </dl>
      <p className="recommendation-rationale"><strong>Priority rationale:</strong> {item.priority_rationale}</p>
      <p className="recommendation-rationale"><strong>Rationale:</strong> {item.rationale}</p>
      {item.contradiction_explanation && (
        <p className="recommendation-rationale"><strong>Evidence caveat:</strong> {item.contradiction_explanation}</p>
      )}
      {item.affected_services.length > 0 && (
        <p className="recommendation-rationale"><strong>Affected services:</strong> {item.affected_services.join(", ")}</p>
      )}
      {item.prerequisites.length > 0 && (
        <div className="recommendation-prerequisites">
          <strong>Prerequisites</strong>
          <ul>{item.prerequisites.map((step, index) => <li key={index}>{step}</li>)}</ul>
        </div>
      )}
      <div className="recommendation-list-columns">
        <div>
          <strong>Verification steps</strong>
          {item.verification_steps.length > 0 ? (
            <ol>{item.verification_steps.map((step, index) => <li key={index}>{step}</li>)}</ol>
          ) : <p>Not provided.</p>}
        </div>
        <div>
          <strong>Rollback considerations</strong>
          {item.rollback_considerations.length > 0 ? (
            <ul>{item.rollback_considerations.map((step, index) => <li key={index}>{step}</li>)}</ul>
          ) : <p>Not provided.</p>}
        </div>
      </div>
      <div className="recommendation-related">
        <div><strong>Supporting evidence</strong><EvidenceLinks ids={item.supporting_evidence_ids} /></div>
        <div><strong>Related findings</strong><span>{item.related_finding_ids.length ? item.related_finding_ids.join(", ") : "None provided"}</span></div>
      </div>
      <div className="recommendation-advisory">
        Advisory recommendation only. This application does not execute infrastructure changes.
        {item.requires_human_approval && <strong> Human approval is required.</strong>}
      </div>
    </article>
  );
}

export default function RecommendationPanel({ sections }) {
  if (!sections) {
    return (
      <section className="panel recommendation-panel">
        <h3>Recommendations</h3>
        <EmptyState
          compact
          title="Recommendation section unavailable"
          description="No recommendation section was included in this report."
        />
      </section>
    );
  }

  const allRecommendations = categories.flatMap(([key]) => sections[key] || []);
  return (
    <section className="panel recommendation-panel">
      <div className="panel-heading">
        <div>
          <h3>Recommendations</h3>
          <p>All actions are advisory and require human review.</p>
        </div>
        <span className="evidence-count">{allRecommendations.length} actions</span>
      </div>
      {sections.unavailable_reason && (
        <p className="recommendation-unavailable">{sections.unavailable_reason}</p>
      )}
      {allRecommendations.length === 0 && !sections.unavailable_reason ? (
        <EmptyState compact title="No recommendations returned" description="The report contains no validated recommendation records." />
      ) : null}
      {categories.map(([key, title]) => {
        const items = sections[key] || [];
        if (!items.length) return null;
        return (
          <section className="recommendation-category" key={key}>
            <h4>{title}</h4>
            {items.map((item) => (
              <RecommendationCard key={item.recommendation_id} item={item} />
            ))}
          </section>
        );
      })}
    </section>
  );
}
