export type ReportStatus =
  | "completed"
  | "partial"
  | "insufficient_evidence"
  | "failed";

export type EvidenceSourceType =
  | "historical_rag"
  | "application_logs"
  | "service_metrics"
  | "prometheus"
  | "grafana";

export type EvidenceClassification = "historical" | "current";

export interface IncidentRequest {
  incident_id?: string | null;
  description: string;
  affected_service?: string | null;
  environment?: string | null;
  severity?: string | null;
  start_time?: string | null;
  end_time?: string | null;
  additional_context?: Record<string, unknown> | null;
}

export interface SupervisorDecision {
  status: "ready_for_rca" | "needs_more_evidence" | "conflicting_evidence" | "no_evidence";
  summary: string;
  evidence_ids: string[];
  reasons: string[];
  requires_rca: boolean;
  generated_at: string;
}

export interface ReportEvidenceReference {
  evidence_id: string;
  source_type: EvidenceSourceType;
  source_classification: EvidenceClassification;
  source_name: string;
  description: string;
  observed_at: string | null;
  service: string | null;
  associated_finding_ids: string[];
  associated_recommendation_ids: string[];
}

export interface EvidenceSourceGroup {
  source_type: EvidenceSourceType;
  source_classification: EvidenceClassification;
  evidence_ids: string[];
  affected_services: string[];
  observation_summaries: string[];
  confirmed_fact_ids: string[];
  hypothesis_ids: string[];
  contradictory_evidence_ids: string[];
}

export interface TimelineEvent {
  event_id: string;
  timestamp: string | null;
  description: string;
  service: string | null;
  source: string;
  evidence_ids: string[];
  event_type: string;
}

export interface RCAFinding {
  finding_id: string;
  summary: string;
  root_cause: string;
  affected_services: string[];
  contributing_factors: string[];
  supporting_evidence_ids: string[];
  contradicting_evidence_ids: string[];
  confidence: number;
  confidence_explanation: string;
  causal_reasoning: string;
}

export interface RCAHypothesis {
  hypothesis_id: string;
  description: string;
  supporting_evidence_ids: string[];
  contradicting_evidence_ids: string[];
  confidence: number;
  status: "supported" | "plausible" | "rejected" | "inconclusive";
}

export interface Recommendation {
  recommendation_id: string;
  title: string;
  description: string;
  category: "corrective" | "preventive" | "diagnostic";
  priority: "critical" | "high" | "medium" | "low";
  priority_rationale: string;
  urgency: "immediate" | "within_24_hours" | "planned" | "informational";
  rationale: string;
  contradiction_explanation: string | null;
  supporting_evidence_ids: string[];
  related_finding_ids: string[];
  affected_services: string[];
  expected_impact: string;
  implementation_risk: "low" | "medium" | "high";
  implementation_effort: "low" | "medium" | "high" | "unknown";
  prerequisites: string[];
  verification_steps: string[];
  rollback_considerations: string[];
  confidence: number;
  requires_human_approval: boolean;
  advisory_only: true;
}

export interface InvestigationReport {
  report_id: string;
  title: string;
  incident_id: string | null;
  incident_summary: string;
  affected_service: string | null;
  investigation_status:
    | "pending"
    | "in_progress"
    | "success"
    | "partial_success"
    | "no_evidence"
    | "completed"
    | "partial"
    | "failed";
  report_status: ReportStatus;
  executive_summary: {
    incident_id: string | null;
    incident_title: string;
    severity: string | null;
    affected_services: string[];
    incident_status: InvestigationReport["investigation_status"];
    description: string;
    outcome: string;
    root_cause_summary: string | null;
    operational_impact: string | null;
    key_recommendation_ids: string[];
    source_evidence_ids: string[];
    source_finding_ids: string[];
    source_recommendation_ids: string[];
  } | null;
  incident_overview: {
    incident_id: string | null;
    title: string;
    description: string;
    reported_symptoms: string[];
    affected_services: string[];
    environment: string | null;
    severity: string | null;
    start_time: string | null;
    end_time: string | null;
    scope: string[];
    investigation_status: InvestigationReport["investigation_status"];
    report_generated_at: string;
  } | null;
  timeline: TimelineEvent[];
  timeline_limitation: string | null;
  evidence_analysis: EvidenceSourceGroup[];
  root_cause_analysis: {
    status: string;
    findings: RCAFinding[];
    primary_finding_id: string | null;
    alternative_hypotheses: RCAHypothesis[];
    confidence: number | null;
    confidence_explanation: string | null;
    limitations: string[];
    unavailable_reason: string | null;
  } | null;
  recommendation_sections: {
    corrective_actions: Recommendation[];
    preventive_actions: Recommendation[];
    diagnostic_actions: Recommendation[];
    unavailable_reason: string | null;
  } | null;
  unresolved_issues: string[];
  conclusion: {
    outcome: string;
    root_cause_established: boolean;
    most_important_findings: string[];
    next_steps: string[];
    remaining_uncertainty: string[];
    source_evidence_ids: string[];
    source_finding_ids: string[];
    source_recommendation_ids: string[];
  } | null;
  evidence_references: ReportEvidenceReference[];
  investigation_metadata: Record<string, string | number | boolean | null>;
  observations: Array<Record<string, unknown>>;
  historical_findings: Array<Record<string, unknown>>;
  current_findings: Array<Record<string, unknown>>;
  root_cause: Record<string, unknown> | null;
  recommendations: Array<Record<string, unknown>>;
  evidence_gaps: Array<Record<string, unknown>>;
  limitations: string[];
  errors: string[];
  warnings: string[];
  generated_at: string;
}

export interface InvestigationResponse {
  investigation_id: string;
  status: ReportStatus;
  incident_metadata: IncidentRequest;
  supervisor_decision: SupervisorDecision | null;
  report: InvestigationReport;
  warnings: string[];
  limitations: string[];
}

export interface HealthResponse {
  status: "ok";
  application: string;
  api_version: string;
}

export interface ReadinessResponse {
  status: "ready";
  application: string;
  checks: Record<string, "ready">;
}
