import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import EvidencePanel from "./EvidencePanel.jsx";
import RecommendationPanel from "./RecommendationPanel.jsx";
import RCAReport from "./RCAReport.jsx";

const currentReference = {
  evidence_id: "log-current-1",
  source_type: "application_logs",
  source_classification: "current",
  source_name: "log-search",
  description: "Current checkout errors were observed.",
  observed_at: "2026-11-17T10:00:00Z",
  service: "checkout",
  associated_finding_ids: ["finding-1"],
  associated_recommendation_ids: ["rec-1"],
};

const historicalReference = {
  ...currentReference,
  evidence_id: "history-1",
  source_type: "historical_rag",
  source_classification: "historical",
  source_name: "historical-index",
  description: "A prior incident had a similar symptom.",
};

const recommendation = {
  recommendation_id: "rec-1",
  title: "Review connection capacity",
  description: "Review the current service connection evidence.",
  category: "diagnostic",
  priority: "medium",
  priority_rationale: "Further validation is useful.",
  urgency: "planned",
  rationale: "The finding remains probable.",
  contradiction_explanation: null,
  supporting_evidence_ids: ["log-current-1"],
  related_finding_ids: ["finding-1"],
  affected_services: ["checkout"],
  expected_impact: "Improve diagnosis.",
  implementation_risk: "low",
  implementation_effort: "low",
  prerequisites: [],
  verification_steps: ["Compare current service observations."],
  rollback_considerations: [],
  confidence: 0.6,
  requires_human_approval: true,
  advisory_only: true,
};

describe("report sections", () => {
  it("keeps historical references separate from current evidence", () => {
    render(
      <EvidencePanel
        report={{
          evidence_references: [currentReference, historicalReference],
          evidence_analysis: [],
        }}
      />,
    );

    expect(screen.getByText("Current checkout errors were observed.")).toBeInTheDocument();
    expect(screen.queryByText("A prior incident had a similar symptom.")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("tab", { name: /historical context/i }));
    expect(screen.getByText("Historical incidents are reference material, not observations from this incident.")).toBeInTheDocument();
    expect(screen.getByText("A prior incident had a similar symptom.")).toBeInTheDocument();
  });

  it("shows an explicit empty evidence state", () => {
    render(<EvidencePanel report={{ evidence_references: [], evidence_analysis: [] }} />);

    expect(screen.getByText("No current evidence references")).toBeInTheDocument();
  });

  it("surfaces approval requirements without offering an execution action", () => {
    const { container } = render(
      <RecommendationPanel
        sections={{
          corrective_actions: [],
          preventive_actions: [],
          diagnostic_actions: [recommendation],
          unavailable_reason: null,
        }}
      />,
    );

    expect(screen.getByText("Human approval is required.")).toBeInTheDocument();
    expect(screen.getByText("Advisory recommendation only. This application does not execute infrastructure changes.")).toBeInTheDocument();
    expect(container.querySelector("button")).toBeNull();
  });

  it("renders a partial report without asserting a confirmed root cause", () => {
    render(
      <RCAReport
        incident={{ affected_service: "checkout" }}
        report={{
          title: "Incident Investigation Report",
          incident_id: "INC-1",
          incident_summary: "Checkout errors.",
          affected_service: "checkout",
          report_status: "insufficient_evidence",
          investigation_status: "no_evidence",
          generated_at: "2026-11-17T10:00:00Z",
          executive_summary: null,
          incident_overview: null,
          timeline: [],
          timeline_limitation: "No timestamps were available.",
          evidence_analysis: [],
          root_cause_analysis: {
            status: "insufficient_evidence",
            findings: [],
            primary_finding_id: null,
            alternative_hypotheses: [],
            confidence: null,
            confidence_explanation: null,
            limitations: [],
            unavailable_reason: "Insufficient evidence.",
          },
          recommendation_sections: null,
          unresolved_issues: [],
          conclusion: null,
          evidence_references: [],
          investigation_metadata: {},
          observations: [],
          historical_findings: [],
          current_findings: [],
          root_cause: null,
          recommendations: [],
          evidence_gaps: [],
          limitations: [],
          errors: [],
          warnings: [],
        }}
      />,
    );

    expect(screen.getByText("No confirmed root cause was established in this investigation.")).toBeInTheDocument();
    expect(screen.getByText("Complete structured report data")).toBeInTheDocument();
  });
});
