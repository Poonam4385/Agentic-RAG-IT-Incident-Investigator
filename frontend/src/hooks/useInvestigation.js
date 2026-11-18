import { useInvestigationSession } from "../context/InvestigationContext.jsx";

export function useInvestigation(investigationId) {
  const { latest } = useInvestigationSession();
  const matches = latest?.response?.investigation_id === investigationId;

  return {
    investigation: matches ? latest.response : null,
    lastUpdated: matches ? latest.receivedAt : null,
    error:
      investigationId && !matches
        ? "This result is not available in the current browser session. Investigation history is not stored."
        : "",
  };
}
