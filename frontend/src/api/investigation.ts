import { apiClient, toSafeApiError } from "./client";
import type {
  HealthResponse,
  IncidentRequest,
  InvestigationResponse,
  ReadinessResponse,
} from "./types";

const investigationPath = "/api/v1/investigations";

function isInvestigationResponse(value: unknown): value is InvestigationResponse {
  if (!value || typeof value !== "object") return false;
  const response = value as Partial<InvestigationResponse>;
  return (
    typeof response.investigation_id === "string" &&
    typeof response.status === "string" &&
    Boolean(response.report) &&
    typeof response.report?.report_status === "string" &&
    response.status === response.report.report_status &&
    Array.isArray(response.warnings) &&
    Array.isArray(response.limitations)
  );
}

export async function submitInvestigation(
  request: IncidentRequest,
): Promise<InvestigationResponse> {
  try {
    const { data } = await apiClient.post<InvestigationResponse>(
      investigationPath,
      request,
    );
    if (!isInvestigationResponse(data)) {
      throw new Error("The backend returned an incomplete investigation report.");
    }
    return data;
  } catch (error) {
    if (
      error instanceof Error &&
      error.message === "The backend returned an incomplete investigation report."
    ) {
      throw error;
    }
    throw toSafeApiError(error);
  }
}

export async function checkBackendHealth(): Promise<{
  status: "connected" | "disconnected";
  error?: string;
}> {
  try {
    const [healthResponse, readinessResponse] = await Promise.all([
      apiClient.get<HealthResponse>("/api/v1/health", { timeout: 4_000 }),
      apiClient.get<ReadinessResponse>("/api/v1/ready", { timeout: 4_000 }),
    ]);
    return {
      status:
        healthResponse.data.status === "ok" &&
        readinessResponse.data.status === "ready"
          ? "connected"
          : "disconnected",
    };
  } catch (error) {
    return { status: "disconnected", error: toSafeApiError(error).message };
  }
}
