import { describe, expect, it, vi } from "vitest";
import { apiClient, toSafeApiError } from "./client.ts";
import { submitInvestigation } from "./investigation.ts";

const response = {
  investigation_id: "investigation-1",
  status: "partial",
  incident_metadata: { description: "Checkout requests are failing." },
  supervisor_decision: null,
  report: { report_status: "partial" },
  warnings: [],
  limitations: [],
};

describe("investigation API", () => {
  it("posts the IncidentRequest unchanged to the implemented endpoint", async () => {
    const request = {
      incident_id: "INC-1",
      description: "Checkout requests are failing.",
      affected_service: "checkout",
      environment: "production",
      severity: "high",
      start_time: "2026-11-17T10:00:00Z",
      end_time: null,
      additional_context: { notes: "Synthetic test" },
    };
    const post = vi.spyOn(apiClient, "post").mockResolvedValue({ data: response });

    await expect(submitInvestigation(request)).resolves.toEqual(response);

    expect(post).toHaveBeenCalledWith("/api/v1/investigations", request);
  });

  it("rejects incomplete or inconsistent report responses", async () => {
    vi.spyOn(apiClient, "post").mockResolvedValue({
      data: { ...response, status: "completed" },
    });

    await expect(
      submitInvestigation({ description: "Synthetic test." }),
    ).rejects.toThrow("incomplete investigation report");
  });

  it("converts validation errors to safe field messages", () => {
    const error = toSafeApiError({
      isAxiosError: true,
      response: {
        status: 422,
        data: {
          error: {
            code: "request_validation_error",
            details: [{ location: ["body", "description"], type: "string_too_short" }],
          },
          correlation_id: "support-123",
        },
        headers: {},
      },
    });

    expect(error.fieldErrors).toEqual({ description: "Check this field." });
    expect(error.correlationId).toBe("support-123");
    expect(error.message).not.toContain("string_too_short");
  });

  it("handles timeout, server, and unavailable errors without exposing response details", () => {
    const timeout = toSafeApiError({
      isAxiosError: true,
      code: "ECONNABORTED",
      response: undefined,
    });
    const server = toSafeApiError({
      isAxiosError: true,
      response: {
        status: 500,
        data: {
          error: { code: "workflow_failed", message: "private token contents" },
          correlation_id: "support-500",
        },
        headers: {},
      },
    });
    const unavailable = toSafeApiError({ isAxiosError: true, message: "Network Error" });

    expect(timeout.status).toBe(504);
    expect(server.message).not.toContain("private token contents");
    expect(server.correlationId).toBe("support-500");
    expect(unavailable.code).toBe("backend_unavailable");
  });
});
