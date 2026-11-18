import axios from "axios";

const storedBaseUrl =
  typeof window !== "undefined"
    ? window.localStorage.getItem("sentinel-api-base-url")
    : null;

export const apiClient = axios.create({
  baseURL: storedBaseUrl || import.meta.env.VITE_API_BASE_URL || "",
  timeout: 180_000,
  headers: { "Content-Type": "application/json" },
});

export class ApiClientError extends Error {
  status?: number;
  code?: string;
  correlationId?: string;
  fieldErrors: Record<string, string>;

  constructor(
    message: string,
    options: {
      status?: number;
      code?: string;
      correlationId?: string;
      fieldErrors?: Record<string, string>;
    } = {},
  ) {
    super(message);
    this.name = "ApiClientError";
    this.status = options.status;
    this.code = options.code;
    this.correlationId = options.correlationId;
    this.fieldErrors = options.fieldErrors ?? {};
  }
}

export function toSafeApiError(error: unknown): ApiClientError {
  if (!axios.isAxiosError(error)) {
    return new ApiClientError("The request could not be completed.");
  }

  const response = error.response;
  const body = response?.data as
    | {
        error?: { code?: string };
        correlation_id?: string;
      }
    | undefined;
  const correlationId =
    response?.headers?.["x-correlation-id"] || body?.correlation_id;
  const status = response?.status;
  const fieldErrors: Record<string, string> = {};

  if (status === 422) {
    const details = (
      response?.data as {
        error?: { details?: Array<{ location?: unknown[] }> };
      }
    )?.error?.details;
    for (const detail of details ?? []) {
      const field = detail.location
        ?.slice(1)
        .map(String)
        .filter((part) => part !== "body")
        .join(".");
      if (field) fieldErrors[field] = "Check this field.";
    }
    return new ApiClientError(
      "Some incident fields need attention. Check the highlighted fields.",
      {
        status,
        code: body?.error?.code,
        correlationId,
        fieldErrors,
      },
    );
  }

  if (status === 504 || error.code === "ECONNABORTED" || error.code === "ETIMEDOUT") {
    return new ApiClientError(
      "The investigation request timed out. Try again when the backend is available.",
      { status: 504, correlationId, code: "request_timeout" },
    );
  }

  if (status !== undefined) {
    return new ApiClientError(
      status >= 500
        ? "The backend could not complete the request."
        : "The backend rejected the request.",
      { status, code: body?.error?.code, correlationId },
    );
  }

  return new ApiClientError(
    "Could not reach the backend. Check the API URL and server status.",
    { code: "backend_unavailable" },
  );
}

export function getSafeErrorMessage(error: unknown): string {
  const apiError = error instanceof ApiClientError ? error : toSafeApiError(error);
  return apiError.correlationId
    ? `${apiError.message} Support ID: ${apiError.correlationId}`
    : apiError.message;
}
