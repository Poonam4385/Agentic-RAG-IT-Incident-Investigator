import { apiClient, getSafeErrorMessage } from "../api/client.ts";
import { checkBackendHealth, submitInvestigation } from "../api/investigation.ts";

export { apiClient };

export class BackendContractUnavailableError extends Error {
  constructor(feature) {
    super(`The backend does not expose a configured API for ${feature}.`);
    this.name = "BackendContractUnavailableError";
    this.feature = feature;
  }
}

export function getErrorMessage(error) {
  if (error instanceof BackendContractUnavailableError) return error.message;
  return getSafeErrorMessage(error);
}

export { checkBackendHealth };

export async function startInvestigation(requestBody) {
  return submitInvestigation(requestBody);
}

export async function getIncidents(params) {
  return getConfiguredData("incident history", "VITE_API_INCIDENTS_PATH", params);
}

export async function getLogs(params) {
  const { data } = await apiClient.get("/api/v1/logs", { params });
  return data;
}

export async function getMetrics(params) {
  return getConfiguredData("service metrics", "VITE_API_METRICS_PATH", params);
}

export async function getMCPStatus() {
  return getConfiguredData("MCP server status and tool discovery", "VITE_API_MCP_STATUS_PATH");
}

export async function getRAGStatus() {
  return getConfiguredData("RAG collection status and document listing", "VITE_API_RAG_STATUS_PATH");
}

export async function searchHistoricalIncidents(params) {
  return getConfiguredData("historical incident retrieval", "VITE_API_RAG_SEARCH_PATH", params);
}

export async function getReports() {
  return getConfiguredData("report history", "VITE_API_REPORTS_PATH");
}

function getConfiguredPath(feature, variable) {
  const path = import.meta.env[variable];
  if (!path) throw new BackendContractUnavailableError(feature);
  return path;
}

async function getConfiguredData(feature, variable, params) {
  const path = getConfiguredPath(feature, variable);
  const { data } = await apiClient.get(path, { params });
  return data;
}