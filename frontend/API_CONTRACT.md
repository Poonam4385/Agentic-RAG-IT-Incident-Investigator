# Backend integration

The frontend uses the FastAPI contract implemented in `../backend/app`.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/v1/health` | Process liveness and API version |
| `GET` | `/api/v1/ready` | Application readiness; does not claim external dependencies are healthy |
| `GET` | `/api/v1/logs` | Filter and page through records from the local log MCP datasets |
| `POST` | `/api/v1/investigations` | Synchronously run the investigation workflow and return its report |

There is no investigation-history, report-history, polling, or standalone evidence endpoint. The app keeps only the latest response in browser memory for the current session.

The log explorer queries the existing `log` MCP server through `/api/v1/logs`. It supports `service`, `level`, `search`, `from`, `to`, and `limit` query parameters; the response includes normalized log fields, the matching record count, and available services.

The dashboard uses the health/readiness endpoints for API status and the latest in-memory report for current-session information. Historical incident totals, trends, service-health charts, and incident lists are not available because the backend does not expose a dashboard or incident-history endpoint and does not persist investigations.

## Incident request

The `IncidentRequest` Pydantic model requires `description`. The other fields are optional:

```json
{
  "incident_id": "INC-123",
  "description": "Checkout requests are failing.",
  "affected_service": "checkout",
  "environment": "production",
  "severity": "high",
  "start_time": "2026-11-17T10:00:00Z",
  "end_time": null,
  "additional_context": {
    "notes": "Deployment was reported shortly before the errors."
  }
}
```

Additional properties are rejected by the backend. The form does not send an incident title because the request schema does not define one.

## Investigation response

The response contains `investigation_id`, `status`, `incident_metadata`, `supervisor_decision`, the complete structured `report`, `warnings`, and `limitations`. Report sections follow `InvestigationReport`, including executive summary, incident overview, timeline, source-classified evidence, RCA, recommendation sections, unresolved issues, conclusion, evidence references, metadata, observations, gaps, errors, warnings, and limitations.

Current and historical evidence are displayed separately according to `source_classification`. Recommendations are advisory, preserve the backend approval flags, and cannot execute infrastructure actions.

The backend returns safe error envelopes with `error.code`, `error.message`, optional validation `details`, and `correlation_id`. The frontend displays sanitized messages and the support/correlation ID when available.

## Local API configuration

Set `VITE_API_BASE_URL` when the browser should call a separately hosted API directly. If unset, requests use the current origin; Vite development proxies `/api` to `VITE_DEV_API_PROXY_TARGET`, defaulting to `http://127.0.0.1:8000`.

For direct cross-origin browser calls, configure the backend's `CORS_ORIGINS` to include the frontend origin.

Example PowerShell development setup when the backend runs on port `8001`:

```powershell
$env:VITE_DEV_API_PROXY_TARGET = "http://127.0.0.1:8001"
npm run dev
```

No API credentials are stored in the frontend.
