# Mini Agentic RAG IT Incident Investigator

A prototype that gathers evidence about an IT incident and suggests a likely root cause and next steps.

## How it works
1. Five checks run in parallel with LangGraph: similar past incidents (RAG), application logs, service metrics, Prometheus and Grafana.
2. The evidence is combined, and a supervisor decides whether to analyse the root cause or report directly.
3. When a root cause analysis runs, recommendations can follow before the report.

If one check fails, the workflow records the gap and continues. The root-cause confidence score comes from a simple rule, so it is not a measured probability.

## Run it
Backend (from `backend/`):

    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    cp .env.example .env             # add your NVIDIA_API_KEY; never commit .env
    uvicorn app.main:app --reload

Frontend (from `frontend/`):

    npm install
    npm run dev

## Tests
    pip install pytest
    python -m pytest -q
