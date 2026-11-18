import { useState } from "react";
import {
  AlertTriangle,
  ArrowLeft,
  ArrowRight,
  Clock3,
  FileText,
  LoaderCircle,
  RotateCcw,
} from "lucide-react";
import { Link, useNavigate } from "react-router-dom";
import PageHeader from "../components/common/PageHeader.jsx";
import { useInvestigationSession } from "../context/InvestigationContext.jsx";
import { startInvestigation } from "../services/api.js";
import { ApiClientError } from "../api/client.ts";

const initialForm = {
  incident_id: "",
  description: "",
  affected_service: "",
  environment: "",
  severity: "",
  start_time: "",
  end_time: "",
  context_notes: "",
};

function toIsoTimestamp(value) {
  return value ? new Date(value).toISOString() : null;
}

export default function NewIncident() {
  const [form, setForm] = useState(initialForm);
  const [errors, setErrors] = useState({});
  const [submitError, setSubmitError] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const { saveLatest } = useInvestigationSession();
  const navigate = useNavigate();

  function update(field, value) {
    setForm((current) => ({ ...current, [field]: value }));
    setErrors((current) => ({ ...current, [field]: "" }));
    setSubmitError("");
  }

  function validate() {
    const next = {};
    if (!form.description.trim()) {
      next.description = "Incident description is required.";
    }
    if (
      form.start_time &&
      form.end_time &&
      new Date(form.end_time).getTime() < new Date(form.start_time).getTime()
    ) {
      next.end_time = "End time must be at or after start time.";
    }
    setErrors(next);
    return Object.keys(next).length === 0;
  }

  async function submit(event) {
    event.preventDefault();
    if (submitting || !validate()) return;

    setSubmitting(true);
    setSubmitError("");
    try {
      const request = {
        incident_id: form.incident_id.trim() || null,
        description: form.description.trim(),
        affected_service: form.affected_service.trim() || null,
        environment: form.environment.trim() || null,
        severity: form.severity.trim() || null,
        start_time: toIsoTimestamp(form.start_time),
        end_time: toIsoTimestamp(form.end_time),
        additional_context: form.context_notes.trim()
          ? { notes: form.context_notes.trim() }
          : null,
      };
      const response = await startInvestigation(request);
      saveLatest(response);
      navigate(`/investigations/${encodeURIComponent(response.investigation_id)}`);
    } catch (error) {
      if (error instanceof ApiClientError) {
        setErrors((current) => ({ ...current, ...error.fieldErrors }));
      }
      setSubmitError(
        error instanceof ApiClientError
          ? error.correlationId
            ? `${error.message} Support ID: ${error.correlationId}`
            : error.message
          : "The backend returned an incomplete investigation report.",
      );
    } finally {
      setSubmitting(false);
    }
  }

  function clearForm() {
    if (submitting) return;
    setForm(initialForm);
    setErrors({});
    setSubmitError("");
  }

  return (
    <main className="page-content form-page">
      <PageHeader
        eyebrow="INCIDENT INTAKE"
        title="New investigation"
        description="Submit incident details to the existing investigation workflow."
        actions={
          <Link className="button button-secondary" to="/incidents">
            <ArrowLeft size={15} /> Current session
          </Link>
        }
      />
      <div className="form-layout">
        <form className="panel investigation-form" onSubmit={submit} noValidate>
          <div className="form-section-title">
            <span className="section-index">01</span>
            <div>
              <h2>Incident details</h2>
              <p>Only fields defined by the backend request schema are sent.</p>
            </div>
          </div>
          <div className="form-grid">
            <label className="field">
              <span>Incident ID <em>Optional</em></span>
              <input
                value={form.incident_id}
                onChange={(event) => update("incident_id", event.target.value)}
                placeholder="Existing incident identifier"
                maxLength={120}
              />
            </label>
            <label className="field">
              <span>Affected service <em>Optional</em></span>
              <input
                value={form.affected_service}
                onChange={(event) => update("affected_service", event.target.value)}
                placeholder="Service name"
                maxLength={160}
              />
            </label>
            <label className="field field-wide">
              <span>Description <i>*</i></span>
              <textarea
                value={form.description}
                onChange={(event) => update("description", event.target.value)}
                placeholder="Describe the incident symptoms and relevant observations."
                rows={5}
                maxLength={4000}
                required
                aria-invalid={Boolean(errors.description)}
                aria-describedby={errors.description ? "description-error" : undefined}
              />
              <small
                id={errors.description ? "description-error" : undefined}
                className={errors.description ? "field-error" : "field-help"}
              >
                {errors.description || `${form.description.length}/4000 characters`}
              </small>
            </label>
            <label className="field">
              <span>Severity <em>Optional</em></span>
              <input
                value={form.severity}
                onChange={(event) => update("severity", event.target.value)}
                placeholder="For example: high"
                maxLength={80}
              />
            </label>
            <label className="field">
              <span>Environment <em>Optional</em></span>
              <input
                value={form.environment}
                onChange={(event) => update("environment", event.target.value)}
                placeholder="For example: production"
                maxLength={120}
              />
            </label>
            <label className="field">
              <span>Start time <em>Optional</em></span>
              <span className="input-icon-wrap">
                <Clock3 size={15} />
                <input
                  type="datetime-local"
                  value={form.start_time}
                  onChange={(event) => update("start_time", event.target.value)}
                  aria-label="Incident start time"
                />
              </span>
            </label>
            <label className="field">
              <span>End time <em>Optional</em></span>
              <span className="input-icon-wrap">
                <Clock3 size={15} />
                <input
                  type="datetime-local"
                  value={form.end_time}
                  onChange={(event) => update("end_time", event.target.value)}
                  aria-invalid={Boolean(errors.end_time)}
                  aria-label="Incident end time"
                />
              </span>
              {errors.end_time && <small className="field-error">{errors.end_time}</small>}
            </label>
            <label className="field field-wide">
              <span>Additional context <em>Optional</em></span>
              <span className="input-icon-wrap context-input">
                <FileText size={15} />
                <textarea
                  value={form.context_notes}
                  onChange={(event) => update("context_notes", event.target.value)}
                  placeholder="Relevant ticket, deployment, or team notes"
                  rows={3}
                  maxLength={2000}
                />
              </span>
            </label>
          </div>
          {submitError && (
            <div className="inline-notice notice-error" role="alert">
              <AlertTriangle size={17} />
              <div>
                <strong>Investigation could not be completed</strong>
                <span>{submitError}</span>
              </div>
            </div>
          )}
          {submitting && (
            <div className="inline-notice notice-warning" role="status" aria-live="polite">
              <LoaderCircle size={17} className="spin" />
              <div>
                <strong>Investigation in progress</strong>
                <span>The backend is processing this request. Keep this page open.</span>
              </div>
            </div>
          )}
          <div className="form-actions">
            <button
              type="button"
              className="button button-ghost"
              onClick={clearForm}
              disabled={submitting}
            >
              <RotateCcw size={14} /> Clear form
            </button>
            <button type="submit" className="button button-primary" disabled={submitting}>
              {submitting ? "Investigating…" : "Submit investigation"}
              {submitting ? <LoaderCircle size={15} className="spin" /> : <ArrowRight size={15} />}
            </button>
          </div>
        </form>
        <aside className="form-aside">
          <section className="panel intake-note">
            <div className="note-icon"><Clock3 size={17} /></div>
            <h3>Synchronous investigation</h3>
            <p>The request remains open until the workflow returns a full or partial structured report.</p>
            <div className="note-flow"><span>Incident intake</span><i /><span>Evidence review</span><i /><span>Report</span></div>
          </section>
          <section className="panel schema-note">
            <div className="schema-note-header"><AlertTriangle size={15} /><span>Decision support only</span></div>
            <p>Recommendations are advisory. This interface cannot execute infrastructure changes.</p>
            <Link to="/settings">Check API connection <ArrowRight size={13} /></Link>
          </section>
        </aside>
      </div>
    </main>
  );
}
