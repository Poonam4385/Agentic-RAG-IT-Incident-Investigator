import { useParams, Link } from "react-router-dom";
import { ArrowLeft } from "lucide-react";
import PageHeader from "../components/common/PageHeader.jsx";
import DataUnavailable from "../components/common/DataUnavailable.jsx";
import RCAReport from "../components/investigation/RCAReport.jsx";
import { useInvestigation } from "../hooks/useInvestigation.js";

export default function ReportDetail() {
  const { id } = useParams();
  const { investigation, error } = useInvestigation(id);
  const incident = investigation?.incident_metadata;
  const report = investigation?.report;
  return (
    <main className="page-content">
      <PageHeader
        eyebrow="INVESTIGATION REPORT"
        title={report?.title || "Investigation report"}
        description={`Investigation ${id}`}
        actions={
          <Link className="button button-secondary" to={`/investigations/${encodeURIComponent(id)}`}>
            <ArrowLeft size={14} /> Investigation overview
          </Link>
        }
      />
      {error && <DataUnavailable title="Report not available in this session" message={error} />}
      {investigation && <RCAReport report={report} incident={incident} />}
    </main>
  );
}
