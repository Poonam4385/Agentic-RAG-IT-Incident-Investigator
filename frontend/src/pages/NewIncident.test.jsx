import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, Route, Routes, useParams } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import NewIncident from "./NewIncident.jsx";
import {
  InvestigationProvider,
  useInvestigationSession,
} from "../context/InvestigationContext.jsx";
import { startInvestigation } from "../services/api.js";
import { ApiClientError } from "../api/client.ts";

vi.mock("../services/api.js", () => ({
  startInvestigation: vi.fn(),
}));

function ResultPage() {
  const { id } = useParams();
  const { latest } = useInvestigationSession();
  return (
    <div>
      <span>Result route {id}</span>
      <span>{latest?.response?.report?.incident_summary}</span>
    </div>
  );
}

function renderForm() {
  return render(
    <InvestigationProvider>
      <MemoryRouter
        initialEntries={["/investigations/new"]}
        future={{ v7_startTransition: true, v7_relativeSplatPath: true }}
      >
        <Routes>
          <Route path="/investigations/new" element={<NewIncident />} />
          <Route path="/investigations/:id" element={<ResultPage />} />
        </Routes>
      </MemoryRouter>
    </InvestigationProvider>,
  );
}

const validResponse = {
  investigation_id: "investigation-42",
  status: "partial",
  report: {
    report_status: "partial",
    incident_summary: "A partial report was returned.",
  },
  warnings: [],
  limitations: [],
};

describe("NewIncident", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("requires the backend-required incident description", async () => {
    renderForm();
    fireEvent.click(screen.getByRole("button", { name: /submit investigation/i }));

    expect(await screen.findByText("Incident description is required.")).toBeInTheDocument();
    expect(startInvestigation).not.toHaveBeenCalled();
  });

  it("sends the schema fields and navigates to the returned report", async () => {
    startInvestigation.mockResolvedValue(validResponse);
    renderForm();
    fireEvent.change(screen.getByRole("textbox", { name: /description/i }), {
      target: { value: "Checkout requests are failing." },
    });
    fireEvent.change(screen.getByRole("textbox", { name: /affected service/i }), {
      target: { value: "checkout" },
    });
    fireEvent.change(screen.getByRole("textbox", { name: /additional context/i }), {
      target: { value: "Deployment note" },
    });
    fireEvent.click(screen.getByRole("button", { name: /submit investigation/i }));

    expect(await screen.findByText("A partial report was returned.")).toBeInTheDocument();
    expect(startInvestigation).toHaveBeenCalledWith({
      incident_id: null,
      description: "Checkout requests are failing.",
      affected_service: "checkout",
      environment: null,
      severity: null,
      start_time: null,
      end_time: null,
      additional_context: { notes: "Deployment note" },
    });
  });

  it("prevents duplicate submissions while the request is pending", async () => {
    let resolveRequest;
    startInvestigation.mockReturnValue(
      new Promise((resolve) => {
        resolveRequest = resolve;
      }),
    );
    renderForm();
    fireEvent.change(screen.getByRole("textbox", { name: /description/i }), {
      target: { value: "Checkout requests are failing." },
    });

    const submit = screen.getByRole("button", { name: /submit investigation/i });
    fireEvent.click(submit);
    fireEvent.click(submit);

    await waitFor(() => expect(startInvestigation).toHaveBeenCalledTimes(1));
    expect(submit).toBeDisabled();
    await act(async () => {
      resolveRequest(validResponse);
      await Promise.resolve();
    });
  });

  it("shows safe field validation errors from the API", async () => {
    startInvestigation.mockRejectedValue(
      new ApiClientError("Some incident fields need attention.", {
        status: 422,
        correlationId: "support-422",
        fieldErrors: { description: "Check this field." },
      }),
    );
    renderForm();
    fireEvent.change(screen.getByRole("textbox", { name: /description/i }), {
      target: { value: "A valid description." },
    });
    fireEvent.click(screen.getByRole("button", { name: /submit investigation/i }));

    expect(await screen.findByText("Check this field.")).toBeInTheDocument();
    expect(screen.getByText(/support-422/)).toBeInTheDocument();
  });
});
