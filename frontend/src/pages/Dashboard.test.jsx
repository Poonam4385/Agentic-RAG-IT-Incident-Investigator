import { fireEvent, render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { useOutletContext } from "react-router-dom";
import { useInvestigationSession } from "../context/InvestigationContext.jsx";
import Dashboard from "./Dashboard.jsx";

vi.mock("react-router-dom", async (importOriginal) => {
  const actual = await importOriginal();
  return { ...actual, useOutletContext: vi.fn() };
});

vi.mock("../context/InvestigationContext.jsx", () => ({
  useInvestigationSession: vi.fn(),
}));

function renderDashboard() {
  return render(
    <MemoryRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
      <Dashboard />
    </MemoryRouter>,
  );
}

describe("Dashboard", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    useOutletContext.mockReturnValue({
      health: {
        status: "connected",
        lastChecked: new Date("2026-11-17T10:00:00Z"),
        refresh: vi.fn(),
      },
    });
    useInvestigationSession.mockReturnValue({ latest: null });
  });

  it("shows supported current-session data without requesting an unconfigured dashboard API", () => {
    renderDashboard();

    expect(screen.getByText("Backend API")).toBeInTheDocument();
    expect(screen.getByText("Connected")).toBeInTheDocument();
    expect(screen.getByText("Session result")).toBeInTheDocument();
    expect(screen.getByText("Historical analytics")).toBeInTheDocument();
    expect(screen.queryByText("Dashboard data unavailable")).not.toBeInTheDocument();
    expect(screen.queryByText("Total incidents")).not.toBeInTheDocument();
  });

  it("shows the latest report details and refreshes backend status on request", () => {
    const refresh = vi.fn();
    useOutletContext.mockReturnValue({
      health: { status: "connected", lastChecked: null, refresh },
    });
    useInvestigationSession.mockReturnValue({
      latest: {
        response: {
          investigation_id: "investigation-1",
          status: "partial",
          report: {
            title: "Checkout latency",
            incident_id: "INC-17",
            incident_summary: "Requests slowed after deployment.",
            generated_at: "2026-11-17T10:00:00Z",
            evidence_references: [{ evidence_id: "e-1" }, { evidence_id: "e-2" }],
          },
        },
      },
    });

    renderDashboard();

    expect(screen.getByText("Checkout latency")).toBeInTheDocument();
    expect(screen.getByText(/INC-17/)).toBeInTheDocument();
    expect(screen.getByText("2")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Refresh API status" }));
    expect(refresh).toHaveBeenCalledOnce();
  });
});
