import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { getErrorMessage, getLogs } from "../services/api.js";
import LogExplorer from "./LogExplorer.jsx";

vi.mock("../services/api.js", () => ({
  getErrorMessage: vi.fn((error) => error.message),
  getLogs: vi.fn(),
}));

vi.mock("../components/dashboard/ChartCard.jsx", () => ({
  default: () => null,
}));

const response = {
  logs: [
    {
      id: "payment_api_logs.csv:req-1",
      timestamp: "2026-01-01T12:00:00Z",
      level: "ERROR",
      service: "payment-api",
      message: "A payment request failed.",
      source: "payment_api_logs.csv",
      raw: { request_id: "req-1" },
    },
  ],
  total: 1,
  limit: 200,
  services: ["apache", "payment-api"],
};

describe("LogExplorer", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("loads real records and populates service filters from the API", async () => {
    getLogs.mockResolvedValue(response);

    render(<LogExplorer />);

    expect(await screen.findByText("A payment request failed.")).toBeInTheDocument();
    expect(screen.getByRole("option", { name: "apache" })).toBeInTheDocument();
    expect(screen.getByRole("option", { name: "payment-api" })).toBeInTheDocument();
    expect(screen.getByText("Showing 1 of 1 matching records")).toBeInTheDocument();
    expect(screen.queryByText("Backend data unavailable")).not.toBeInTheDocument();
    expect(getLogs).toHaveBeenCalledWith({
      service: undefined,
      level: undefined,
      search: undefined,
      from: undefined,
      to: undefined,
    });
  });

  it("sends search and time filters to the backend", async () => {
    getLogs.mockResolvedValue(response);

    render(<LogExplorer />);

    await screen.findByText("A payment request failed.");
    fireEvent.change(screen.getByPlaceholderText("Search message text"), {
      target: { value: "timeout" },
    });
    fireEvent.change(screen.getByLabelText("From"), {
      target: { value: "2026-01-01T10:00" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Apply filters" }));

    await waitFor(() => {
      expect(getLogs).toHaveBeenLastCalledWith({
        service: undefined,
        level: undefined,
        search: "timeout",
        from: new Date("2026-01-01T10:00").toISOString(),
        to: undefined,
      });
    });
  });

  it("shows an empty state without treating zero matches as a backend failure", async () => {
    getLogs.mockResolvedValue({ logs: [], total: 0, limit: 200, services: [] });

    render(<LogExplorer />);

    expect(await screen.findByText("No matching logs")).toBeInTheDocument();
    expect(screen.queryByText("Backend data unavailable")).not.toBeInTheDocument();
  });

  it("shows a safe service error when the log source is unavailable", async () => {
    getLogs.mockRejectedValue(new Error("Log data is temporarily unavailable."));
    getErrorMessage.mockReturnValue("Log data is temporarily unavailable.");

    render(<LogExplorer />);

    expect(
      await screen.findByText("Log data is temporarily unavailable."),
    ).toBeInTheDocument();
  });
});
