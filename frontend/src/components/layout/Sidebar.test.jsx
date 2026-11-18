import { fireEvent, render, screen } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { describe, expect, it } from "vitest";
import Sidebar from "./Sidebar.jsx";

describe("sidebar navigation", () => {
  it("navigates to the incident intake page", async () => {
    render(
      <MemoryRouter initialEntries={["/"]} future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
        <Sidebar collapsed={false} onToggle={() => {}} mobileOpen={false} onNavigate={() => {}} />
        <Routes>
          <Route path="/" element={<div>Dashboard page</div>} />
          <Route path="/investigations/new" element={<div>New investigation page</div>} />
        </Routes>
      </MemoryRouter>,
    );

    fireEvent.click(screen.getByRole("link", { name: /new investigation/i }));

    expect(await screen.findByText("New investigation page")).toBeInTheDocument();
  });

  it("applies the responsive mobile navigation state", () => {
    const { container, rerender } = render(
      <MemoryRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
        <Sidebar collapsed={false} onToggle={() => {}} mobileOpen={false} onNavigate={() => {}} />
      </MemoryRouter>,
    );

    expect(container.querySelector(".sidebar-mobile-open")).toBeNull();
    rerender(
      <MemoryRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
        <Sidebar collapsed={false} onToggle={() => {}} mobileOpen onNavigate={() => {}} />
      </MemoryRouter>,
    );
    expect(container.querySelector(".sidebar-mobile-open")).toBeInTheDocument();
  });
});
