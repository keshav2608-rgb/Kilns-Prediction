import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";

const mockFixture = {
  mode: "synthetic_fixture",
  receptors: { type: "FeatureCollection", features: [] },
  screened: {
    type: "FeatureCollection",
    metadata: {
      total_detections: 2,
      flagged_potential_violations: 1,
      is_synthetic_fixture: true,
    },
    features: [
      {
        type: "Feature",
        id: "k-1",
        geometry: {
          type: "Polygon",
          coordinates: [[[77.14, 28.81], [77.141, 28.81], [77.141, 28.811], [77.14, 28.811], [77.14, 28.81]]],
        },
        properties: {
          kiln_id: "k-1",
          class_name: "FCBK",
          confidence: 0.74,
          district: "North Delhi",
          compliance_status: "potential violation, needs field verification",
          assessment_state: "Potential proximity concern",
          triggered_rules: [],
        },
      },
      {
        type: "Feature",
        id: "k-2",
        geometry: {
          type: "Polygon",
          coordinates: [[[77.04, 28.95], [77.041, 28.95], [77.041, 28.951], [77.04, 28.951], [77.04, 28.95]]],
        },
        properties: {
          kiln_id: "k-2",
          class_name: "Zigzag",
          confidence: 0.88,
          district: "Sonipat",
          compliance_status: "no rule trigger in available OSM/boundary data (not proof of compliance)",
          assessment_state: "No proximity concern identified",
          triggered_rules: [],
        },
      },
    ],
  },
};

describe("KilnWatch Delhi UI", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url === "/api/fixture") {
          return new Response(JSON.stringify(mockFixture), { status: 200 });
        }
        if (url.includes("/receptors")) {
          return new Response(JSON.stringify({ kiln_id: "k-1", count: 0, receptors: [] }), { status: 200 });
        }
        if (url.endsWith("/verify") && init?.method === "PATCH") {
          const updated = structuredClone(mockFixture.screened.features[0]);
          updated.properties.assessment_state = "Human verified";
          return new Response(JSON.stringify({ verification: { decision: "Human verified" }, feature: updated }), {
            status: 200,
          });
        }
        if (url === "/api/report") {
          return new Response(
            JSON.stringify({
              total_detections: 2,
              by_class: { FCBK: 1, Zigzag: 1 },
              by_assessment_state: { "Potential proximity concern": 1, "No proximity concern identified": 1 },
            }),
            { status: 200 }
          );
        }
        return new Response(JSON.stringify({ samples: [] }), { status: 200 });
      })
    );
  });

  it("renders mandatory disclaimer, filters classes, and supports human verification", async () => {
    render(<App />);
    await waitFor(() => expect(screen.getByTestId("kpi-total")).toHaveTextContent("2"));

    expect(screen.getByText(/potential violation, needs field verification/i)).toBeInTheDocument();
    expect(screen.getByText(/OpenStreetMap contributors \(ODbL\)/i)).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText("Filter by kiln class"), { target: { value: "Zigzag" } });
    expect(screen.getByTestId("kpi-total")).toHaveTextContent("1");

    fireEvent.change(screen.getByLabelText("Filter by kiln class"), { target: { value: "ALL" } });
    fireEvent.click(screen.getByRole("button", { name: /k-1/i }));

    await waitFor(() => expect(screen.getByText("Human field verification")).toBeInTheDocument());
    fireEvent.click(screen.getByRole("button", { name: /^Verify$/i }));

    await waitFor(() => expect(screen.getAllByText("Human verified").length).toBeGreaterThanOrEqual(1));
  });
});
