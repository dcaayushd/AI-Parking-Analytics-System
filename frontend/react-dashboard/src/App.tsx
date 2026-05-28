import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { Cell, Pie, PieChart, ResponsiveContainer } from "recharts";
import EnhancedCameraFeedView from "./EnhancedCameraFeed";
import "./styles.css";

type Point = { x: number; y: number };
type Slot = {
  slot_id: string;
  polygon: { points: Point[] };
  state: "free" | "occupied" | "unknown" | "blocked" | "reserved" | "maintenance";
  confidence: number;
  camera_id?: string;
  layout_version?: string;
  observed_at?: string;
};
type Lot = { width: number; height: number; reference_image_uri?: string | null; slots: Slot[] };
type Utilization = {
  total_slots: number;
  occupied_slots: number;
  free_slots: number;
  unknown_slots: number;
  utilization_rate: number;
};
type AutoGridSuggestion = {
  status: string;
  suggested: {
    columns: number;
    rows: number;
    sides: number;
    image_width: number;
    image_height: number;
    margin_top: number;
    margin_bottom: number;
    margin_left: number;
    margin_right: number;
    gutter_horizontal: number;
    gutter_vertical: number;
  };
  detected_spaces: number;
  total_spaces: number;
  source: string;
};

function resolveApiBase() {
  const configured = import.meta.env.VITE_API_BASE_URL as string | undefined;
  if (import.meta.env.DEV) {
    return "/api";
  }

  return configured || "/api";
}

const API_BASE = resolveApiBase();
const colors: Record<string, string> = {
  free: "#14914f",
  occupied: "#c0352b",
  unknown: "#c47a00",
  blocked: "#56606b",
  reserved: "#2f66b3",
  maintenance: "#725ac1",
};
const labels: Record<string, string> = {
  free: "FREE",
  occupied: "OCCUPIED",
  unknown: "UNKNOWN",
  blocked: "BLOCKED",
  reserved: "RESERVED",
  maintenance: "SERVICE",
};

function bounds(slot: Slot) {
  const xs = slot.polygon.points.map((point) => point.x);
  const ys = slot.polygon.points.map((point) => point.y);
  return {
    x1: Math.min(...xs),
    y1: Math.min(...ys),
    x2: Math.max(...xs),
    y2: Math.max(...ys),
  };
}

function SpaceList({ lot }: { lot: Lot }) {
  return (
    <div className="spaceList">
      {lot.slots.map((slot) => (
        <div className={`stateRow ${slot.state}`} key={slot.slot_id}>
          <b>{slot.slot_id}</b>
          <span>{labels[slot.state] ?? slot.state.toUpperCase()}</span>
          <small>{Math.round(slot.confidence * 100)}%</small>
        </div>
      ))}
    </div>
  );
}

function CameraFeedView({ lot }: { lot: Lot }) {
  const cameraId = lot.slots[0]?.camera_id ?? "pklot-pucpr-camera";
  return <EnhancedCameraFeedView lot={lot} cameraId={cameraId} />;
}

function LotMap({
  lot,
  viewMode,
  onViewMode,
}: {
  lot: Lot;
  viewMode: "camera" | "map" | "list";
  onViewMode: (mode: "camera" | "map" | "list") => void;
}) {
  const hasSlots = lot.slots.length > 0;
  const slotBounds = lot.slots.map(bounds);
  const minX = hasSlots ? Math.min(...slotBounds.map((item) => item.x1)) : 0;
  const minY = hasSlots ? Math.min(...slotBounds.map((item) => item.y1)) : 0;
  const maxX = hasSlots ? Math.max(...slotBounds.map((item) => item.x2)) : 1;
  const maxY = hasSlots ? Math.max(...slotBounds.map((item) => item.y2)) : 1;
  const width = Math.max(maxX - minX, 1);
  const height = Math.max(maxY - minY, 1);

  return (
    <section className="lot">
      <div className="lotHeader">
        <div>
          <h2>Top-Down Parking View</h2>
          <p>Live occupancy detection with calibrated overlays</p>
        </div>
        <div className="lotControls">
          <div className="modeSwitch" role="group" aria-label="Lot view mode">
            <button className={viewMode === "camera" ? "active" : ""} onClick={() => onViewMode("camera")}>
              Camera Feed
            </button>
            <button className={viewMode === "map" ? "active" : ""} onClick={() => onViewMode("map")}>
              Schematic Map
            </button>
            <button className={viewMode === "list" ? "active" : ""} onClick={() => onViewMode("list")}>
              List
            </button>
          </div>
          <div className="legend">
            {Object.entries(colors).map(([state, color]) => (
              <span key={state}>
                <i style={{ background: color }} />
                {state}
              </span>
            ))}
          </div>
        </div>
      </div>
      {viewMode === "camera" ? (
        <CameraFeedView lot={lot} />
      ) : viewMode === "list" ? (
        <SpaceList lot={lot} />
      ) : hasSlots ? (
        <div className="lotSurface">
          <div className="lane laneA" />
          <div className="lane laneB" />
          {lot.slots.map((slot, index) => {
            const b = slotBounds[index];
            const style = {
              left: `${((b.x1 - minX) / width) * 100}%`,
              top: `${((b.y1 - minY) / height) * 100}%`,
              width: `${((b.x2 - b.x1) / width) * 100}%`,
              height: `${((b.y2 - b.y1) / height) * 100}%`,
              borderColor: colors[slot.state],
            };
            return (
              <div className={`space ${slot.state}`} style={style} key={slot.slot_id}>
                <b>{slot.slot_id}</b>
                <strong>{labels[slot.state] ?? slot.state.toUpperCase()}</strong>
                <small>{Math.round(slot.confidence * 100)}%</small>
              </div>
            );
          })}
        </div>
      ) : (
        <div className="lotEmpty">
          No calibrated slots yet. Use auto-calibration to generate a grid layout.
        </div>
      )}
    </section>
  );
}

function App() {
  const [lot, setLot] = useState<Lot | null>(null);
  const [utilization, setUtilization] = useState<Utilization | null>(null);
  const [viewMode, setViewMode] = useState<"camera" | "map" | "list">("camera");
  const [loadError, setLoadError] = useState<string | null>(null);
  const [autoGridStatus, setAutoGridStatus] = useState<
    "idle" | "loading" | "ready" | "applied" | "error"
  >("idle");
  const [autoGridMessage, setAutoGridMessage] = useState<string | null>(null);
  const [autoGridSuggestion, setAutoGridSuggestion] = useState<AutoGridSuggestion | null>(null);

  const load = useCallback(async () => {
    try {
      const requestInit: RequestInit = {
        cache: "no-store",
        headers: { "Cache-Control": "no-cache" },
      };
      const [lotResponse, utilizationResponse] = await Promise.all([
        fetch(`${API_BASE}/lot/topdown?t=${Date.now()}`, requestInit),
        fetch(`${API_BASE}/analytics/utilization?t=${Date.now()}`, requestInit),
      ]);
      if (!lotResponse.ok || !utilizationResponse.ok) {
        throw new Error(
          `API returned ${lotResponse.status}/${utilizationResponse.status}`,
        );
      }
      setLot(await lotResponse.json());
      setUtilization(await utilizationResponse.json());
      setLoadError(null);
    } catch (error) {
      const message = error instanceof Error ? error.message : "Unknown API error";
      setLoadError(`Could not load parking API at ${API_BASE}: ${message}`);
    }
  }, []);

  useEffect(() => {
    load();
    const timer = window.setInterval(load, 3000);
    return () => window.clearInterval(timer);
  }, [load]);

  const chartData = useMemo(() => {
    if (!lot) return [];
    const counts = lot.slots.reduce<Record<string, number>>((acc, slot) => {
      acc[slot.state] = (acc[slot.state] ?? 0) + 1;
      return acc;
    }, {});
    return Object.entries(counts).map(([name, value]) => ({ name, value }));
  }, [lot]);
  const freeSlots = useMemo(() => lot?.slots.filter((slot) => slot.state === "free") ?? [], [lot]);
  const occupiedSlots = useMemo(
    () => lot?.slots.filter((slot) => slot.state === "occupied") ?? [],
    [lot],
  );

  if (loadError) return <main className="page">{loadError}</main>;
  if (!lot || !utilization) return <main className="page">Loading parking console...</main>;

  const isUncalibrated = lot.slots.length === 0;
  const handleAutoGrid = async () => {
    if (!isUncalibrated || autoGridStatus === "loading") return;
    setAutoGridStatus("loading");
    setAutoGridMessage(null);
    try {
      const width = lot.width > 1 ? Math.round(lot.width) : 1920;
      const height = lot.height > 1 ? Math.round(lot.height) : 1080;
      const cameraId = lot.slots[0]?.camera_id ?? "pklot-pucpr-camera";
      const autoGridResponse = await fetch(
        `${API_BASE}/vision/auto-grid?image_width=${width}&image_height=${height}&camera_id=${encodeURIComponent(cameraId)}`,
      );
      if (!autoGridResponse.ok) {
        throw new Error(`Auto-grid failed (${autoGridResponse.status})`);
      }
      const suggestion = (await autoGridResponse.json()) as AutoGridSuggestion;
      setAutoGridSuggestion(suggestion);
      setAutoGridStatus("ready");

      const config = suggestion.suggested;
      const params = new URLSearchParams({
        camera_id: cameraId,
        columns: String(config.columns),
        rows: String(config.rows),
        sides: String(config.sides),
        image_width: String(config.image_width),
        image_height: String(config.image_height),
        margin_top: String(config.margin_top),
        margin_bottom: String(config.margin_bottom),
        margin_left: String(config.margin_left),
        margin_right: String(config.margin_right),
        gutter_horizontal: String(config.gutter_horizontal),
        gutter_vertical: String(config.gutter_vertical),
      });
      const applyResponse = await fetch(
        `${API_BASE}/vision/calibrate-grid?${params.toString()}`,
        { method: "POST" },
      );
      if (!applyResponse.ok) {
        throw new Error(`Calibration failed (${applyResponse.status})`);
      }
      setAutoGridStatus("applied");
      setAutoGridMessage(
        `Applied ${config.columns}x${config.rows}x${config.sides} grid (${suggestion.total_spaces} spaces).`,
      );
      await load();
    } catch (error) {
      const message = error instanceof Error ? error.message : "Unknown error";
      setAutoGridStatus("error");
      setAutoGridMessage(message);
    }
  };

  return (
    <main className="page">
      <header className="topbar">
        <div>
          <h1>Parking Operations Console</h1>
          <p>Live detection, occupancy, tracking, and analytics</p>
        </div>
        <span className="status">System Online</span>
      </header>

      {isUncalibrated && (
        <section className="uncalibratedBanner">
          <div>
            <h3>Uncalibrated lot: detection-only mode</h3>
            <p>
              The system is running YOLO detections but has no slot polygons. Use auto-calibration
              to generate a grid layout, then refine it for full occupancy analytics.
            </p>
            {autoGridMessage && <p className="bannerNote">{autoGridMessage}</p>}
          </div>
          <div className="bannerActions">
            <button
              className="bannerButton primary"
              onClick={handleAutoGrid}
              disabled={autoGridStatus === "loading"}
            >
              {autoGridStatus === "loading" ? "Calibrating..." : "Auto-Calibrate Grid"}
            </button>
            {autoGridSuggestion && autoGridStatus !== "loading" && (
              <span className="bannerHint">
                Suggested {autoGridSuggestion.suggested.columns}x{autoGridSuggestion.suggested.rows}x{autoGridSuggestion.suggested.sides}
              </span>
            )}
          </div>
        </section>
      )}

      <section className="kpis">
        <article><span>Utilization</span><b>{(utilization.utilization_rate * 100).toFixed(1)}%</b></article>
        <article><span>Occupied</span><b>{utilization.occupied_slots}</b></article>
        <article><span>Free</span><b>{utilization.free_slots}</b></article>
        <article><span>Unknown</span><b>{utilization.unknown_slots}</b></article>
      </section>

      <div className="grid">
        <LotMap lot={lot} viewMode={viewMode} onViewMode={setViewMode} />
        <aside className="side">
          <h2>Occupancy Mix</h2>
          <ResponsiveContainer width="100%" height={260}>
            <PieChart>
              <Pie data={chartData} dataKey="value" nameKey="name" innerRadius={72} outerRadius={110}>
                {chartData.map((entry) => (
                  <Cell key={entry.name} fill={colors[entry.name] ?? "#98a2b3"} />
                ))}
              </Pie>
            </PieChart>
          </ResponsiveContainer>
          <div className="slotSummary">
            <div>
              <b>Free Now</b>
              <span>{freeSlots.slice(0, 14).map((slot) => slot.slot_id).join(", ") || "None"}</span>
            </div>
            <div>
              <b>Occupied</b>
              <span>{occupiedSlots.slice(0, 14).map((slot) => slot.slot_id).join(", ") || "None"}</span>
            </div>
          </div>
        </aside>
      </div>
    </main>
  );
}

createRoot(document.getElementById("root")!).render(<App />);
