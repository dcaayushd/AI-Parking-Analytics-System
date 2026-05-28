import React, { useEffect, useMemo, useRef, useState } from "react";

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
type Lot = {
  width: number;
  height: number;
  reference_image_uri?: string | null;
  slots: Slot[];
};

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

interface EnhancedCameraFeedProps {
  lot: Lot;
  cameraId?: string;
}

export const EnhancedCameraFeedView: React.FC<EnhancedCameraFeedProps> = ({
  lot,
  cameraId = "pklot-pucpr-camera",
}) => {
  const dataVersion = useMemo(() => {
    const layoutVersion = lot.slots[0]?.layout_version ?? "layout";
    const latestObserved = lot.slots.reduce((latest, slot) => {
      if (!slot.observed_at) return latest;
      return slot.observed_at > latest ? slot.observed_at : latest;
    }, "");
    return encodeURIComponent(`${layoutVersion}-${latestObserved}-${lot.slots.length}`);
  }, [lot.slots]);
  const baseReferenceImageUrl = lot.reference_image_uri ?? "";
  const referenceImageUrl = baseReferenceImageUrl
    ? `${baseReferenceImageUrl}?v=${dataVersion}`
    : "";
  const [feedMode, setFeedMode] = useState<"annotated" | "calibration">("annotated");
  const feedUrl = referenceImageUrl;
  const isVideo = /\.mp4($|\?)/i.test(feedUrl);
  const isCalibrationImage = feedMode === "calibration";
  const viewBoxWidth = Math.max(lot.width || 0, 1);
  const viewBoxHeight = Math.max(lot.height || 0, 1);
  const svgRef = useRef<SVGSVGElement>(null);
  const [hoveredSlot, setHoveredSlot] = useState<string | null>(null);
  const [gridInfo, setGridInfo] = useState<{ rows: number; cols: number }>(
    { rows: 0, cols: 0 }
  );

  // Analyze grid structure from slots
  useEffect(() => {
    if (lot.slots.length === 0) return;

    // Extract unique x and y coordinates to determine grid structure
    const xs = new Set<number>();
    const ys = new Set<number>();

    lot.slots.forEach((slot) => {
      const slotX = Math.min(...slot.polygon.points.map((point) => point.x));
      const slotY = Math.min(...slot.polygon.points.map((point) => point.y));
      xs.add(Math.round(slotX / 10) * 10);
      ys.add(Math.round(slotY / 10) * 10);
    });

    setGridInfo({ rows: ys.size, cols: xs.size });
  }, [lot.slots]);

  // Get slot statistics
  const stats = useMemo(() => {
    const occupied = lot.slots.filter((s) => s.state === "occupied").length;
    const free = lot.slots.filter((s) => s.state === "free").length;
    const unknown = lot.slots.filter((s) => s.state === "unknown").length;
    const blocked = lot.slots.filter((s) => s.state === "blocked").length;

    const avgConfidence =
      lot.slots.length === 0
        ? 0
        : lot.slots.reduce((sum, s) => sum + s.confidence, 0) / lot.slots.length;

    return { occupied, free, unknown, blocked, avgConfidence, total: lot.slots.length };
  }, [lot.slots]);

  const slotBounds = (slot: Slot) => {
    const xs = slot.polygon.points.map((point) => point.x);
    const ys = slot.polygon.points.map((point) => point.y);
    const x = Math.min(...xs);
    const y = Math.min(...ys);
    const width = Math.max(...xs) - x;
    const height = Math.max(...ys) - y;
    return { x, y, width, height };
  };

  const renderSlotLabel = (slot: Slot, centerX: number, centerY: number) => {
    if (isCalibrationImage) {
      return null;
    }
    const { width, height } = slotBounds(slot);
    const stateFontSize = Math.max(8, Math.min(12, Math.min(width * 0.16, height * 0.28)));
    return (
      <g className="slotStatusLabel">
        <text
          x={centerX}
          y={centerY}
          textAnchor="middle"
          dominantBaseline="middle"
          fontSize={stateFontSize}
          fontWeight="850"
          fill={colors[slot.state]}
          stroke="#ffffff"
          strokeWidth="3"
          paintOrder="stroke"
        >
          {slot.state === "unknown"
            ? "UNK"
            : slot.state === "occupied"
              ? "OCC"
              : labels[slot.state] ?? slot.state.toUpperCase()}
        </text>
      </g>
    );
  };

  // Render enhanced SVG overlay
  const renderEnhancedOverlay = () => {
    return lot.slots.map((slot) => {
      const isHovered = hoveredSlot === slot.slot_id;
      const points = slot.polygon.points.map((p) => `${p.x},${p.y}`).join(" ");

      // Calculate center
      const centerX =
        slot.polygon.points.reduce((sum, p) => sum + p.x, 0) /
        slot.polygon.points.length;
      const centerY =
        slot.polygon.points.reduce((sum, p) => sum + p.y, 0) /
        slot.polygon.points.length;

      const overlayColor = isCalibrationImage ? "#2563eb" : colors[slot.state];
      const baseOpacity = isCalibrationImage
        ? 0.02
        : slot.state === "occupied"
          ? 0.06
          : slot.state === "free"
            ? 0.12
            : 0.16;
      const strokeWidth = isHovered ? "3.5" : "2";

      return (
        <g
          key={slot.slot_id}
          opacity={isHovered ? 1 : 0.8}
          onMouseEnter={() => setHoveredSlot(slot.slot_id)}
          onMouseLeave={() => setHoveredSlot(null)}
          style={{ cursor: "pointer" }}
        >
          {/* Main polygon */}
          <polygon
            points={points}
            fill={overlayColor}
            fillOpacity={baseOpacity}
            stroke={overlayColor}
            strokeWidth={strokeWidth}
            strokeLinecap="round"
            strokeLinejoin="round"
            vectorEffect="non-scaling-stroke"
            style={{ transition: "all 0.2s" }}
          />

          {/* Hover effect - larger outline */}
          {isHovered && (
            <polygon
              points={points}
              fill="none"
              stroke={overlayColor}
              strokeWidth="4"
              vectorEffect="non-scaling-stroke"
              opacity="0.5"
            />
          )}

          {renderSlotLabel(slot, centerX, centerY)}

          {isHovered && (
            <>
              <text
                x={centerX}
                y={centerY - 14}
                textAnchor="middle"
                dominantBaseline="middle"
                fontSize="16"
                fontWeight="800"
                fill={overlayColor}
                className="slotHoverLabel"
              >
                {slot.slot_id}
              </text>
              {!isCalibrationImage && (
                <text
                  x={centerX}
                  y={centerY + 14}
                  textAnchor="middle"
                  dominantBaseline="middle"
                  fontSize="12"
                  fill={overlayColor}
                  className="slotHoverLabel"
                >
                  {labels[slot.state]} | {Math.round(slot.confidence * 100)}%
                </text>
              )}
            </>
          )}
        </g>
      );
    });
  };

  return (
    <div className="enhancedCameraFeed">
      {/* Camera Feed Container */}
      <div className="enhancedFeedFrame" style={{ aspectRatio: `${viewBoxWidth} / ${viewBoxHeight}` }}>
        {!feedUrl ? (
          <div className="feedPlaceholder">No reference image configured for {cameraId}</div>
        ) : isVideo ? (
          <video
            src={feedUrl}
            poster={referenceImageUrl}
            muted
            autoPlay
            loop
            playsInline
            controls
          />
        ) : (
          <img
            src={feedUrl}
            alt={`${cameraId} parking lot feed`}
          />
        )}

        {feedUrl && (
          <svg
            ref={svgRef}
            style={{
              position: "absolute",
              top: 0,
              left: 0,
              width: "100%",
              height: "100%",
              cursor: "crosshair",
            }}
            viewBox={`0 0 ${viewBoxWidth} ${viewBoxHeight}`}
            preserveAspectRatio="xMidYMid meet"
          >
            <defs>
              <pattern id="grid" width="100" height="100" patternUnits="userSpaceOnUse">
                <path
                  d="M 100 0 L 0 0 0 100"
                  fill="none"
                  stroke="rgba(128,128,128,0.1)"
                  strokeWidth="0.5"
                />
              </pattern>
            </defs>

            {renderEnhancedOverlay()}
          </svg>
        )}
      </div>

      {/* Statistics Panel */}
      <div className="statsPanel">
        <div className="statItem">
          <div className="statLabel">Total</div>
          <div className="statValue">{stats.total}</div>
        </div>
        <div className="statItem occupied">
          <div className="statLabel">Occupied</div>
          <div className="statValue">{stats.occupied}</div>
        </div>
        <div className="statItem free">
          <div className="statLabel">Free</div>
          <div className="statValue">{stats.free}</div>
        </div>
        <div className="statItem unknown">
          <div className="statLabel">Unknown</div>
          <div className="statValue">{stats.unknown}</div>
        </div>
        <div className="statItem">
          <div className="statLabel">Confidence</div>
          <div className="statValue">
            {Math.round(stats.avgConfidence * 100)}%
          </div>
        </div>
      </div>

      {/* Grid Info */}
      <div className="gridInfoPanel">
        <span>
          Calibrated spaces: {lot.slots.length} | Columns: {gridInfo.cols} | Rows: {gridInfo.rows}
        </span>
      </div>

      {/* Controls */}
      <div className="feedControls">
        <button
          onClick={() => setFeedMode("annotated")}
          className={feedMode === "annotated" ? "active" : ""}
        >
          Detected Spaces
        </button>
        <button
          onClick={() => setFeedMode("calibration")}
          className={feedMode === "calibration" ? "active" : ""}
        >
          Calibration Image
        </button>
        <button
          onClick={() => setHoveredSlot(null)}
          title="Clear selection"
        >
          Clear
        </button>
      </div>

      {/* Hovered Slot Details */}
      {hoveredSlot && (
        <div className="slotDetailsPanel">
          <div className="detailsContent">
            <strong>Space: {hoveredSlot}</strong>
            <br />
            State:{" "}
            <span
              style={{
                color: colors[
                  lot.slots.find((s) => s.slot_id === hoveredSlot)?.state ||
                    "unknown"
                ],
                fontWeight: "bold",
              }}
            >
              {
                labels[
                  lot.slots.find((s) => s.slot_id === hoveredSlot)?.state ||
                    "unknown"
                ]
              }
            </span>
            <br />
            Confidence:{" "}
            {Math.round(
              (lot.slots.find((s) => s.slot_id === hoveredSlot)?.confidence ||
                0) * 100
            )}
            %
          </div>
        </div>
      )}
    </div>
  );
};

export default EnhancedCameraFeedView;
