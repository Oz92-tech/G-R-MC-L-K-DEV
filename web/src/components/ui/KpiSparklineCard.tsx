import { useState } from "preact/hooks";
import { fmt2 } from "../../utils/format";

export interface KpiSparklineProps {
  icon: string;
  title: string;
  value: string;
  deltaText: string;
  deltaSubtext: string;
  tone: "emerald" | "coral";
  series: number[];
  labels?: string[];
}

/** Catalox-inspired KPI card: icon chip + big tabular number + trend arrow + smooth gradient area sparkline. */
export function KpiSparklineCard({
  icon,
  title,
  value,
  deltaText,
  deltaSubtext,
  tone,
  series,
  labels = ["09:00", "11:00", "13:00", "15:00", "17:00", "19:00", "21:00"],
}: KpiSparklineProps) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const pts = series.length >= 2 ? series : [2, 4, 3, 6, 5, 8, 7];
  const min = Math.min(...pts);
  const max = Math.max(...pts, min + 1);
  const w = 240;
  const h = 54;
  const padY = 7;

  const coords = pts.map((v, i) => {
    const x = (i / (pts.length - 1)) * w;
    const y = h - padY - ((v - min) / (max - min)) * (h - padY * 2);
    return { x, y, v };
  });

  // Smooth Catmull-Rom / midpoint quadratic curve
  let dLine = `M ${coords[0].x.toFixed(1)} ${coords[0].y.toFixed(1)}`;
  for (let i = 0; i < coords.length - 1; i++) {
    const curr = coords[i];
    const next = coords[i + 1];
    const cx = ((curr.x + next.x) * 0.5).toFixed(1);
    dLine += ` C ${cx} ${curr.y.toFixed(1)}, ${cx} ${next.y.toFixed(1)}, ${next.x.toFixed(1)} ${next.y.toFixed(1)}`;
  }
  const dArea = `${dLine} L ${w} ${h} L 0 ${h} Z`;

  const strokeColor = tone === "emerald" ? "#10B981" : "#E05252";
  const gradId = `spark-${title.replace(/[^a-zA-Z0-9]/g, "")}-${tone}`;
  const activePt = hoverIdx !== null ? coords[hoverIdx] : null;

  return (
    <div
      class="surface-card interactive"
      style={{ padding: "15px 16px 12px", display: "flex", flexDirection: "column", gap: "8px" }}
    >
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
        <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
          <span
            style={{
              width: "24px",
              height: "24px",
              borderRadius: "7px",
              background: "#F3F4F6",
              display: "grid",
              placeItems: "center",
              fontSize: "12px",
            }}
          >
            {icon}
          </span>
          <span style={{ fontSize: "12.5px", fontWeight: 600, color: "#374151" }}>{title}</span>
        </div>
      </div>

      <div>
        <div style={{ display: "flex", alignItems: "baseline", gap: "6px" }}>
          <span
            class="tabular-nums"
            style={{ fontSize: "24px", fontWeight: 700, color: "#111827", lineHeight: 1.15 }}
          >
            {value}
          </span>
          <span
            style={{
              fontSize: "12px",
              fontWeight: 700,
              color: tone === "emerald" ? "#059669" : "#DC2626",
            }}
          >
            {tone === "emerald" ? "↗" : "↘"}
          </span>
        </div>
        <div style={{ fontSize: "11.5px", marginTop: "3px" }}>
          <span
            style={{
              fontWeight: 600,
              color: tone === "emerald" ? "#059669" : "#DC2626",
            }}
          >
            {deltaText}
          </span>{" "}
          <span style={{ color: "#9CA3AF" }}>{deltaSubtext}</span>
        </div>
      </div>

      <div style={{ position: "relative", marginTop: "2px" }}>
        <svg
          viewBox={`0 0 ${w} ${h}`}
          preserveAspectRatio="none"
          style={{ width: "100%", height: "52px", overflow: "visible", display: "block" }}
          onMouseLeave={() => setHoverIdx(null)}
        >
          <defs>
            <linearGradient id={gradId} x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color={strokeColor} stop-opacity="0.22" />
              <stop offset="100%" stop-color={strokeColor} stop-opacity="0.0" />
            </linearGradient>
          </defs>
          <path d={dArea} fill={`url(#${gradId})`} />
          <path
            d={dLine}
            fill="none"
            stroke={strokeColor}
            stroke-width="2"
            stroke-linecap="round"
            vector-effect="non-scaling-stroke"
          />
          {coords.map((pt, idx) => (
            <rect
              key={idx}
              x={pt.x - w / pts.length / 2}
              y={0}
              width={w / pts.length}
              height={h}
              fill="transparent"
              onMouseEnter={() => setHoverIdx(idx)}
            />
          ))}
          {activePt && (
            <circle
              cx={activePt.x}
              cy={activePt.y}
              r="3.8"
              fill="#FFFFFF"
              stroke={strokeColor}
              stroke-width="2"
            />
          )}
        </svg>

        {activePt && (
          <div
            class="tabular-nums"
            style={{
              position: "absolute",
              top: "-6px",
              left: `${Math.min(82, Math.max(8, (activePt.x / w) * 100))}%`,
              transform: "translateX(-50%)",
              background: "#FFFFFF",
              border: "1px solid #E5E7EB",
              borderRadius: "6px",
              padding: "2px 7px",
              fontSize: "11px",
              fontWeight: 700,
              boxShadow: "0 2px 8px rgba(15,23,42,0.08)",
              pointerEvents: "none",
            }}
          >
            {fmt2(activePt.v)}
          </div>
        )}

        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            fontSize: "10px",
            color: "#9CA3AF",
            marginTop: "2px",
          }}
        >
          {labels.slice(0, 7).map((lb) => (
            <span key={lb}>{lb}</span>
          ))}
        </div>
      </div>
    </div>
  );
}
