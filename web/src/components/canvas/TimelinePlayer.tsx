import type { BusinessProfile, TimelinePoint } from "../../api/client";
import { fmt2, fmtTime } from "../../utils/format";

interface TimelinePlayerProps {
  timeline: TimelinePoint[];
  profile: BusinessProfile;
  activeIdx: number;
  isPlaying: boolean;
  onTogglePlay: () => void;
  onSeekIndex: (idx: number) => void;
}

/** Interactive Synchronized Timeline Scrubber plotting CV outputs directly on the playback axis. */
export function TimelinePlayer({
  timeline,
  profile,
  activeIdx,
  isPlaying,
  onTogglePlay,
  onSeekIndex,
}: TimelinePlayerProps) {
  const pts: TimelinePoint[] =
    timeline.length > 0
      ? timeline
      : [{ sec: 0, label: "00:00", total_people: 0, queue_len: 0, tables_occupied: 0, door_entries: 0 }];

  const safeIdx = Math.min(Math.max(0, activeIdx), pts.length - 1);
  const current = pts[safeIdx];
  const lastSec = pts[pts.length - 1]?.sec ?? 0;
  const midSec = lastSec * 0.5;
  const q1Sec = lastSec * 0.25;
  const q3Sec = lastSec * 0.75;

  const w = 600;
  const h = 72;
  const padY = 10;
  const maxVal = Math.max(
    2,
    ...pts.map((p) =>
      Math.max(p.total_people, p.queue_len, p.tables_occupied ?? 0)
    )
  );

  const xOf = (i: number) => (pts.length <= 1 ? 0 : (i / (pts.length - 1)) * w);
  const yOf = (v: number) => h - padY - (v / maxVal) * (h - padY * 2);

  const peoplePath = pts
    .map((p, i) => `${i === 0 ? "M" : "L"} ${xOf(i).toFixed(1)} ${yOf(p.total_people).toFixed(1)}`)
    .join(" ");
  const peopleArea =
    pts.length > 1 ? `${peoplePath} L ${w} ${h} L 0 ${h} Z` : `M 0 ${h} L ${w} ${h} Z`;

  const secondaryPath = pts
    .map((p, i) => {
      const sv = profile === "cafe" ? p.tables_occupied ?? 0 : p.queue_len;
      return `${i === 0 ? "M" : "L"} ${xOf(i).toFixed(1)} ${yOf(sv).toFixed(1)}`;
    })
    .join(" ");

  const cursorX = xOf(safeIdx);
  const cursorY = yOf(current.total_people);
  const cursorPct = pts.length <= 1 ? 0 : (safeIdx / (pts.length - 1)) * 100;

  function seekFromClientX(el: Element, clientX: number) {
    const rect = el.getBoundingClientRect();
    const ratio = Math.min(1, Math.max(0, (clientX - rect.left) / Math.max(1, rect.width)));
    const nextIdx = Math.round(ratio * (pts.length - 1));
    onSeekIndex(nextIdx);
  }

  return (
    <div
      style={{
        background: "var(--bg-subtle)",
        border: "1px solid var(--border-subtle)",
        borderRadius: "11px",
        padding: "10px 12px",
        display: "flex",
        flexDirection: "column",
        gap: "8px",
      }}
    >
      {/* Top Control Row: Play/Pause + Timecode + Live CV Values on Timeline */}
      <div
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: "8px",
          flexWrap: "wrap",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
          <button
            type="button"
            class="btn btn-sm btn-primary"
            style={{ width: "32px", padding: 0 }}
            onClick={onTogglePlay}
            title={isPlaying ? "Duraklat" : "Oynat"}
          >
            {isPlaying ? "⏸" : "▶"}
          </button>
          <span class="mono-code" style={{ fontSize: "11.5px", fontWeight: 700, color: "#111827" }}>
            {fmtTime(current.sec)} / {fmtTime(lastSec)}
          </span>
        </div>

        {/* Synchronized CV Values for Current Scrubbed Timestamp */}
        <div style={{ display: "flex", alignItems: "center", gap: "6px", flexWrap: "wrap" }}>
          <span class="status-pill indigo">Kişi: {fmt2(current.total_people)}</span>
          {profile === "cafe" ? (
            <span class="status-pill emerald">
              Dolu Alan: {fmt2(current.tables_occupied ?? 0)}
            </span>
          ) : (
            <span class={`status-pill ${current.queue_len >= 4 ? "coral" : "amber"}`}>
              Kuyruk: {fmt2(current.queue_len)}
            </span>
          )}
          <span class="tag-chip">Kapı Giriş: {fmt2(current.door_entries ?? 0)}</span>
        </div>
      </div>

      {/* Interactive Scrubbable SVG Timeline Chart (strict 100% width alignment with range slider) */}
      <div
        style={{
          position: "relative",
          background: "#FFFFFF",
          border: "1px solid var(--border-subtle)",
          borderRadius: "8px",
          padding: "4px 0 0",
          overflow: "hidden",
        }}
      >
        <div
          style={{
            position: "absolute",
            top: "4px",
            left: "8px",
            fontSize: "9.5px",
            fontWeight: 600,
            color: "var(--text-faint)",
            pointerEvents: "none",
          }}
        >
          Maks: {fmt2(maxVal)}
        </div>

        <svg
          viewBox={`0 0 ${w} ${h}`}
          preserveAspectRatio="none"
          style={{ width: "100%", height: "68px", cursor: "pointer", display: "block" }}
          onClick={(e) => seekFromClientX(e.currentTarget, e.clientX)}
        >
          <defs>
            <linearGradient id="tl-people-grad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color="#4B5882" stop-opacity="0.22" />
              <stop offset="100%" stop-color="#4B5882" stop-opacity="0.02" />
            </linearGradient>
          </defs>

          {/* Horizontal reference guides */}
          <line x1="0" y1={h / 2} x2={w} y2={h / 2} stroke="#F1F5F9" stroke-dasharray="3 3" />

          {/* Total People Area & Curve */}
          <path d={peopleArea} fill="url(#tl-people-grad)" />
          <path
            d={peoplePath}
            fill="none"
            stroke="#4B5882"
            stroke-width="2"
            vector-effect="non-scaling-stroke"
          />

          {/* Secondary Metric Curve (Occupied Tables or Queue Length) */}
          <path
            d={secondaryPath}
            fill="none"
            stroke={profile === "cafe" ? "#10B981" : "#D97706"}
            stroke-width="1.6"
            stroke-dasharray="4 3"
            vector-effect="non-scaling-stroke"
          />

          {/* Vertical Playhead Scrubber */}
          <line
            x1={cursorX}
            y1="0"
            x2={cursorX}
            y2={h}
            stroke="#111827"
            stroke-width="1.5"
            vector-effect="non-scaling-stroke"
          />
        </svg>

        {/* HTML Playhead Dot (never stretches horizontally under preserveAspectRatio="none") */}
        <div
          style={{
            position: "absolute",
            left: `calc(${cursorPct}% - 5px)`,
            top: `${(cursorY / h) * 68}px`,
            width: "10px",
            height: "10px",
            borderRadius: "50%",
            background: "#FFFFFF",
            border: "2.5px solid #4B5882",
            pointerEvents: "none",
            boxShadow: "0 1px 3px rgba(15,23,42,0.22)",
          }}
        />
      </div>

      {/* Pixel-Aligned Native Range Scrubber */}
      <input
        type="range"
        min={0}
        max={Math.max(0, pts.length - 1)}
        value={safeIdx}
        onInput={(e) => onSeekIndex(Number((e.target as HTMLInputElement).value))}
        style={{
          width: "100%",
          accentColor: "#4B5882",
          margin: "0",
          height: "14px",
          cursor: "pointer",
        }}
      />

      {/* Time Ticks + Legend */}
      <div
        class="mono-code"
        style={{
          display: "flex",
          justifyContent: "space-between",
          fontSize: "10px",
          color: "var(--text-faint)",
          marginTop: "-4px",
        }}
      >
        <span>{fmtTime(0)}</span>
        <span>{fmtTime(q1Sec)}</span>
        <span>{fmtTime(midSec)}</span>
        <span>{fmtTime(q3Sec)}</span>
        <span>{fmtTime(lastSec)}</span>
      </div>

      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          fontSize: "10.5px",
          color: "var(--text-muted)",
          flexWrap: "wrap",
          gap: "6px",
        }}
      >
        <div style={{ display: "flex", gap: "12px" }}>
          <span>
            <strong style={{ color: "#4B5882" }}>━</strong> Anlık Kişi
          </span>
          <span>
            <strong style={{ color: profile === "cafe" ? "#10B981" : "#D97706" }}>┄</strong>{" "}
            {profile === "cafe" ? "Dolu Alan" : "Kasa Kuyruğu"}
          </span>
        </div>
        <span>Grafiğe tıklayarak veya çubuğu sürükleyerek kayıtta gezinebilirsiniz</span>
      </div>
    </div>
  );
}
