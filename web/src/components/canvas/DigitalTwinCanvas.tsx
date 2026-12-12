import type { RefObject } from "preact";
import { useEffect, useRef, useState } from "preact/hooks";
import { api, type SpatialSnapshot, type TableStatus, type TimelinePoint } from "../../api/client";
import { fmt2, fmtTime } from "../../utils/format";

interface DigitalTwinCanvasProps {
  snapshot: SpatialSnapshot;
  showVideoBg: boolean;
  showKvkkBlur: boolean;
  showHeatmapOverlay: boolean;
  showTwinOverlay: boolean;
  heatScope: "cumulative" | "window";
  isStreaming: boolean;
  isPlaying?: boolean;
  videoRef?: RefObject<HTMLVideoElement>;
  timeline?: TimelinePoint[];
  activeIdx?: number;
  activePoint?: TimelinePoint | null;
  onVideoTimeUpdate?: (sec: number) => void;
  onVideoPlayState?: (playing: boolean) => void;
  onCleanTable?: (tableId: string) => void;
}

/**
 * Unified Synchronized Media Stage:
 * Renders the playing MP4 video (or Live MJPEG / KVKK snapshot / clean floorplan grid)
 * with pixel-aligned live Canvas2D Heatmap and SVG Zone/Person (Digital Twin) overlays on top.
 */
export function DigitalTwinCanvas({
  snapshot,
  showVideoBg,
  showKvkkBlur,
  showHeatmapOverlay,
  showTwinOverlay,
  heatScope,
  isStreaming,
  isPlaying = false,
  videoRef,
  timeline = [],
  activeIdx = 0,
  activePoint,
  onVideoTimeUpdate,
  onVideoPlayState,
  onCleanTable,
}: DigitalTwinCanvasProps) {
  const bust = encodeURIComponent(snapshot.updated_at);
  const heatCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const [liveHeadBoxes, setLiveHeadBoxes] = useState<[number, number, number, number][] | null>(null);

  // On-demand real-time KVKK head tracking during playback of long sparse-sampled videos (< 0.8 FPS)
  useEffect(() => {
    const isLongSparseVideo =
      showVideoBg &&
      showKvkkBlur &&
      !isStreaming &&
      Boolean(snapshot.video_url) &&
      !snapshot.video_url?.includes("annotated_") &&
      snapshot.effective_fps < 0.8;

    if (!isLongSparseVideo || !isPlaying) {
      setLiveHeadBoxes(null);
      return;
    }

    const canvas = document.createElement("canvas");
    canvas.width = 384;
    canvas.height = 216;
    const ctx = canvas.getContext("2d");
    let busy = false;
    let disposed = false;

    const tick = () => {
      if (busy || disposed || !ctx) return;
      const vid = videoRef?.current;
      if (!vid || vid.paused || vid.readyState < 2) return;
      busy = true;
      ctx.drawImage(vid, 0, 0, canvas.width, canvas.height);
      canvas.toBlob(
        (blob) => {
          if (!blob || disposed) {
            busy = false;
            return;
          }
          api
            .detectKvkkHeads(blob)
            .then((boxes) => {
              if (!disposed) setLiveHeadBoxes(boxes);
            })
            .catch(() => {})
            .finally(() => {
              busy = false;
            });
        },
        "image/jpeg",
        0.68
      );
    };

    tick();
    const timer = window.setInterval(tick, 420);
    return () => {
      disposed = true;
      window.clearInterval(timer);
    };
  }, [showVideoBg, showKvkkBlur, isStreaming, isPlaying, snapshot.camera_id, snapshot.video_url, snapshot.effective_fps]);

  const hasDynamicFootpoints = timeline.some(
    (pt) => pt.footpoints && pt.footpoints.length > 0
  );

  // Draw timeline-synchronized live radial heatmap directly over the video frame
  useEffect(() => {
    const canvas = heatCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const W = canvas.width;
    const H = canvas.height;
    ctx.clearRect(0, 0, W, H);

    if (!showHeatmapOverlay || !hasDynamicFootpoints) return;

    const endIdx = Math.min(Math.max(0, activeIdx), Math.max(0, timeline.length - 1));
    const startIdx = heatScope === "cumulative" ? 0 : Math.max(0, endIdx - 5);

    const mask = document.createElement("canvas");
    mask.width = W;
    mask.height = H;
    const mctx = mask.getContext("2d");
    if (!mctx) return;

    const radius = Math.max(20, Math.round(W * 0.052));
    let totalPts = 0;
    for (let i = startIdx; i <= endIdx; i++) {
      totalPts += (timeline[i]?.footpoints || []).length;
    }
    const alphaPerPt =
      heatScope === "window"
        ? 0.34
        : Math.max(0.06, Math.min(0.28, 3.2 / Math.max(12, totalPts)));

    for (let i = startIdx; i <= endIdx; i++) {
      const pts = timeline[i]?.footpoints || [];
      for (const [nx, ny] of pts) {
        const px = nx * W;
        const py = ny * H;
        const grad = mctx.createRadialGradient(px, py, 2, px, py, radius);
        grad.addColorStop(0, `rgba(0, 0, 0, ${alphaPerPt})`);
        grad.addColorStop(0.55, `rgba(0, 0, 0, ${alphaPerPt * 0.45})`);
        grad.addColorStop(1, "rgba(0, 0, 0, 0)");
        mctx.fillStyle = grad;
        mctx.beginPath();
        mctx.arc(px, py, radius, 0, Math.PI * 2);
        mctx.fill();
      }
    }

    const img = mctx.getImageData(0, 0, W, H);
    const d = img.data;
    for (let i = 0; i < d.length; i += 4) {
      const a = d[i + 3] / 255;
      if (a < 0.04) {
        d[i + 3] = 0;
        continue;
      }
      const v = Math.min(1, a * 1.35);
      let r = 0;
      let g = 0;
      let b = 0;
      if (v < 0.25) {
        const t = v / 0.25;
        r = 16;
        g = Math.round(90 + t * 140);
        b = 255;
      } else if (v < 0.55) {
        const t = (v - 0.25) / 0.3;
        r = Math.round(16 + t * 230);
        g = 235;
        b = Math.round(255 - t * 225);
      } else if (v < 0.8) {
        const t = (v - 0.55) / 0.25;
        r = 250;
        g = Math.round(235 - t * 140);
        b = 24;
      } else {
        const t = (v - 0.8) / 0.2;
        r = 255;
        g = Math.round(95 - t * 75);
        b = Math.round(24 + t * 16);
      }
      d[i] = r;
      d[i + 1] = g;
      d[i + 2] = b;
      d[i + 3] = Math.round(Math.min(185, 55 + v * 130));
    }
    ctx.putImageData(img, 0, 0);
  }, [showHeatmapOverlay, timeline, activeIdx, heatScope, hasDynamicFootpoints]);

  const W = 640;
  const H = 360;
  const tableMap = new Map((snapshot.cafe?.tables || []).map((t) => [t.table_id, t]));
  const dq = snapshot.market?.dynamic_queue;
  const activeFootpoints = activePoint?.footpoints || [];
  const activeChains =
    activePoint?.queue_chains !== undefined
      ? activePoint.queue_chains
      : dq?.active_chains_norm || [];

  return (
    <div
      style={{
        borderRadius: "10px",
        overflow: "hidden",
        border: "1px solid var(--border-subtle)",
        background: showVideoBg ? "#0F172A" : "#FAFBFD",
        display: "flex",
        justifyContent: "center",
        alignItems: "center",
      }}
    >
      {/* Strict 16:9 stage so Video, Heatmap Canvas, and Zone/Person SVG align pixel-for-pixel */}
      <div
        style={{
          position: "relative",
          width: "100%",
          maxWidth: "560px",
          aspectRatio: "16 / 9",
          overflow: "hidden",
        }}
      >
        {/* Layer 1: Base Video / Live MJPEG / KVKK Snapshot (or subtle floorplan grid when video bg is off) */}
        {showVideoBg ? (
          isStreaming ? (
            <img
              src={`/api/v1/live/stream/${encodeURIComponent(snapshot.camera_id)}`}
              alt="Canlı Akış"
              style={{
                position: "absolute",
                inset: 0,
                width: "100%",
                height: "100%",
                objectFit: "fill",
              }}
            />
          ) : snapshot.video_url ? (
            <video
              ref={videoRef}
              src={snapshot.video_url}
              muted
              playsInline
              onTimeUpdate={(e) =>
                onVideoTimeUpdate?.((e.currentTarget as HTMLVideoElement).currentTime)
              }
              onPlay={() => onVideoPlayState?.(true)}
              onPause={() => onVideoPlayState?.(false)}
              onEnded={() => onVideoPlayState?.(false)}
              style={{
                position: "absolute",
                inset: 0,
                width: "100%",
                height: "100%",
                objectFit: "fill",
              }}
            />
          ) : (
            <img
              src={`${snapshot.snapshot_url}?t=${bust}`}
              alt="KVKK Anonimleştirilmiş Kare"
              style={{
                position: "absolute",
                inset: 0,
                width: "100%",
                height: "100%",
                objectFit: "fill",
              }}
            />
          )
        ) : null}

        {/* Layer 1.5: Live KVKK 6698 Head Blur Mask (skipped when video is already OpenCV-anonymized annotated_*.mp4) */}
        {showVideoBg && showKvkkBlur && !(snapshot.video_url && snapshot.video_url.includes("annotated_")) && (
          <div
            style={{
              position: "absolute",
              inset: 0,
              pointerEvents: "none",
              overflow: "hidden",
            }}
          >
            {(liveHeadBoxes && liveHeadBoxes.length > 0
              ? liveHeadBoxes
              : activePoint?.head_boxes && activePoint.head_boxes.length > 0
              ? activePoint.head_boxes
              : activeFootpoints.map(
                  ([fx, fy]): [number, number, number, number] => [
                    Math.max(0, fx - 0.022),
                    Math.max(0, fy - 0.24),
                    Math.min(1, fx + 0.022),
                    Math.max(0.05, fy - 0.16),
                  ]
                )
            ).map(([x1, y1, x2, y2], idx) => {
              const rawW = (x2 - x1) * 100;
              const rawH = (y2 - y1) * 100;
              const clampedW = Math.min(8.5, Math.max(2.4, rawW));
              const clampedH = Math.min(11.5, Math.max(3.8, rawH));
              const cxPct = ((x1 + x2) * 50);
              const leftPct = Math.max(0, Math.min(100 - clampedW, cxPct - clampedW / 2));
              const topPct = Math.max(0, Math.min(100 - clampedH, y1 * 100));
              return (
                <div
                  key={`kvkk-${idx}`}
                  style={{
                    position: "absolute",
                    left: `${leftPct.toFixed(2)}%`,
                    top: `${topPct.toFixed(2)}%`,
                    width: `${clampedW.toFixed(2)}%`,
                    height: `${clampedH.toFixed(2)}%`,
                    borderRadius: "50%",
                    backdropFilter: "blur(8px)",
                    WebkitBackdropFilter: "blur(8px)",
                    background: "rgba(15, 23, 42, 0.10)",
                  }}
                />
              );
            })}
          </div>
        )}

        {/* Layer 2: Live Canvas2D Thermal Heatmap Overlay (or static PNG fallback for old snapshots) */}
        {showHeatmapOverlay && !hasDynamicFootpoints && (
          <img
            src={`${snapshot.heatmap_url}?t=${bust}`}
            alt="Yoğunluk Isı Haritası"
            style={{
              position: "absolute",
              inset: 0,
              width: "100%",
              height: "100%",
              objectFit: "fill",
              opacity: showVideoBg ? 0.62 : 1,
              pointerEvents: "none",
            }}
          />
        )}
        <canvas
          ref={heatCanvasRef}
          width={W}
          height={H}
          style={{
            position: "absolute",
            inset: 0,
            width: "100%",
            height: "100%",
            pointerEvents: "none",
            display: showHeatmapOverlay && hasDynamicFootpoints ? "block" : "none",
          }}
        />

        {/* Layer 3: Transparent SVG Zone & Person Overlay (Digital Twin) directly over the video */}
        {(showTwinOverlay || !showVideoBg) && (
          <svg
            viewBox={`0 0 ${W} ${H}`}
            style={{
              position: "absolute",
              inset: 0,
              width: "100%",
              height: "100%",
              pointerEvents: "none",
            }}
            preserveAspectRatio="none"
          >
            {!showVideoBg && (
              <>
                <defs>
                  <pattern
                    id="floor-grid-v2"
                    width="28"
                    height="28"
                    patternUnits="userSpaceOnUse"
                  >
                    <path d="M 28 0 L 0 0 0 28" fill="none" stroke="#EEF0F5" stroke-width="1" />
                  </pattern>
                </defs>
                <rect width={W} height={H} fill="url(#floor-grid-v2)" />
              </>
            )}

            {showTwinOverlay &&
              snapshot.regions.map((r) => {
                const pts = r.polygon
                  .map(([x, y]) => `${(x * W).toFixed(1)},${(y * H).toFixed(1)}`)
                  .join(" ");
                const cx =
                  (r.polygon.reduce((acc, p) => acc + p[0], 0) /
                    Math.max(1, r.polygon.length)) *
                  W;
                const cy =
                  (r.polygon.reduce((acc, p) => acc + p[1], 0) /
                    Math.max(1, r.polygon.length)) *
                  H;
                const tbl = tableMap.get(r.id);
                const ptCount = activePoint?.region_counts?.[r.id];
                const liveCount = ptCount !== undefined ? ptCount : r.current_occupancy;
                const liveStatus: TableStatus | undefined =
                  activePoint?.table_states?.[r.id] ?? tbl?.status;

                let fill = showVideoBg
                  ? "rgba(75, 88, 130, 0.16)"
                  : "rgba(75, 88, 130, 0.09)";
                let stroke = r.color_hex || "#4B5882";
                let statusLabel = `${fmt2(liveCount)} kişi`;

                if (r.kind === "exclusion") {
                  fill = "rgba(139, 92, 246, 0.14)";
                  stroke = "#A78BFA";
                  statusLabel = "Personel";
                } else if (tbl || liveStatus) {
                  if (liveCount > 0) {
                    fill = "rgba(75, 88, 130, 0.22)";
                    stroke = "#60A5FA";
                    statusLabel = `DOLU (${fmt2(liveCount)})`;
                  } else if (liveStatus === "needs_cleaning") {
                    fill = "rgba(217, 119, 6, 0.24)";
                    stroke = "#F59E0B";
                    statusLabel = "TEMİZLENMELİ";
                  } else {
                    fill = "rgba(16, 185, 129, 0.16)";
                    stroke = "#34D399";
                    statusLabel = "MÜSAİT";
                  }
                }

                return (
                  <g
                    key={r.id}
                    style={{
                      pointerEvents: tbl?.status === "needs_cleaning" ? "auto" : "none",
                      cursor: tbl?.status === "needs_cleaning" ? "pointer" : "default",
                    }}
                    onClick={() => {
                      if (tbl?.status === "needs_cleaning" && onCleanTable) {
                        onCleanTable(r.id);
                      }
                    }}
                  >
                    <polygon
                      points={pts}
                      fill={fill}
                      stroke={stroke}
                      stroke-width="1.8"
                      stroke-dasharray={r.kind === "exclusion" ? "5 3" : undefined}
                    />
                    <rect
                      x={cx - 60}
                      y={cy - 16}
                      width="120"
                      height="32"
                      rx="6"
                      fill={showVideoBg ? "rgba(15, 23, 42, 0.78)" : "rgba(255, 255, 255, 0.94)"}
                      stroke={stroke}
                      stroke-width="1.1"
                    />
                    <text
                      x={cx}
                      y={cy - 2}
                      text-anchor="middle"
                      font-size="9.5"
                      font-weight="700"
                      fill={showVideoBg ? "#F8FAFC" : "#111827"}
                    >
                      {r.name}
                    </text>
                    <text
                      x={cx}
                      y={cy + 10}
                      text-anchor="middle"
                      font-size="8.5"
                      font-weight="600"
                      fill={stroke}
                    >
                      {statusLabel}
                    </text>
                  </g>
                );
              })}

            {/* Live detected person footpoints for the active timestamp */}
            {showTwinOverlay &&
              activeFootpoints.map(([nx, ny], idx) => (
                <g key={`fp-${idx}`}>
                  <circle cx={nx * W} cy={ny * H} r="10" fill="rgba(56, 189, 248, 0.28)" />
                  <circle
                    cx={nx * W}
                    cy={ny * H}
                    r="4.5"
                    fill="#38BDF8"
                    stroke="#FFFFFF"
                    stroke-width="1.6"
                  />
                </g>
              ))}

            {/* Checkout anchor & dynamic queue chains */}
            {showTwinOverlay && dq?.checkout_anchor && (
              <g>
                <circle
                  cx={dq.checkout_anchor[0] * W}
                  cy={dq.checkout_anchor[1] * H}
                  r="8"
                  fill="#4B5882"
                  stroke="#FFFFFF"
                  stroke-width="2"
                />
                <text
                  x={dq.checkout_anchor[0] * W}
                  y={dq.checkout_anchor[1] * H - 11}
                  text-anchor="middle"
                  font-size="9"
                  font-weight="700"
                  fill={showVideoBg ? "#FFFFFF" : "#4B5882"}
                >
                  KASA
                </text>
              </g>
            )}
            {showTwinOverlay &&
              activeChains.map((chain, ci) => (
                <g key={ci}>
                  <polyline
                    points={chain.map(([x, y]) => `${x * W},${y * H}`).join(" ")}
                    fill="none"
                    stroke="#F59E0B"
                    stroke-width="2.4"
                    stroke-dasharray="5 4"
                  />
                  {chain.slice(1).map(([x, y], pi) => (
                    <circle
                      key={pi}
                      cx={x * W}
                      cy={y * H}
                      r="5.5"
                      fill="#FFFBEB"
                      stroke="#F59E0B"
                      stroke-width="1.8"
                    />
                  ))}
                </g>
              ))}
          </svg>
        )}

        {/* Compact floating HUD pill at bottom-left */}
        {activePoint && (
          <div
            style={{
              position: "absolute",
              bottom: "8px",
              left: "8px",
              background: "rgba(15, 23, 42, 0.80)",
              color: "#FFFFFF",
              padding: "4px 10px",
              borderRadius: "7px",
              fontSize: "11px",
              fontWeight: 600,
              backdropFilter: "blur(4px)",
              pointerEvents: "none",
            }}
          >
            {fmtTime(activePoint.sec)} · {fmt2(activePoint.total_people)} kişi
          </div>
        )}
      </div>
    </div>
  );
}
