"use client";

import React, { useMemo } from "react";
import { Check, Compass, Flame, Map as MapIcon, Sparkles } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import type { CafeTableMetric, NextFreeTableInfo } from "@/lib/api";

interface FloorPlanMapProps {
  tables: CafeTableMetric[];
  nextFreeTable?: NextFreeTableInfo | null;
  cleaningTableId: string | null;
  onCleanTable: (tableId: string) => void;
}

interface TableRect {
  table: CafeTableMetric;
  x: number;
  y: number;
  w: number;
  h: number;
}

const SVG_W = 800;
const SVG_H = 440;
const PAD_X = 40;
const PAD_Y = 30;
const CANVAS_W = SVG_W - PAD_X * 2; // 720
const CANVAS_H = SVG_H - PAD_Y * 2; // 380
const MIN_W = 126;
const MIN_H = 76;

function clamp(v: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, v));
}

function truncateText(text: string, maxChars: number): string {
  if (text.length <= maxChars) return text;
  return `${text.slice(0, Math.max(3, maxChars - 1))}…`;
}

function computeFallbackNextFree(tables: CafeTableMetric[]): NextFreeTableInfo | null {
  if (tables.length === 0) return null;

  const empty = tables.find((t) => t.status === "empty");
  if (empty) {
    return {
      table_id: empty.table_id,
      name: empty.name,
      status: "empty",
      eta_sec: 0,
      eta_label: empty.eta_label || "Şimdi Boş",
      reason: "Masa şu an oturuma hazır.",
    };
  }

  const cleaning = tables.find((t) => t.status === "needs_cleaning");
  if (cleaning) {
    return {
      table_id: cleaning.table_id,
      name: cleaning.name,
      status: "needs_cleaning",
      eta_sec: cleaning.eta_sec ?? 120,
      eta_label: cleaning.eta_label || "~2 dk (Temizlik)",
      reason: "Kısa temizlik sonrası hemen oturuma açılabilir.",
    };
  }

  const occupied = tables.filter((t) => t.status === "occupied");
  if (occupied.length === 0) return null;

  const sorted = [...occupied].sort((a, b) => {
    if (typeof a.eta_sec === "number" && typeof b.eta_sec === "number") {
      return a.eta_sec - b.eta_sec;
    }
    return (b.current_session_sec ?? 0) - (a.current_session_sec ?? 0);
  });
  const best = sorted[0];
  return {
    table_id: best.table_id,
    name: best.name,
    status: "occupied",
    eta_sec: best.eta_sec ?? 0,
    eta_label:
      best.eta_label ||
      (best.current_session_formatted ? `Oturum ${best.current_session_formatted}` : "Yakında"),
    reason: "Mevcut oturum süresine göre en yakın boşalması beklenen masa.",
  };
}

function computeTableRects(tables: CafeTableMetric[]): TableRect[] {
  if (tables.length === 0) return [];
  const allHavePolygons = tables.every((t) => Array.isArray(t.polygon) && t.polygon.length >= 3);

  if (!allHavePolygons) {
    const cols = Math.min(4, Math.max(1, tables.length));
    const rows = Math.ceil(tables.length / cols);
    const gapX = 20;
    const gapY = 20;
    const cardW = clamp((CANVAS_W - (cols - 1) * gapX) / cols, MIN_W, 180);
    const cardH = clamp((CANVAS_H - (rows - 1) * gapY) / rows, MIN_H, 114);
    const totalH = rows * cardH + (rows - 1) * gapY;
    const startY = PAD_Y + Math.max(0, (CANVAS_H - totalH) / 2);

    return tables.map((table, idx) => {
      const row = Math.floor(idx / cols);
      const col = idx % cols;
      const itemsInRow = row === rows - 1 ? tables.length - row * cols : cols;
      const rowW = itemsInRow * cardW + (itemsInRow - 1) * gapX;
      const startX = PAD_X + Math.max(0, (CANVAS_W - rowW) / 2);
      return {
        table,
        x: startX + col * (cardW + gapX),
        y: startY + row * (cardH + gapY),
        w: cardW,
        h: cardH,
      };
    });
  }

  const rects: TableRect[] = tables.map((table) => {
    const poly = table.polygon!;
    let minX = 1;
    let minY = 1;
    let maxX = 0;
    let maxY = 0;
    for (const [px, py] of poly) {
      const nx = clamp(px, 0, 1);
      const ny = clamp(py, 0, 1);
      if (nx < minX) minX = nx;
      if (ny < minY) minY = ny;
      if (nx > maxX) maxX = nx;
      if (ny > maxY) maxY = ny;
    }
    const w = clamp((maxX - minX) * CANVAS_W, MIN_W, 215);
    const h = clamp((maxY - minY) * CANVAS_H, MIN_H, 124);
    const cx = PAD_X + ((minX + maxX) / 2) * CANVAS_W;
    const cy = PAD_Y + ((minY + maxY) / 2) * CANVAS_H;
    return {
      table,
      x: clamp(cx - w / 2, PAD_X, PAD_X + CANVAS_W - w),
      y: clamp(cy - h / 2, PAD_Y, PAD_Y + CANVAS_H - h),
      w,
      h,
    };
  });

  // Gentle overlap nudge so polygon-derived cards stay cleanly legible
  const gap = 12;
  for (let iter = 0; iter < 14; iter++) {
    let moved = false;
    for (let i = 0; i < rects.length; i++) {
      for (let j = i + 1; j < rects.length; j++) {
        const a = rects[i];
        const b = rects[j];
        const overlapX = Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x) + gap;
        const overlapY = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y) + gap;
        if (overlapX > 0 && overlapY > 0) {
          moved = true;
          if (overlapX < overlapY) {
            const shift = overlapX / 2;
            const dir = a.x + a.w / 2 <= b.x + b.w / 2 ? -1 : 1;
            a.x = clamp(a.x + dir * shift, PAD_X, PAD_X + CANVAS_W - a.w);
            b.x = clamp(b.x - dir * shift, PAD_X, PAD_X + CANVAS_W - b.w);
          } else {
            const shift = overlapY / 2;
            const dir = a.y + a.h / 2 <= b.y + b.h / 2 ? -1 : 1;
            a.y = clamp(a.y + dir * shift, PAD_Y, PAD_Y + CANVAS_H - a.h);
            b.y = clamp(b.y - dir * shift, PAD_Y, PAD_Y + CANVAS_H - b.h);
          }
        }
      }
    }
    if (!moved) break;
  }

  return rects;
}

export function FloorPlanMap({
  tables,
  nextFreeTable,
  cleaningTableId,
  onCleanTable,
}: FloorPlanMapProps) {
  const effectiveNextFree = useMemo(
    () => nextFreeTable ?? computeFallbackNextFree(tables),
    [nextFreeTable, tables]
  );

  const rects = useMemo(() => computeTableRects(tables), [tables]);

  if (tables.length === 0) return null;

  const emptyCount = tables.filter((t) => t.status === "empty").length;
  const occupiedCount = tables.filter((t) => t.status === "occupied").length;
  const cleaningCount = tables.filter((t) => t.status === "needs_cleaning").length;

  return (
    <Card data-testid="floor-plan-map-card" className="overflow-hidden border-slate-800/90">
      <CardHeader className="pb-3 flex flex-row flex-wrap items-center justify-between gap-3">
        <div>
          <CardTitle className="flex items-center gap-2 text-sm sm:text-base">
            <MapIcon className="w-4 h-4 text-cyan-400" />
            Canlı Salon Dijital İkiz Haritası
          </CardTitle>
          <CardDescription>
            Masa poligonlarından üretilen anlık salon yerleşimi, doluluk ısı skoru ve host yönlendirme tahmini.
          </CardDescription>
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          <Badge variant="emerald">Hazır: {emptyCount}</Badge>
          <Badge variant="default">Dolu: {occupiedCount}</Badge>
          {cleaningCount > 0 && <Badge variant="amber">Temizlik: {cleaningCount}</Badge>}
        </div>
      </CardHeader>

      <CardContent className="space-y-3.5">
        {/* Top Host Recommendation Strip */}
        {effectiveNextFree && (
          <div
            data-testid="host-next-free-banner"
            className={`rounded-xl border px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-3 ${
              effectiveNextFree.status === "empty"
                ? "bg-emerald-500/15 border-emerald-500/40 text-emerald-100 shadow-[0_0_20px_rgba(16,185,129,0.12)]"
                : effectiveNextFree.status === "needs_cleaning"
                ? "bg-amber-500/15 border-amber-500/40 text-amber-100 shadow-[0_0_20px_rgba(245,158,11,0.12)]"
                : "bg-cyan-500/15 border-cyan-500/40 text-cyan-100 shadow-[0_0_20px_rgba(6,182,212,0.12)]"
            }`}
          >
            <div className="flex items-start sm:items-center gap-2.5 min-w-0">
              <div
                className={`mt-0.5 sm:mt-0 w-7 h-7 rounded-lg flex items-center justify-center shrink-0 ${
                  effectiveNextFree.status === "empty"
                    ? "bg-emerald-500/20 text-emerald-300"
                    : effectiveNextFree.status === "needs_cleaning"
                    ? "bg-amber-500/20 text-amber-300"
                    : "bg-cyan-500/20 text-cyan-300"
                }`}
              >
                {effectiveNextFree.status === "needs_cleaning" ? (
                  <Sparkles className="w-4 h-4" />
                ) : (
                  <Compass className="w-4 h-4" />
                )}
              </div>
              <div className="min-w-0">
                <div className="text-xs sm:text-sm font-semibold tracking-tight">
                  {effectiveNextFree.status === "empty" ? (
                    <>
                      Hemen Hazır Masa:{" "}
                      <span className="text-emerald-300">{effectiveNextFree.name}</span> · Şimdi Boş
                    </>
                  ) : (
                    <>
                      Sıradaki Boşalacak Masa:{" "}
                      <span
                        className={
                          effectiveNextFree.status === "needs_cleaning"
                            ? "text-amber-300"
                            : "text-cyan-300"
                        }
                      >
                        {effectiveNextFree.name}
                      </span>{" "}
                      · {effectiveNextFree.eta_label}
                    </>
                  )}
                </div>
                {effectiveNextFree.reason && (
                  <p className="text-[11px] text-slate-300/90 mt-0.5 truncate">
                    {effectiveNextFree.reason}
                  </p>
                )}
              </div>
            </div>

            {effectiveNextFree.status === "needs_cleaning" && (
              <Button
                type="button"
                size="sm"
                variant="secondary"
                data-testid={`btn-banner-clean-${effectiveNextFree.table_id}`}
                disabled={cleaningTableId === effectiveNextFree.table_id}
                onClick={() => onCleanTable(effectiveNextFree.table_id)}
                className="shrink-0 border-amber-400/50 bg-amber-500/20 text-amber-100 hover:bg-amber-500/30"
              >
                <Check className="w-3.5 h-3.5" />
                {cleaningTableId === effectiveNextFree.table_id ? "Güncelleniyor..." : "Temizlendi"}
              </Button>
            )}
          </div>
        )}

        {/* Responsive Dark-Mode Digital Twin SVG Grid */}
        <div className="rounded-xl border border-slate-800 bg-[#0b1220] p-2 overflow-hidden">
          <svg
            viewBox={`0 0 ${SVG_W} ${SVG_H}`}
            className="w-full h-auto block select-none"
            role="img"
            aria-label="Canlı Salon Dijital İkiz Haritası"
          >
            <defs>
              <pattern id="fp-grid" width="40" height="40" patternUnits="userSpaceOnUse">
                <path
                  d="M 40 0 L 0 0 0 40"
                  fill="none"
                  stroke="#1e293b"
                  strokeWidth="0.9"
                  strokeOpacity="0.65"
                />
              </pattern>
              <filter id="fp-glow-emerald" x="-20%" y="-20%" width="140%" height="140%">
                <feDropShadow dx="0" dy="0" stdDeviation="4" floodColor="#10b981" floodOpacity="0.35" />
              </filter>
              <filter id="fp-glow-cyan" x="-20%" y="-20%" width="140%" height="140%">
                <feDropShadow dx="0" dy="0" stdDeviation="4" floodColor="#06b6d4" floodOpacity="0.35" />
              </filter>
              <filter id="fp-glow-amber" x="-20%" y="-20%" width="140%" height="140%">
                <feDropShadow dx="0" dy="0" stdDeviation="4" floodColor="#f59e0b" floodOpacity="0.4" />
              </filter>
              <filter id="fp-glow-red" x="-20%" y="-20%" width="140%" height="140%">
                <feDropShadow dx="0" dy="0" stdDeviation="5" floodColor="#ef4444" floodOpacity="0.5" />
              </filter>
            </defs>

            {/* Architectural floor canvas */}
            <rect x="0" y="0" width={SVG_W} height={SVG_H} rx="12" fill="#0b1220" />
            <rect x="0" y="0" width={SVG_W} height={SVG_H} rx="12" fill="url(#fp-grid)" />
            <rect
              x="16"
              y="14"
              width={SVG_W - 32}
              height={SVG_H - 28}
              rx="10"
              fill="none"
              stroke="#1e293b"
              strokeWidth="1"
              strokeDasharray="5 5"
            />
            <text
              x="28"
              y="26"
              fill="#475569"
              fontSize="9"
              fontWeight="600"
              letterSpacing="1.4"
              fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
            >
              SALON DİJİTAL İKİZ · CANLI MASA HARİTASI
            </text>

            {/* Table nodes */}
            {rects.map(({ table: t, x, y, w, h }) => {
              const isNextFree = effectiveNextFree?.table_id === t.table_id;
              const isCleaning = t.status === "needs_cleaning";
              const isService = t.status === "occupied" && Boolean(t.needs_service);
              const isEmpty = t.status === "empty";
              const isBusyCleaning = cleaningTableId === t.table_id;

              const palette = isEmpty
                ? {
                    stroke: "#10b981",
                    fill: "rgba(16, 185, 129, 0.14)",
                    dot: "#10b981",
                    accentText: "#6ee7b7",
                    filter: "url(#fp-glow-emerald)",
                  }
                : isCleaning
                ? {
                    stroke: "#f59e0b",
                    fill: "rgba(245, 158, 11, 0.16)",
                    dot: "#f59e0b",
                    accentText: "#fcd34d",
                    filter: "url(#fp-glow-amber)",
                  }
                : isService
                ? {
                    stroke: "#ef4444",
                    fill: "rgba(239, 68, 68, 0.18)",
                    dot: "#ef4444",
                    accentText: "#fca5a5",
                    filter: "url(#fp-glow-red)",
                  }
                : {
                    stroke: "#06b6d4",
                    fill: "rgba(6, 182, 212, 0.14)",
                    dot: "#22d3ee",
                    accentText: "#67e8f9",
                    filter: "url(#fp-glow-cyan)",
                  };

              const maxNameChars = Math.max(10, Math.floor((w - 30) / 7.2));
              const displayName = truncateText(t.name, maxNameChars);

              const middleLine = isEmpty
                ? "HAZIR / BOŞ"
                : isCleaning
                ? isBusyCleaning
                  ? "Güncelleniyor..."
                  : "TEMİZLE (Tıkla)"
                : `${t.current_customers > 0 ? `${t.current_customers} Kişi · ` : ""}${
                    t.current_session_formatted || "Dolu"
                  }`;

              const bottomParts: string[] = [];
              if (t.eta_label) bottomParts.push(t.eta_label);
              else if (isEmpty) bottomParts.push("Şimdi Hazır");
              if (typeof t.heat_pct === "number") bottomParts.push(`Isı %${Math.round(t.heat_pct)}`);
              const bottomLine = truncateText(
                bottomParts.join(" · "),
                Math.max(14, Math.floor((w - 20) / 5.9))
              );

              return (
                <g
                  key={t.table_id}
                  data-testid={`floor-table-${t.table_id}`}
                  className={isCleaning ? "cursor-pointer" : undefined}
                  role={isCleaning ? "button" : undefined}
                  tabIndex={isCleaning ? 0 : undefined}
                  aria-label={
                    isCleaning ? `${t.name} temizlendi olarak işaretle` : `${t.name} durumu`
                  }
                  onClick={
                    isCleaning && !isBusyCleaning ? () => onCleanTable(t.table_id) : undefined
                  }
                  onKeyDown={
                    isCleaning && !isBusyCleaning
                      ? (e) => {
                          if (e.key === "Enter" || e.key === " ") {
                            e.preventDefault();
                            onCleanTable(t.table_id);
                          }
                        }
                      : undefined
                  }
                >
                  <title>
                    {`${t.name} · ${
                      isEmpty ? "Hazır/Boş" : isCleaning ? "Temizlenmeli (Tıkla)" : "Dolu"
                    }${t.eta_label ? ` · ${t.eta_label}` : ""}${
                      typeof t.heat_pct === "number" ? ` · Isı %${Math.round(t.heat_pct)}` : ""
                    }`}
                  </title>

                  {/* Highlight dashed outer ring for Next Free Table */}
                  {isNextFree && (
                    <>
                      <rect
                        x={x - 5}
                        y={y - 5}
                        width={w + 10}
                        height={h + 10}
                        rx="15"
                        fill="none"
                        stroke={palette.stroke}
                        strokeWidth="1.5"
                        strokeDasharray="6 4"
                        strokeOpacity="0.9"
                      />
                      <rect
                        x={x + w - 58}
                        y={y - 12}
                        width="56"
                        height="16"
                        rx="8"
                        fill={palette.stroke}
                      />
                      <text
                        x={x + w - 30}
                        y={y - 1}
                        textAnchor="middle"
                        fill="#020617"
                        fontSize="8.5"
                        fontWeight="800"
                        letterSpacing="0.5"
                      >
                        SIRADAKİ
                      </text>
                    </>
                  )}

                  {/* Main glowing table card */}
                  <rect
                    x={x}
                    y={y}
                    width={w}
                    height={h}
                    rx="12"
                    fill={palette.fill}
                    stroke={palette.stroke}
                    strokeWidth={isService ? 2.2 : 1.6}
                    filter={palette.filter}
                  />

                  {/* Top status dot + table name */}
                  <circle
                    cx={x + 14}
                    cy={y + 18}
                    r="4"
                    fill={palette.dot}
                    className={isService ? "animate-pulse" : undefined}
                  />
                  <text
                    x={x + 24}
                    y={y + 22}
                    fill="#f8fafc"
                    fontSize="12"
                    fontWeight="700"
                    fontFamily="system-ui, -apple-system, sans-serif"
                  >
                    {displayName}
                  </text>

                  {/* SERVİS! badge for urgent occupied table */}
                  {isService && (
                    <>
                      <rect
                        x={x + w - 54}
                        y={y + 8}
                        width="46"
                        height="16"
                        rx="5"
                        fill="#ef4444"
                      />
                      <text
                        x={x + w - 31}
                        y={y + 19}
                        textAnchor="middle"
                        fill="#ffffff"
                        fontSize="8.5"
                        fontWeight="800"
                      >
                        SERVİS!
                      </text>
                    </>
                  )}

                  {/* Middle status / live timer */}
                  <text
                    x={x + 12}
                    y={y + Math.round(h * 0.56)}
                    fill={palette.accentText}
                    fontSize="11"
                    fontWeight="700"
                    fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
                  >
                    {truncateText(middleLine, Math.max(13, Math.floor((w - 20) / 6.6)))}
                  </text>

                  {/* Bottom ETA + Heat */}
                  {bottomLine && (
                    <text
                      x={x + 12}
                      y={y + h - 11}
                      fill="#94a3b8"
                      fontSize="9.8"
                      fontWeight="500"
                      fontFamily="system-ui, -apple-system, sans-serif"
                    >
                      {bottomLine}
                    </text>
                  )}
                </g>
              );
            })}
          </svg>
        </div>

        {/* Bottom Legend Row */}
        <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-400 pt-0.5">
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5">
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full bg-emerald-500 shadow-[0_0_8px_#10b981]" />
              Yeşil: Hazır
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full bg-cyan-400 shadow-[0_0_8px_#06b6d4]" />
              Mavi: Dolu
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full bg-amber-400 shadow-[0_0_8px_#f59e0b]" />
              Amber: Temizlenmeli (Tıkla)
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full bg-rose-500 shadow-[0_0_8px_#ef4444]" />
              Kırmızı: Servis Bekliyor
            </span>
          </div>
          <span className="inline-flex items-center gap-1 text-[10px] text-slate-500">
            <Flame className="w-3 h-3 text-amber-400/80" />
            Isı % = Masa talep yoğunluğu
          </span>
        </div>
      </CardContent>
    </Card>
  );
}
