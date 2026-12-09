"use client";

import React from "react";
import { AlertTriangle, CheckCircle2, MapPin, ShoppingCart } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import type { CafeAnalytics, CameraDetail, DynamicQueueSummary } from "@/lib/api";

interface MarketFloorMapProps {
  zones: CameraDetail["zones"];
  dynamicQueue?: DynamicQueueSummary | null;
  doorEntries: number;
  doorExits: number;
  queueAnalytics?: CafeAnalytics["queue_analytics"] | null;
}

interface BoxLayout {
  x: number;
  y: number;
  w: number;
  h: number;
}

const SVG_W = 800;
const SVG_H = 440;
const PAD_X = 40;
const PAD_Y = 38;
const DRAW_W = SVG_W - PAD_X * 2;
const DRAW_H = SVG_H - PAD_Y * 2;

function toSvgX(nx: number): number {
  return PAD_X + Math.max(0, Math.min(1, nx)) * DRAW_W;
}

function toSvgY(ny: number): number {
  return PAD_Y + Math.max(0, Math.min(1, ny)) * DRAW_H;
}

function computeZoneBox(
  polygon: [number, number][] | undefined,
  idx: number,
  total: number
): BoxLayout {
  if (polygon && polygon.length >= 3) {
    const xs = polygon.map((p) => p[0]);
    const ys = polygon.map((p) => p[1]);
    const x1 = toSvgX(Math.min(...xs));
    const y1 = toSvgY(Math.min(...ys));
    const x2 = toSvgX(Math.max(...xs));
    const y2 = toSvgY(Math.max(...ys));
    const w = Math.max(120, x2 - x1);
    const h = Math.max(72, y2 - y1);
    return {
      x: Math.min(SVG_W - PAD_X - w, Math.max(PAD_X, x1)),
      y: Math.min(SVG_H - PAD_Y - h, Math.max(PAD_Y, y1)),
      w,
      h,
    };
  }
  const cols = Math.max(1, Math.min(3, total));
  const col = idx % cols;
  const row = Math.floor(idx / cols);
  const cellW = Math.floor((DRAW_W - (cols - 1) * 18) / cols);
  return {
    x: PAD_X + col * (cellW + 18),
    y: PAD_Y + 34 + row * 124,
    w: cellW,
    h: 106,
  };
}

export function MarketFloorMap({
  zones,
  dynamicQueue,
  doorEntries,
  doorExits,
  queueAnalytics,
}: MarketFloorMapProps) {
  const peakQ = dynamicQueue?.peak_queue_length ?? 0;
  const recCheckouts = dynamicQueue?.recommended_open_checkouts ?? (peakQ >= 8 ? 3 : peakQ >= 4 ? 2 : 1);
  const isBottleneck = dynamicQueue?.bottleneck_alert ?? recCheckouts >= 2;
  const bottleneckText =
    dynamicQueue?.bottleneck_message ||
    (isBottleneck
      ? `Darboğaz Uyarısı: ${recCheckouts}. Kasayı Açın! (Maks. Kuyruk: ${peakQ} kişi)`
      : "Kasa Akışı Dengeli · 1 Kasa Yeterli");

  const chains = dynamicQueue?.active_chains_norm ?? [];
  const anchor = dynamicQueue?.checkout_anchor ?? null;
  const engageByZone = new Map(
    (queueAnalytics?.zones ?? []).map((qz) => [qz.zone_id, qz.engagement_rate_pct])
  );

  return (
    <Card data-testid="market-floor-map-card" className="border-slate-800/90 bg-slate-900/75">
      <CardHeader className="pb-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <CardTitle className="flex items-center gap-2 text-base">
              <ShoppingCart className="w-4 h-4 text-cyan-400" />
              Canlı Market Dijital İkiz Haritası (V4)
            </CardTitle>
            <CardDescription>
              Kasa çıpası, yön bağımsız kıvrılan dinamik kuyruk zinciri ve reyon etkileşim haritası.
            </CardDescription>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <Badge variant={isBottleneck ? "rose" : "emerald"}>
              Önerilen Açık Kasa: {recCheckouts}
            </Badge>
            <Badge variant="default">
              Giren/Çıkan: {doorEntries}/{doorExits}
            </Badge>
          </div>
        </div>

        {/* Bottleneck / Checkout Action Banner */}
        <div
          data-testid="market-bottleneck-banner"
          className={`mt-3 rounded-xl border px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2 text-xs ${
            isBottleneck
              ? "bg-rose-500/10 border-rose-500/40 text-rose-100"
              : "bg-emerald-500/10 border-emerald-500/35 text-emerald-100"
          }`}
        >
          <div className="flex items-center gap-2.5">
            {isBottleneck ? (
              <AlertTriangle className="w-4 h-4 text-rose-400 shrink-0" />
            ) : (
              <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
            )}
            <div>
              <div className="font-semibold">{bottleneckText}</div>
              <div className="text-[11px] text-slate-300/80">
                Maks. Kuyruk: {peakQ} kişi · Ort. Bekleme:{" "}
                {Math.round(dynamicQueue?.avg_wait_sec ?? 0)} sn · Vazgeçen:{" "}
                {dynamicQueue?.abandoned_count ?? 0}
              </div>
            </div>
          </div>
          {anchor && (
            <span className="inline-flex items-center gap-1 text-[11px] text-amber-300 font-mono">
              <MapPin className="w-3.5 h-3.5" />
              KASA [{anchor[0].toFixed(2)}, {anchor[1].toFixed(2)}]
            </span>
          )}
        </div>
      </CardHeader>

      <CardContent className="space-y-3">
        <div className="rounded-xl overflow-hidden border border-slate-800 bg-[#0b1220]">
          <svg
            viewBox={`0 0 ${SVG_W} ${SVG_H}`}
            className="w-full h-auto block"
            role="img"
            aria-label="Market Dijital İkiz Kasa ve Kuyruk Haritası"
          >
            <defs>
              <pattern id="market-grid" width="32" height="32" patternUnits="userSpaceOnUse">
                <path
                  d="M 32 0 L 0 0 0 32"
                  fill="none"
                  stroke="#1e293b"
                  strokeWidth="0.7"
                  opacity="0.55"
                />
              </pattern>
            </defs>

            <rect width={SVG_W} height={SVG_H} fill="#0b1220" />
            <rect width={SVG_W} height={SVG_H} fill="url(#market-grid)" />
            <rect
              x="16"
              y="14"
              width={SVG_W - 32}
              height={SVG_H - 28}
              rx="14"
              fill="none"
              stroke="#1e293b"
              strokeDasharray="6 6"
            />
            <text
              x="30"
              y="32"
              fill="#64748b"
              fontSize="10"
              fontFamily="monospace"
              letterSpacing="1.6"
            >
              MARKET DİJİTAL İKİZ · CANLI KASA &amp; KUYRUK HARİTASI
            </text>

            {/* Market & Exclusion Zones */}
            {zones.map((z, idx) => {
              const box = computeZoneBox(z.polygon, idx, zones.length);
              const isExcl = z.zone_type === "exclusion";
              const stroke = isExcl ? "#8b5cf6" : "#06b6d4";
              const fill = isExcl ? "rgba(139,92,246,0.14)" : "rgba(6,182,212,0.09)";
              const engPct = engageByZone.get(z.id);
              return (
                <g key={z.id}>
                  <rect
                    x={box.x}
                    y={box.y}
                    width={box.w}
                    height={box.h}
                    rx="10"
                    fill={fill}
                    stroke={stroke}
                    strokeWidth={isExcl ? 1.5 : 1.2}
                    strokeDasharray={isExcl ? "5 4" : undefined}
                  />
                  <text
                    x={box.x + 10}
                    y={box.y + 20}
                    fill={isExcl ? "#c4b5fd" : "#e2e8f0"}
                    fontSize="11"
                    fontWeight="600"
                  >
                    {z.name.slice(0, 26)}
                  </text>
                  <text
                    x={box.x + 10}
                    y={box.y + 38}
                    fill="#94a3b8"
                    fontSize="10"
                    fontFamily="monospace"
                  >
                    {isExcl
                      ? "Kasa / Personel Dışlama"
                      : `${z.unique_visitors} kişi · Ort ${z.avg_dwell_sec} sn${
                          engPct !== undefined ? ` · İlgi %${engPct}` : ""
                        }`}
                  </text>
                </g>
              );
            })}

            {/* Dynamic Curving Queue Chains */}
            {chains.map((chain, cIdx) => {
              if (!chain || chain.length === 0) return null;
              const pts = chain.map((p) => `${toSvgX(p[0]).toFixed(1)},${toSvgY(p[1]).toFixed(1)}`).join(" ");
              const lineCol = isBottleneck ? "#ef4444" : "#f97316";
              return (
                <g key={`chain-${cIdx}`}>
                  {chain.length >= 2 && (
                    <polyline
                      points={pts}
                      fill="none"
                      stroke={lineCol}
                      strokeWidth="3.5"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      opacity="0.9"
                    />
                  )}
                  {chain.map((pt, pIdx) => {
                    const cx = toSvgX(pt[0]);
                    const cy = toSvgY(pt[1]);
                    return (
                      <g key={`pt-${cIdx}-${pIdx}`}>
                        <circle cx={cx} cy={cy} r="10" fill="#0f172a" stroke={lineCol} strokeWidth="2" />
                        <text
                          x={cx}
                          y={cy + 3.5}
                          textAnchor="middle"
                          fill="#f8fafc"
                          fontSize="9"
                          fontWeight="700"
                        >
                          {pIdx + 1}
                        </text>
                      </g>
                    );
                  })}
                </g>
              );
            })}

            {/* Checkout Anchor Pin */}
            {anchor && (
              <g>
                <circle
                  cx={toSvgX(anchor[0])}
                  cy={toSvgY(anchor[1])}
                  r="14"
                  fill="rgba(245,158,11,0.18)"
                  stroke="#f59e0b"
                  strokeWidth="2"
                />
                <circle cx={toSvgX(anchor[0])} cy={toSvgY(anchor[1])} r="5" fill="#f59e0b" />
                <rect
                  x={toSvgX(anchor[0]) + 14}
                  y={toSvgY(anchor[1]) - 11}
                  width="46"
                  height="20"
                  rx="6"
                  fill="#0f172a"
                  stroke="#f59e0b"
                  strokeWidth="1"
                />
                <text
                  x={toSvgX(anchor[0]) + 37}
                  y={toSvgY(anchor[1]) + 2.5}
                  textAnchor="middle"
                  fill="#fbbf24"
                  fontSize="9.5"
                  fontWeight="700"
                >
                  KASA
                </text>
              </g>
            )}
          </svg>
        </div>

        {/* Bottom Legend */}
        <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-400">
          <div className="flex flex-wrap items-center gap-3">
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full bg-amber-400" />
              Kasa Çıpası
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full bg-orange-500" />
              Dinamik Kuyruk Zinciri
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full bg-cyan-400" />
              Reyon Alanı
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full bg-violet-400" />
              Kasa Personeli (Dışlama)
            </span>
          </div>
          <span>
            Aktif Kuyruk Modu:{" "}
            <strong className="text-slate-200">
              {dynamicQueue?.mode === "anchor_chain" ? "Kasa Zinciri (BFS)" : "Otomatik DBSCAN"}
            </strong>
          </span>
        </div>
      </CardContent>
    </Card>
  );
}
