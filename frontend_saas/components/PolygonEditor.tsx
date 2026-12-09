"use client";

import React, { useEffect, useRef, useState } from "react";
import {
  ArrowLeftRight,
  Check,
  DoorOpen,
  MapPin,
  MousePointerClick,
  Plus,
  RefreshCw,
  RotateCcw,
  Save,
  Sparkles,
  Trash2,
  Undo2,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import {
  autoDiscoverCameraZones,
  fetchCameraSettings,
  fetchCameraZones,
  reanalyzeCamera,
  resetCameraZones,
  saveCameraSettings,
  saveCameraZones,
  snapshotUrl,
  type AnalyticsSettings,
  type CameraDetail,
  type DoorLineConfig,
  type ModeType,
  type ZoneConfig,
  type ZoneType,
} from "@/lib/api";

interface PolygonEditorProps {
  cameraId: string;
  onZonesSaved?: () => void;
  onReanalyzed?: (detail: CameraDetail) => void;
}

type DrawTool = "none" | "polygon" | "door_line" | "checkout_anchor";

const PRESET_COLORS = ["#10b981", "#8b5cf6", "#3b82f6", "#06b6d4", "#f59e0b", "#ef4444"];

const ZONE_TYPE_META: Record<
  ZoneType,
  { label: string; short: string; defaultColor: string; defaultName: string; defaultCat: string }
> = {
  table: {
    label: "Masa Poligonu (Doluluk / Devir)",
    short: "Masa",
    defaultColor: "#10b981",
    defaultName: "Masa 1",
    defaultCat: "Oturma Alani",
  },
  exclusion: {
    label: "Bar / Personel Dislama",
    short: "Dislama (Bar)",
    defaultColor: "#8b5cf6",
    defaultName: "Bar / Personel Alani",
    defaultCat: "Bar",
  },
  market: {
    label: "Reyon / Kuyruk Poligonu",
    short: "Reyon / Kuyruk",
    defaultColor: "#3b82f6",
    defaultName: "Reyon / Kuyruk",
    defaultCat: "Genel",
  },
};

function computeDoorArrow(line: DoorLineConfig) {
  const x1 = line.start[0] * 1000;
  const y1 = line.start[1] * 562;
  const x2 = line.end[0] * 1000;
  const y2 = line.end[1] * 562;
  const dx = x2 - x1;
  const dy = y2 - y1;
  const len = Math.max(1, Math.hypot(dx, dy));
  let nx = dy / len;
  let ny = -dx / len;
  if (line.in_direction === "right") {
    nx = -nx;
    ny = -ny;
  }
  const mx = (x1 + x2) * 0.5;
  const my = (y1 + y2) * 0.5;
  return {
    x1,
    y1,
    x2,
    y2,
    mx,
    my,
    inX: mx + nx * 42,
    inY: my + ny * 42,
    outX: mx - nx * 28,
    outY: my - ny * 28,
  };
}

export function PolygonEditor({ cameraId, onZonesSaved, onReanalyzed }: PolygonEditorProps) {
  const [zones, setZones] = useState<ZoneConfig[]>([]);
  const [doorLine, setDoorLine] = useState<DoorLineConfig | null>(null);
  const [checkoutAnchor, setCheckoutAnchor] = useState<[number, number] | null>(null);
  const [cameraSettings, setCameraSettings] = useState<AnalyticsSettings | null>(null);
  const [mode, setMode] = useState<ModeType>("cafe");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [drawTool, setDrawTool] = useState<DrawTool>("none");
  const [draftPoints, setDraftPoints] = useState<[number, number][]>([]);

  const [newName, setNewName] = useState("Masa 1");
  const [newCategory, setNewCategory] = useState("Oturma Alani");
  const [newZoneType, setNewZoneType] = useState<ZoneType>("table");
  const [newColor, setNewColor] = useState("#10b981");
  const [newCapacity, setNewCapacity] = useState(4);

  const [busy, setBusy] = useState(false);
  const [discovering, setDiscovering] = useState(false);
  const [statusMsg, setStatusMsg] = useState<{ type: "ok" | "err"; text: string } | null>(null);
  const [imgBust, setImgBust] = useState<number>(() => Date.now());
  const svgRef = useRef<SVGSVGElement | null>(null);

  useEffect(() => {
    let active = true;
    setStatusMsg(null);
    setDrawTool("none");
    setDraftPoints([]);
    fetchCameraZones(cameraId)
      .then((res) => {
        if (!active) return;
        setZones(res.zones);
        setDoorLine(res.door_line ?? null);
        setMode(res.mode);
        setSelectedId(res.zones[0]?.id ?? null);
        setImgBust(Date.now());
      })
      .catch((err) => {
        if (!active) return;
        setStatusMsg({ type: "err", text: `Bolgeler yuklenemedi: ${err.message}` });
      });

    fetchCameraSettings(cameraId)
      .then((res) => {
        if (!active) return;
        setCameraSettings(res.settings);
        setCheckoutAnchor(res.settings.checkout_anchor ?? null);
      })
      .catch(() => {
        if (!active) return;
        setCameraSettings(null);
        setCheckoutAnchor(null);
      });

    return () => {
      active = false;
    };
  }, [cameraId]);

  function applyTypePreset(zType: ZoneType) {
    const meta = ZONE_TYPE_META[zType];
    setNewZoneType(zType);
    setNewColor(meta.defaultColor);
    setNewCategory(meta.defaultCat);
    setNewCapacity(zType === "exclusion" ? 0 : 4);
    const sameCount = zones.filter((z) => z.zone_type === zType).length;
    setNewName(zType === "table" ? `Masa ${sameCount + 1}` : meta.defaultName);
  }

  function handleCanvasClick(e: React.MouseEvent<SVGSVGElement>) {
    if (drawTool === "none" || !svgRef.current) return;
    const rect = svgRef.current.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const nx = Number(Math.max(0.0, Math.min(1.0, (e.clientX - rect.left) / rect.width)).toFixed(4));
    const ny = Number(Math.max(0.0, Math.min(1.0, (e.clientY - rect.top) / rect.height)).toFixed(4));

    if (drawTool === "checkout_anchor") {
      const point: [number, number] = [nx, ny];
      setCheckoutAnchor(point);
      setDraftPoints([]);
      setDrawTool("none");
      setStatusMsg({
        type: "ok",
        text: `Kasa çıpası yerleştirildi ([${nx.toFixed(2)}, ${ny.toFixed(2)}]). Kalıcı olması için "Kaydet" butonuna basın.`,
      });
      return;
    }

    if (drawTool === "door_line") {
      if (draftPoints.length === 0) {
        setDraftPoints([[nx, ny]]);
        setStatusMsg({
          type: "ok",
          text: "Baslangic noktasi secildi. Kapi cizgisini tamamlamak icin 2. noktaya tiklayin.",
        });
      } else {
        const start = draftPoints[0];
        const dist = Math.hypot(nx - start[0], ny - start[1]);
        if (dist < 0.02) {
          setStatusMsg({ type: "err", text: "Kapi cizgisi cok kisa; daha uzak bir 2. nokta secin." });
          return;
        }
        setDoorLine({
          enabled: true,
          name: doorLine?.name || "Giris Kapisi",
          start,
          end: [nx, ny],
          in_direction: doorLine?.in_direction || "left",
          color_hex: "#f59e0b",
        });
        setDraftPoints([]);
        setDrawTool("none");
        setStatusMsg({
          type: "ok",
          text: "Kapi cizgisi yerlestirildi. Yesil ok iceri girisi gosterir — gerekirse 'Yonu Ters Cevir' deyip Kaydedin.",
        });
      }
      return;
    }

    setDraftPoints((prev) => [...prev, [nx, ny]]);
  }

  function finishDraftPolygon() {
    if (draftPoints.length < 3) {
      setStatusMsg({ type: "err", text: "Poligon olusturmak icin en az 3 kose noktasi tiklayin." });
      return;
    }
    const baseId =
      newName
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, "_")
        .replace(/^_|_$/g, "")
        .slice(0, 28) || "zone";
    let uniqueId = baseId;
    let suffix = 1;
    while (zones.some((z) => z.id === uniqueId)) {
      uniqueId = `${baseId}_${suffix++}`;
    }

    const created: ZoneConfig = {
      id: uniqueId,
      name: newName.trim() || `Bolge ${zones.length + 1}`,
      category: newCategory.trim() || "Genel",
      zone_type: newZoneType,
      color_hex: newColor,
      capacity_alert: newZoneType === "exclusion" ? 0 : Math.max(0, Number(newCapacity) || 0),
      polygon: draftPoints,
    };

    setZones((prev) => [...prev, created]);
    setSelectedId(created.id);
    setDraftPoints([]);
    setDrawTool("none");
    setStatusMsg({
      type: "ok",
      text: `'${created.name}' (${ZONE_TYPE_META[created.zone_type].short}) eklendi. Kalici olmasi icin "Kaydet" butonuna basin.`,
    });
  }

  function updateSelectedZone(patch: Partial<ZoneConfig>) {
    if (!selectedId) return;
    setZones((prev) => prev.map((z) => (z.id === selectedId ? { ...z, ...patch } : z)));
  }

  function handleDeleteZone(zoneId: string) {
    if (zones.length <= 1) {
      setStatusMsg({ type: "err", text: "En az 1 bolge kalmalidir." });
      return;
    }
    const next = zones.filter((z) => z.id !== zoneId);
    setZones(next);
    if (selectedId === zoneId) setSelectedId(next[0]?.id ?? null);
  }

  async function persistCheckoutAnchor(): Promise<void> {
    const base =
      cameraSettings ?? (await fetchCameraSettings(cameraId)).settings;
    const savedSettings = await saveCameraSettings(cameraId, {
      ...base,
      checkout_anchor: checkoutAnchor,
    });
    setCameraSettings(savedSettings.settings);
    setCheckoutAnchor(savedSettings.settings.checkout_anchor ?? null);
  }

  async function handleAutoDiscover() {
    setDiscovering(true);
    setBusy(true);
    setDrawTool("none");
    setDraftPoints([]);
    setStatusMsg({
      type: "ok",
      text: "Video kareleri taranıyor, masa/kasa/kapı önerileri otomatik keşfediliyor...",
    });
    try {
      const res = await autoDiscoverCameraZones(cameraId, mode);
      if (res.zones.length > 0) {
        setZones(res.zones);
        setSelectedId(res.zones[0]?.id ?? null);
      }
      setDoorLine(res.door_line ?? null);
      setCheckoutAnchor(res.checkout_anchor ?? null);
      setMode(res.mode);
      setStatusMsg({
        type: "ok",
        text: `${res.summary} — Önerileri inceleyip 'Kaydet' veya 'Kaydet ve Yeniden Analiz Et' ile onaylayın.`,
      });
    } catch (err) {
      setStatusMsg({
        type: "err",
        text: err instanceof Error ? err.message : "Otomatik bölge keşfi başarısız oldu.",
      });
    } finally {
      setDiscovering(false);
      setBusy(false);
    }
  }

  async function handleSave() {
    setBusy(true);
    setStatusMsg(null);
    try {
      const saved = await saveCameraZones(cameraId, zones, mode, doorLine);
      await persistCheckoutAnchor();
      setZones(saved.zones);
      setDoorLine(saved.door_line ?? null);
      setMode(saved.mode);
      setStatusMsg({
        type: "ok",
        text: "Poligonlar, kapi cizgisi ve kasa cipasi kaydedildi! Canli akis aciksa aninda guncellendi.",
      });
      onZonesSaved?.();
    } catch (err) {
      setStatusMsg({
        type: "err",
        text: err instanceof Error ? err.message : "Kaydetme sirasinda hata olustu.",
      });
    } finally {
      setBusy(false);
    }
  }

  async function handleReset() {
    setBusy(true);
    setStatusMsg(null);
    try {
      const restored = await resetCameraZones(cameraId);
      setZones(restored.zones);
      setDoorLine(restored.door_line ?? null);
      setMode(restored.mode);
      setSelectedId(restored.zones[0]?.id ?? null);
      setDraftPoints([]);
      setDrawTool("none");
      setStatusMsg({ type: "ok", text: "Bolgeler ve kapi cizgisi varsayilan ayarlara sifirlandi." });
      onZonesSaved?.();
    } catch (err) {
      setStatusMsg({
        type: "err",
        text: err instanceof Error ? err.message : "Sifirlama sirasinda hata olustu.",
      });
    } finally {
      setBusy(false);
    }
  }

  async function handleReanalyze() {
    setBusy(true);
    setStatusMsg({ type: "ok", text: "Kaydedilen poligonlar, kapi cizgisi ve kasa cipasi ile yeniden analiz ediliyor..." });
    try {
      await saveCameraZones(cameraId, zones, mode, doorLine);
      await persistCheckoutAnchor();
      const updated = await reanalyzeCamera(cameraId, { mode });
      setStatusMsg({
        type: "ok",
        text: `Analiz tamamlandi! ${updated.kpis.unique_visitors} tekil musteri, ${updated.kpis.door_entries ?? 0} giris islendi.`,
      });
      onReanalyzed?.(updated);
    } catch (err) {
      setStatusMsg({
        type: "err",
        text: err instanceof Error ? err.message : "Yeniden analiz basarisiz.",
      });
    } finally {
      setBusy(false);
    }
  }

  const selectedZone = zones.find((z) => z.id === selectedId) || null;
  const doorGeom = doorLine?.enabled ? computeDoorArrow(doorLine) : null;

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-5" data-testid="polygon-editor">
      {/* Interactive Canvas */}
      <Card className="lg:col-span-8">
        <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2">
          <div>
            <CardTitle className="flex items-center gap-2">
              <MousePointerClick className="w-4 h-4 text-cyan-400" />
              Poligon &amp; Giris Kapisi Cizgisi Editoru
            </CardTitle>
            <CardDescription>
              Her masayi ayri poligon, bar/personel alanini Dislama poligonu ve kapiyi Giris/Cikis cizgisi olarak isaretleyin.
            </CardDescription>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {drawTool === "none" ? (
              <>
                <Button
                  size="sm"
                  data-testid="btn-start-draw"
                  disabled={busy}
                  onClick={() => {
                    setDrawTool("polygon");
                    setDraftPoints([]);
                    setStatusMsg({
                      type: "ok",
                      text: "Poligon cizimi aktif: goruntu uzerinde en az 3 koseye tiklayin.",
                    });
                  }}
                >
                  <Plus className="w-4 h-4" /> Yeni Poligon Ciz
                </Button>
                <Button
                  size="sm"
                  variant="secondary"
                  data-testid="btn-draw-door-line"
                  disabled={busy}
                  onClick={() => {
                    setDrawTool("door_line");
                    setDraftPoints([]);
                    setStatusMsg({
                      type: "ok",
                      text: "Kapi cizgisi modu: kapinin 1. ucuna, sonra 2. ucuna tiklayin.",
                    });
                  }}
                >
                  <DoorOpen className="w-4 h-4 text-amber-400" /> Kapi Cizgisi Ciz
                </Button>
                <Button
                  size="sm"
                  variant="secondary"
                  data-testid="btn-place-checkout-anchor"
                  disabled={busy}
                  onClick={() => {
                    setDrawTool("checkout_anchor");
                    setDraftPoints([]);
                    setStatusMsg({
                      type: "ok",
                      text: "Kasa çıpası modu: kasa/ödeme noktasına 1 kez tıklayın.",
                    });
                  }}
                >
                  <MapPin className="w-4 h-4 text-orange-400" /> Kasa Çıpası (1 Tık)
                </Button>
                <Button
                  size="sm"
                  variant="outline"
                  data-testid="btn-auto-discover"
                  disabled={busy}
                  onClick={handleAutoDiscover}
                  className="border-emerald-500/40 text-emerald-300 hover:bg-emerald-500/15"
                >
                  <Sparkles className={`w-4 h-4 ${discovering ? "animate-pulse" : ""}`} />
                  {discovering ? "Keşfediliyor..." : "Bölgeleri Otomatik Keşfet"}
                </Button>
              </>
            ) : drawTool === "polygon" ? (
              <>
                <Button
                  size="sm"
                  variant="secondary"
                  onClick={() => setDraftPoints((p) => p.slice(0, -1))}
                  disabled={draftPoints.length === 0}
                >
                  <Undo2 className="w-3.5 h-3.5" /> Geri Al
                </Button>
                <Button
                  size="sm"
                  data-testid="btn-finish-draw"
                  onClick={finishDraftPolygon}
                  disabled={draftPoints.length < 3}
                >
                  <Check className="w-4 h-4" /> Poligonu Tamamla ({draftPoints.length})
                </Button>
                <Button
                  size="sm"
                  variant="outline"
                  onClick={() => {
                    setDrawTool("none");
                    setDraftPoints([]);
                  }}
                >
                  Iptal
                </Button>
              </>
            ) : drawTool === "checkout_anchor" ? (
              <Button
                size="sm"
                variant="outline"
                onClick={() => {
                  setDrawTool("none");
                  setDraftPoints([]);
                }}
              >
                Kasa Çıpası Seçimini İptal Et
              </Button>
            ) : (
              <Button
                size="sm"
                variant="outline"
                onClick={() => {
                  setDrawTool("none");
                  setDraftPoints([]);
                }}
              >
                Kapi Cizimini Iptal Et ({draftPoints.length}/2)
              </Button>
            )}
          </div>
        </CardHeader>

        <CardContent className="space-y-3">
          {statusMsg && (
            <div
              data-testid="polygon-status-msg"
              className={`text-xs px-3 py-2 rounded-lg border ${
                statusMsg.type === "ok"
                  ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-300"
                  : "bg-rose-500/10 border-rose-500/30 text-rose-300"
              }`}
            >
              {statusMsg.text}
            </div>
          )}

          <div className="relative rounded-xl overflow-hidden border border-slate-800 bg-slate-950 aspect-video select-none">
            <img
              src={snapshotUrl(cameraId, imgBust)}
              alt="Kamera Onizleme Karesi"
              className="w-full h-full object-fill pointer-events-none"
            />
            <svg
              ref={svgRef}
              data-testid="polygon-canvas"
              viewBox="0 0 1000 562"
              preserveAspectRatio="none"
              onClick={handleCanvasClick}
              onDoubleClick={() => {
                if (drawTool === "polygon" && draftPoints.length >= 3) finishDraftPolygon();
              }}
              className={`absolute inset-0 w-full h-full ${
                drawTool !== "none" ? "cursor-crosshair" : "cursor-default"
              }`}
            >
              <defs>
                <marker id="door-in-arrow" markerWidth="10" markerHeight="10" refX="7" refY="3.5" orient="auto">
                  <polygon points="0 0, 8 3.5, 0 7" fill="#34d399" />
                </marker>
              </defs>

              {/* Saved Zones */}
              {zones.map((z) => {
                const ptsStr = z.polygon
                  .map(([x, y]) => `${(x * 1000).toFixed(1)},${(y * 562).toFixed(1)}`)
                  .join(" ");
                const isSel = z.id === selectedId;
                const firstPt = z.polygon[0] || [0.05, 0.05];
                const isExcl = z.zone_type === "exclusion";
                return (
                  <g
                    key={z.id}
                    onClick={(ev) => {
                      if (drawTool === "none") {
                        ev.stopPropagation();
                        setSelectedId(z.id);
                      }
                    }}
                  >
                    <polygon
                      points={ptsStr}
                      fill={z.color_hex}
                      fillOpacity={isSel ? 0.3 : 0.18}
                      stroke={z.color_hex}
                      strokeWidth={isSel ? 3.5 : 2}
                      strokeDasharray={isExcl ? "8 4" : undefined}
                    />
                    {z.polygon.map(([px, py], idx) => (
                      <circle
                        key={idx}
                        cx={px * 1000}
                        cy={py * 562}
                        r={isSel ? 5 : 3.5}
                        fill="#ffffff"
                        stroke={z.color_hex}
                        strokeWidth={2}
                      />
                    ))}
                    <text
                      x={firstPt[0] * 1000 + 8}
                      y={firstPt[1] * 562 + 22}
                      fill="#ffffff"
                      fontSize="15"
                      fontWeight="700"
                      style={{ textShadow: "0 1px 4px #000" }}
                    >
                      {z.name} [{ZONE_TYPE_META[z.zone_type]?.short || z.zone_type}]
                    </text>
                  </g>
                );
              })}

              {/* Door Line Overlay */}
              {doorGeom && doorLine && (
                <g data-testid="door-line-overlay">
                  <line
                    x1={doorGeom.x1}
                    y1={doorGeom.y1}
                    x2={doorGeom.x2}
                    y2={doorGeom.y2}
                    stroke={doorLine.color_hex}
                    strokeWidth={5}
                    strokeLinecap="round"
                  />
                  <circle cx={doorGeom.x1} cy={doorGeom.y1} r={6} fill="#ffffff" stroke={doorLine.color_hex} strokeWidth={2.5} />
                  <circle cx={doorGeom.x2} cy={doorGeom.y2} r={6} fill="#ffffff" stroke={doorLine.color_hex} strokeWidth={2.5} />
                  <line
                    x1={doorGeom.mx}
                    y1={doorGeom.my}
                    x2={doorGeom.inX}
                    y2={doorGeom.inY}
                    stroke="#34d399"
                    strokeWidth={3.5}
                    markerEnd="url(#door-in-arrow)"
                  />
                  <text
                    x={doorGeom.inX + 6}
                    y={doorGeom.inY + 4}
                    fill="#34d399"
                    fontSize="14"
                    fontWeight="700"
                    style={{ textShadow: "0 1px 4px #000" }}
                  >
                    GIRIS (IN)
                  </text>
                  <text
                    x={doorGeom.outX - 24}
                    y={doorGeom.outY + 4}
                    fill="#fb7185"
                    fontSize="12"
                    fontWeight="700"
                    style={{ textShadow: "0 1px 4px #000" }}
                  >
                    CIKIS
                  </text>
                </g>
              )}

              {/* Checkout Anchor Pin Overlay (V3) */}
              {checkoutAnchor && (() => {
                const cx = checkoutAnchor[0] * 1000;
                const cy = checkoutAnchor[1] * 562;
                const pillX = Math.max(8, Math.min(872, cx - 58));
                const pillY = cy > 52 ? cy - 38 : cy + 18;
                return (
                  <g data-testid="checkout-anchor-overlay">
                    <circle
                      cx={cx}
                      cy={cy}
                      r={20}
                      fill="#f97316"
                      fillOpacity={0.18}
                      stroke="#fb923c"
                      strokeWidth={2}
                      strokeDasharray="4 3"
                    />
                    <line x1={cx - 14} y1={cy} x2={cx + 14} y2={cy} stroke="#ffffff" strokeWidth={2} />
                    <line x1={cx} y1={cy - 14} x2={cx} y2={cy + 14} stroke="#ffffff" strokeWidth={2} />
                    <circle cx={cx} cy={cy} r={6} fill="#f97316" stroke="#ffffff" strokeWidth={2.5} />
                    <rect
                      x={pillX}
                      y={pillY}
                      width={116}
                      height={22}
                      rx={11}
                      fill="#ea580c"
                      fillOpacity={0.92}
                      stroke="#fed7aa"
                      strokeWidth={1.2}
                    />
                    <text
                      x={pillX + 58}
                      y={pillY + 15}
                      textAnchor="middle"
                      fill="#ffffff"
                      fontSize="11"
                      fontWeight="700"
                    >
                      KASA ÇIPASI
                    </text>
                  </g>
                );
              })()}

              {/* Active Draft */}
              {drawTool !== "none" && draftPoints.length > 0 && (
                <g>
                  <polyline
                    points={draftPoints
                      .map(([x, y]) => `${(x * 1000).toFixed(1)},${(y * 562).toFixed(1)}`)
                      .join(" ")}
                    fill={drawTool === "polygon" && draftPoints.length >= 3 ? newColor : "none"}
                    fillOpacity={0.22}
                    stroke={drawTool === "door_line" ? "#f59e0b" : newColor}
                    strokeWidth={3}
                    strokeDasharray="6 4"
                  />
                  {draftPoints.map(([px, py], idx) => (
                    <circle
                      key={idx}
                      cx={px * 1000}
                      cy={py * 562}
                      r={6}
                      fill={drawTool === "door_line" ? "#f59e0b" : "#06b6d4"}
                      stroke="#ffffff"
                      strokeWidth={2}
                    />
                  ))}
                </g>
              )}
            </svg>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
            <div className="flex items-center gap-2 text-xs text-slate-400">
              <span>Kamera Modu:</span>
              <select
                value={mode}
                onChange={(e) => setMode(e.target.value as ModeType)}
                className="bg-slate-900 border border-slate-700 rounded-md px-2 py-1 text-slate-100 text-xs"
              >
                <option value="cafe">Kafe / Restoran</option>
                <option value="market">Market / Perakende</option>
              </select>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <Button
                size="sm"
                variant="outline"
                data-testid="btn-reset-zones"
                onClick={handleReset}
                disabled={busy}
              >
                <RotateCcw className="w-3.5 h-3.5" /> Varsayilana Sifirla
              </Button>
              <Button
                size="sm"
                variant="secondary"
                data-testid="btn-save-zones"
                onClick={handleSave}
                disabled={busy}
              >
                <Save className="w-3.5 h-3.5" /> Bolgeleri Kaydet
              </Button>
              <Button size="sm" onClick={handleReanalyze} disabled={busy}>
                <RefreshCw className={`w-3.5 h-3.5 ${busy ? "animate-spin" : ""}`} /> Kaydet &amp; Yeniden Analiz Et
              </Button>
            </div>
          </div>
        </CardContent>
      </Card>

      {/* Right Sidebar: Door Line Control + New Zone + Existing Zones */}
      <div className="lg:col-span-4 space-y-4">
        <Card>
          <CardHeader className="pb-2">
            <CardTitle className="flex items-center gap-2 text-sm">
              <DoorOpen className="w-4 h-4 text-amber-400" />
              Giris Kapisi Cizgisi (In / Out)
            </CardTitle>
            <CardDescription className="text-[11px]">
              Giren ve cikan musterileri tekil ve hatasiz saymak icin kapi esigine cizgi koyun.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-2.5 text-xs">
            {doorLine ? (
              <>
                <div className="flex items-center justify-between gap-2 p-2 rounded-lg bg-amber-500/10 border border-amber-500/30">
                  <span className="font-semibold text-amber-200">{doorLine.name}</span>
                  <Badge variant="emerald">AKTIF</Badge>
                </div>
                <div className="flex flex-wrap gap-2">
                  <Button
                    size="sm"
                    variant="secondary"
                    data-testid="btn-flip-door"
                    onClick={() =>
                      setDoorLine({
                        ...doorLine,
                        in_direction: doorLine.in_direction === "left" ? "right" : "left",
                      })
                    }
                  >
                    <ArrowLeftRight className="w-3.5 h-3.5" /> Giris Yonunu Ters Cevir
                  </Button>
                  <Button
                    size="sm"
                    variant="outline"
                    data-testid="btn-remove-door"
                    onClick={() => setDoorLine(null)}
                  >
                    <Trash2 className="w-3.5 h-3.5 text-rose-400" /> Kaldir
                  </Button>
                </div>
              </>
            ) : (
              <p className="text-[11px] text-slate-400">
                Henuz kapi cizgisi tanimli degil. Ustteki <strong>&quot;Kapi Cizgisi Ciz&quot;</strong> butonuna basip goruntude 2 nokta secin.
              </p>
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-2">
            <CardTitle className="flex items-center gap-2 text-sm">
              <MapPin className="w-4 h-4 text-orange-400" />
              Kasa Çıpası (Poligonsuz Kuyruk V3)
            </CardTitle>
            <CardDescription className="text-[11px]">
              Tek tıkla kasa noktası verin veya boş bırakın; kuyruk yönünden bağımsız dinamik olarak izlenir.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-2.5 text-xs">
            {checkoutAnchor ? (
              <>
                <div className="flex items-center justify-between gap-2 p-2 rounded-lg bg-orange-500/10 border border-orange-500/30">
                  <span className="font-semibold text-orange-200 font-mono">
                    [{checkoutAnchor[0].toFixed(2)}, {checkoutAnchor[1].toFixed(2)}]
                  </span>
                  <Badge variant="amber">KASA ZİNCİRİ</Badge>
                </div>
                <Button
                  size="sm"
                  variant="outline"
                  data-testid="btn-remove-checkout-anchor"
                  onClick={() => {
                    setCheckoutAnchor(null);
                    setStatusMsg({
                      type: "ok",
                      text: "Kasa çıpası kaldırıldı (Otomatik DBSCAN moduna geçildi). Kalıcı olması için Kaydedin.",
                    });
                  }}
                >
                  <Trash2 className="w-3.5 h-3.5 text-rose-400" /> Çıpayı Kaldır
                </Button>
              </>
            ) : (
              <p className="text-[11px] text-slate-400">
                Çıpa tanımlı değil — <strong>Otomatik DBSCAN</strong> modunda çalışır. İsterseniz üstten <strong>&quot;Kasa Çıpası (1 Tık)&quot;</strong> ile yerleştirebilirsiniz.
              </p>
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-2">
            <CardTitle className="text-sm">Yeni Poligon Ozellikleri</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3 text-xs">
            <div className="grid grid-cols-3 gap-1.5">
              {(["table", "exclusion", "market"] as ZoneType[]).map((zt) => (
                <button
                  key={zt}
                  type="button"
                  onClick={() => applyTypePreset(zt)}
                  className={`px-2 py-1.5 rounded-lg border text-[11px] font-medium transition ${
                    newZoneType === zt
                      ? "bg-cyan-500/15 border-cyan-500/60 text-cyan-200"
                      : "bg-slate-950 border-slate-800 text-slate-400 hover:text-white"
                  }`}
                >
                  {ZONE_TYPE_META[zt].short}
                </button>
              ))}
            </div>
            <div>
              <label className="block text-slate-300 mb-1">Bolge Adi</label>
              <input
                type="text"
                value={newName}
                onChange={(e) => setNewName(e.target.value)}
                data-testid="input-zone-name"
                className="w-full bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1.5 text-white"
              />
            </div>
            <div className="grid grid-cols-2 gap-2">
              <div>
                <label className="block text-slate-300 mb-1">Kategori</label>
                <input
                  type="text"
                  value={newCategory}
                  onChange={(e) => setNewCategory(e.target.value)}
                  className="w-full bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1.5 text-white"
                />
              </div>
              <div>
                <label className="block text-slate-300 mb-1">Bolge Tipi</label>
                <select
                  value={newZoneType}
                  onChange={(e) => applyTypePreset(e.target.value as ZoneType)}
                  data-testid="select-zone-type"
                  className="w-full bg-slate-950 border border-slate-700 rounded-lg px-2 py-1.5 text-white"
                >
                  <option value="table">Masa Poligonu</option>
                  <option value="exclusion">Bar / Personel Dislama</option>
                  <option value="market">Reyon / Kuyruk</option>
                </select>
              </div>
            </div>
            <div className="flex items-center justify-between gap-2">
              <div>
                <label className="block text-slate-300 mb-1">Renk</label>
                <div className="flex items-center gap-1.5">
                  {PRESET_COLORS.map((c) => (
                    <button
                      key={c}
                      type="button"
                      onClick={() => setNewColor(c)}
                      className={`w-5 h-5 rounded-full border-2 ${
                        newColor === c ? "border-white scale-110" : "border-transparent"
                      }`}
                      style={{ backgroundColor: c }}
                    />
                  ))}
                </div>
              </div>
              <div className="w-24">
                <label className="block text-slate-300 mb-1">Uyari Esigi</label>
                <input
                  type="number"
                  min={0}
                  max={50}
                  value={newCapacity}
                  disabled={newZoneType === "exclusion"}
                  onChange={(e) => setNewCapacity(Number(e.target.value))}
                  className="w-full bg-slate-950 border border-slate-700 rounded-lg px-2 py-1 text-white disabled:opacity-40"
                />
              </div>
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-2">
            <CardTitle className="text-sm">Tanimli Bolgeler ({zones.length})</CardTitle>
          </CardHeader>
          <CardContent className="space-y-2 max-h-72 overflow-y-auto">
            {zones.map((z) => (
              <div
                key={z.id}
                onClick={() => setSelectedId(z.id)}
                className={`p-2.5 rounded-xl border text-xs flex items-center justify-between gap-2 cursor-pointer transition ${
                  selectedId === z.id
                    ? "bg-slate-800/90 border-cyan-500/60"
                    : "bg-slate-950/60 border-slate-800 hover:border-slate-700"
                }`}
              >
                <div className="min-w-0">
                  <div className="flex items-center gap-2">
                    <span
                      className="w-2.5 h-2.5 rounded-full shrink-0"
                      style={{ backgroundColor: z.color_hex }}
                    />
                    <span className="font-semibold text-white truncate">{z.name}</span>
                  </div>
                  <div className="text-[11px] text-slate-400 mt-0.5 flex items-center gap-1.5">
                    <Badge variant={z.zone_type === "exclusion" ? "amber" : "secondary"}>
                      {ZONE_TYPE_META[z.zone_type]?.short || z.zone_type}
                    </Badge>
                    <span>{z.polygon.length} kose</span>
                  </div>
                </div>
                <Button
                  size="sm"
                  variant="ghost"
                  onClick={(e) => {
                    e.stopPropagation();
                    handleDeleteZone(z.id);
                  }}
                  title="Bolgeyi sil"
                >
                  <Trash2 className="w-3.5 h-3.5 text-rose-400" />
                </Button>
              </div>
            ))}

            {selectedZone && (
              <div className="pt-2 mt-2 border-t border-slate-800 space-y-2 text-xs">
                <div className="text-[11px] font-semibold text-cyan-300">
                  Secili Bolgeyi Duzenle
                </div>
                <input
                  type="text"
                  value={selectedZone.name}
                  onChange={(e) => updateSelectedZone({ name: e.target.value })}
                  className="w-full bg-slate-950 border border-slate-700 rounded-lg px-2 py-1 text-white"
                />
                <select
                  value={selectedZone.zone_type}
                  onChange={(e) => {
                    const nextType = e.target.value as ZoneType;
                    updateSelectedZone({
                      zone_type: nextType,
                      color_hex: ZONE_TYPE_META[nextType].defaultColor,
                      capacity_alert: nextType === "exclusion" ? 0 : selectedZone.capacity_alert || 4,
                    });
                  }}
                  className="w-full bg-slate-950 border border-slate-700 rounded-lg px-2 py-1 text-white"
                >
                  <option value="table">Masa Poligonu (table)</option>
                  <option value="exclusion">Bar / Personel Dislama (exclusion)</option>
                  <option value="market">Reyon / Kuyruk (market)</option>
                </select>
              </div>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
