import { useEffect, useRef, useState } from "preact/hooks";
import {
  api,
  type BusinessProfile,
  type DoorLineConfig,
  type RegionConfig,
  type RegionKind,
} from "../api/client";

interface SpatialSetupViewProps {
  cameraId: string;
  snapshotUrl: string;
  onSaved: () => void;
}

type ToolMode = "none" | "polygon" | "door" | "anchor" | "homography";

type DragState =
  | { type: "vertex"; regionId: string; idx: number }
  | {
      type: "polygon";
      regionId: string;
      startNorm: [number, number];
      origPoly: [number, number][];
    }
  | { type: "door"; endpoint: "start" | "end" }
  | { type: "anchor" }
  | { type: "homography"; idx: number };

function clamp01(v: number): number {
  return Number(Math.min(1, Math.max(0, v)).toFixed(4));
}

function kindColor(kind: RegionKind): string {
  return kind === "exclusion" ? "#8B5CF6" : kind === "table" ? "#10B981" : "#4B5882";
}

function kindCategory(kind: RegionKind): string {
  return kind === "exclusion" ? "Personel" : kind === "table" ? "Masa" : "Reyon / Koridor";
}

export function SpatialSetupView({ cameraId, snapshotUrl, onSaved }: SpatialSetupViewProps) {
  const [profile, setProfile] = useState<BusinessProfile>("cafe");
  const [regions, setRegions] = useState<RegionConfig[]>([]);
  const [doorLine, setDoorLine] = useState<DoorLineConfig | null>(null);
  const [checkoutAnchor, setCheckoutAnchor] = useState<[number, number] | null>(null);
  const [homographyQuad, setHomographyQuad] = useState<[number, number][] | null>(null);
  const [tool, setTool] = useState<ToolMode>("none");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [drag, setDrag] = useState<DragState | null>(null);
  const [draftPts, setDraftPts] = useState<[number, number][]>([]);
  const [newName, setNewName] = useState("Yeni Bölge");
  const [newKind, setNewKind] = useState<RegionKind>("table");
  const [msg, setMsg] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const suppressNextClickRef = useRef(false);

  useEffect(() => {
    api
      .getLayout(cameraId)
      .then((l) => {
        setProfile(l.profile);
        setRegions(l.regions);
        setDoorLine(l.door_line);
        setCheckoutAnchor(l.settings.checkout_anchor);
        setHomographyQuad(
          Array.isArray(l.settings.homography_quad) && l.settings.homography_quad.length === 4
            ? l.settings.homography_quad
            : null
        );
        setSelectedId(l.regions[0]?.id ?? null);
        setNewKind(l.profile === "market" ? "aisle" : "table");
        setNewName(l.profile === "market" ? `Reyon ${l.regions.length + 1}` : `Masa ${l.regions.length + 1}`);
      })
      .catch((e) => setMsg(e.message));
  }, [cameraId]);

  function clientToNorm(clientX: number, clientY: number): [number, number] {
    if (!svgRef.current) return [0.5, 0.5];
    const rect = svgRef.current.getBoundingClientRect();
    const nx = clamp01((clientX - rect.left) / Math.max(1, rect.width));
    const ny = clamp01((clientY - rect.top) / Math.max(1, rect.height));
    return [nx, ny];
  }

  function handleSvgClick(e: MouseEvent) {
    if (suppressNextClickRef.current) {
      suppressNextClickRef.current = false;
      return;
    }
    if (tool === "none" || !svgRef.current) return;
    const [nx, ny] = clientToNorm(e.clientX, e.clientY);

    if (tool === "anchor") {
      setCheckoutAnchor([nx, ny]);
      setTool("none");
      setMsg("Kasa çıpası yerleştirildi. Kalıcı olması için Kaydet'e basın.");
      return;
    }

    const next = [...draftPts, [nx, ny] as [number, number]];
    if (tool === "door" && next.length === 2) {
      setDoorLine({
        enabled: true,
        name: "Ana Giriş Kapısı",
        start: next[0],
        end: next[1],
        in_direction: "left",
        color_hex: "#F59E0B",
      });
      setDraftPts([]);
      setTool("none");
      setMsg("Kapı giriş/çıkış çizgisi oluşturuldu. Uçları sürükleyebilir veya Giriş Yönünü çevirebilirsiniz.");
      return;
    }
    if (tool === "homography" && next.length === 4) {
      setHomographyQuad(next);
      setDraftPts([]);
      setTool("none");
      setMsg("4 noktalı zemin homografi kalibrasyonu oluşturuldu. Köşeleri sürükleyip Kaydet'e basın.");
      return;
    }
    setDraftPts(next);
  }

  function startDrag(e: PointerEvent, nextDrag: DragState) {
    if (tool !== "none" || e.button !== 0 || !svgRef.current) return;
    e.stopPropagation();
    e.preventDefault();
    try {
      svgRef.current.setPointerCapture(e.pointerId);
    } catch {
      // ignore if capture unavailable
    }
    suppressNextClickRef.current = true;
    setDrag(nextDrag);
  }

  function handleSvgPointerMove(e: PointerEvent) {
    if (!drag || !svgRef.current) return;
    const [nx, ny] = clientToNorm(e.clientX, e.clientY);

    if (drag.type === "vertex") {
      setRegions((prev) =>
        prev.map((r) => {
          if (r.id !== drag.regionId) return r;
          const poly = r.polygon.map((pt, i) => (i === drag.idx ? ([nx, ny] as [number, number]) : pt));
          return { ...r, polygon: poly };
        })
      );
    } else if (drag.type === "polygon") {
      const dxRaw = nx - drag.startNorm[0];
      const dyRaw = ny - drag.startNorm[1];
      const minX = Math.min(...drag.origPoly.map((p) => p[0]));
      const maxX = Math.max(...drag.origPoly.map((p) => p[0]));
      const minY = Math.min(...drag.origPoly.map((p) => p[1]));
      const maxY = Math.max(...drag.origPoly.map((p) => p[1]));
      const dx = Math.max(-minX, Math.min(1 - maxX, dxRaw));
      const dy = Math.max(-minY, Math.min(1 - maxY, dyRaw));
      setRegions((prev) =>
        prev.map((r) => {
          if (r.id !== drag.regionId) return r;
          return {
            ...r,
            polygon: drag.origPoly.map(([px, py]) => [clamp01(px + dx), clamp01(py + dy)] as [number, number]),
          };
        })
      );
    } else if (drag.type === "door") {
      setDoorLine((prev) => {
        if (!prev) return prev;
        return drag.endpoint === "start" ? { ...prev, start: [nx, ny] } : { ...prev, end: [nx, ny] };
      });
    } else if (drag.type === "anchor") {
      setCheckoutAnchor([nx, ny]);
    } else if (drag.type === "homography") {
      setHomographyQuad((prev) =>
        prev ? prev.map((pt, i) => (i === drag.idx ? ([nx, ny] as [number, number]) : pt)) : prev
      );
    }
  }

  function endDrag(e?: PointerEvent) {
    if (!drag) return;
    if (e && svgRef.current) {
      try {
        if (svgRef.current.hasPointerCapture(e.pointerId)) {
          svgRef.current.releasePointerCapture(e.pointerId);
        }
      } catch {
        // ignore
      }
    }
    setDrag(null);
  }

  function insertVertex(regionId: string, afterIdx: number, pt: [number, number]) {
    setRegions((prev) =>
      prev.map((r) => {
        if (r.id !== regionId) return r;
        const poly = [...r.polygon];
        poly.splice(afterIdx + 1, 0, [clamp01(pt[0]), clamp01(pt[1])]);
        return { ...r, polygon: poly };
      })
    );
    setMsg("Yeni köşe eklendi. Sürükleyerek ince ayar yapabilirsiniz.");
  }

  function removeVertex(regionId: string, idx: number) {
    setRegions((prev) =>
      prev.map((r) => {
        if (r.id !== regionId || r.polygon.length <= 3) return r;
        return { ...r, polygon: r.polygon.filter((_, i) => i !== idx) };
      })
    );
  }

  function nudgeVertex(regionId: string, idx: number, dx: number, dy: number) {
    setRegions((prev) =>
      prev.map((r) => {
        if (r.id !== regionId) return r;
        const poly = r.polygon.map((pt, i) =>
          i === idx ? ([clamp01(pt[0] + dx), clamp01(pt[1] + dy)] as [number, number]) : pt
        );
        return { ...r, polygon: poly };
      })
    );
  }

  function updateRegionField(regionId: string, patch: Partial<RegionConfig>) {
    setRegions((prev) =>
      prev.map((r) => (r.id === regionId ? { ...r, ...patch } : r))
    );
  }

  function flipDoorDirection() {
    setDoorLine((prev) => {
      if (!prev) return prev;
      const nextDir = prev.in_direction === "right" ? "left" : "right";
      return { ...prev, in_direction: nextDir };
    });
    setMsg("Kapı giriş yönü ters çevrildi. Değişikliği uygulamak için Kaydet & Yeniden Analiz Et'e basın.");
  }

  function finishPolygon() {
    if (draftPts.length < 3) return;
    const id = `${newKind}_${Date.now().toString().slice(-4)}`;
    const color = kindColor(newKind);
    setRegions([
      ...regions,
      {
        id,
        name: newName.trim() || id,
        category: kindCategory(newKind),
        kind: newKind,
        color_hex: color,
        capacity_alert: 4,
        polygon: draftPts,
      },
    ]);
    setSelectedId(id);
    setDraftPts([]);
    setTool("none");
    setMsg("Poligon oluşturuldu. Köşelerini sürükleyerek düzenleyebilirsiniz.");
  }

  async function saveAll(andReanalyze = false) {
    setBusy(true);
    setMsg(null);
    try {
      await api.saveLayout(cameraId, { profile, regions, door_line: doorLine });
      const settings = await api.getSettings(cameraId);
      await api.saveSettings(cameraId, {
        ...settings,
        checkout_anchor: checkoutAnchor,
        homography_quad: homographyQuad,
      });
      if (andReanalyze) {
        await api.reanalyze(cameraId);
        setMsg(
          regions.length === 0
            ? "Bölgeler sıfırlandı ve Otomatik Alan Keşfi ile video yeniden analiz edildi!"
            : "Bölgeler ve kapı çizgisi kaydedildi, video yeniden analiz edildi!"
        );
      } else {
        setMsg("Mekân bölgeleri, kapı çizgisi ve kasa çıpası kaydedildi.");
      }
      onSaved();
    } catch (err) {
      setMsg(err instanceof Error ? err.message : "Kaydetme hatası.");
    } finally {
      setBusy(false);
    }
  }

  // Compute visual IN-direction arrow for the door line (matches DoorLineCounter normal)
  let doorArrow: { mx: number; my: number; tx: number; ty: number } | null = null;
  if (doorLine?.enabled) {
    const x1 = doorLine.start[0] * 1000;
    const y1 = doorLine.start[1] * 562;
    const x2 = doorLine.end[0] * 1000;
    const y2 = doorLine.end[1] * 562;
    const dx = x2 - x1;
    const dy = y2 - y1;
    const len = Math.max(1, Math.hypot(dx, dy));
    let nx = dy / len;
    let ny = -dx / len;
    if (doorLine.in_direction === "right") {
      nx = -nx;
      ny = -ny;
    }
    const mx = (x1 + x2) * 0.5;
    const my = (y1 + y2) * 0.5;
    doorArrow = { mx, my, tx: mx + nx * 36, ty: my + ny * 36 };
  }

  return (
    <div style={{ display: "grid", gridTemplateColumns: "minmax(0, 1fr) 320px", gap: "16px" }}>
      <div class="surface-card" style={{ padding: "16px", display: "flex", flexDirection: "column", gap: "12px" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "8px" }}>
          <div style={{ display: "flex", gap: "8px", flexWrap: "wrap" }}>
            <button
              class={`btn btn-sm ${tool === "polygon" ? "btn-primary" : "btn-outline"}`}
              onClick={() => {
                setDraftPts([]);
                setTool(tool === "polygon" ? "none" : "polygon");
              }}
            >
              + Yeni Poligon Çiz
            </button>
            <button
              class={`btn btn-sm ${tool === "door" ? "btn-primary" : "btn-outline"}`}
              onClick={() => {
                setDraftPts([]);
                setTool(tool === "door" ? "none" : "door");
              }}
            >
              🚪 Kapı Çizgisi (2 Nokta)
            </button>
            {doorLine?.enabled && (
              <>
                <button class="btn btn-sm btn-outline" onClick={flipDoorDirection} title="Giriş yönünü ters çevir">
                  ⇄ Giriş Yönü
                </button>
                <button
                  class="btn btn-sm btn-danger-soft"
                  onClick={() => {
                    setDoorLine(null);
                    setMsg("Kapı çizgisi kaldırıldı.");
                  }}
                >
                  Kapıyı Kaldır
                </button>
              </>
            )}
            <button
              class={`btn btn-sm ${tool === "anchor" ? "btn-primary" : "btn-outline"}`}
              onClick={() => setTool(tool === "anchor" ? "none" : "anchor")}
            >
              📍 Kasa Çıpası Koy
            </button>
            <button
              class={`btn btn-sm ${tool === "homography" ? "btn-primary" : "btn-outline"}`}
              onClick={() => {
                setDraftPts([]);
                setTool(tool === "homography" ? "none" : "homography");
              }}
              title="Kuyrukta perspektif bozulmasını sıfırlamak için zeminde 4 köşe (Sol-Üst, Sağ-Üst, Sağ-Alt, Sol-Alt) işaretleyin"
            >
              📐 Zemin Homografisi (4 Nokta)
            </button>
            {homographyQuad && (
              <button
                class="btn btn-sm btn-danger-soft"
                onClick={() => {
                  setHomographyQuad(null);
                  setMsg("Zemin homografisi temizlendi.");
                }}
              >
                Homografiyi Sil
              </button>
            )}
            {tool === "polygon" && draftPts.length >= 3 && (
              <button class="btn btn-sm btn-primary" onClick={finishPolygon}>
                ✓ Poligonu Tamamla ({draftPts.length} köşe)
              </button>
            )}
          </div>

          <div style={{ display: "flex", gap: "8px" }}>
            <button class="btn btn-sm btn-outline" onClick={() => saveAll(false)} disabled={busy}>
              Kaydet
            </button>
            <button class="btn btn-sm btn-primary" onClick={() => saveAll(true)} disabled={busy}>
              Kaydet & Yeniden Analiz Et
            </button>
          </div>
        </div>

        <div style={{ fontSize: "11.5px", color: "var(--text-muted)", display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: "6px" }}>
          <span>
            {tool === "none"
              ? "Düzenlemek için bir poligona tıklayın: köşeleri sürükleyin, kenardaki + noktasına tıklayıp köşe ekleyin, köşeye çift/sağ tıklayıp silin veya içinden tutup taşıyın."
              : tool === "polygon"
                ? "Poligon köşelerini koymak için görüntüye tıklayın (en az 3 köşe), sonra 'Poligonu Tamamla'ya basın."
                : tool === "door"
                  ? "Kapı giriş/çıkış çizgisi için başlangıç ve bitiş noktasına tıklayın (yeşil ok GİRİŞ yönünü gösterir)."
                  : tool === "homography"
                    ? `Zemindeki bir dikdörtgenin 4 köşesini saat yönünde tıklayın (${draftPts.length}/4 köşe).`
                    : "Kasa çıpasını yerleştirmek için kasa başına tıklayın."}
          </span>
        </div>

        {msg && (
          <div
            style={{
              padding: "8px 12px",
              borderRadius: "9px",
              background: "var(--accent-indigo-soft)",
              color: "var(--accent-indigo)",
              fontSize: "12px",
              fontWeight: 600,
            }}
          >
            {msg}
          </div>
        )}

        <div
          style={{
            position: "relative",
            borderRadius: "12px",
            overflow: "hidden",
            border: "1px solid var(--border-subtle)",
            background: "#0F172A",
            aspectRatio: "16 / 9",
          }}
        >
          <img
            src={snapshotUrl}
            alt="Kamera Karesi"
            style={{ width: "100%", height: "100%", objectFit: "fill", pointerEvents: "none" }}
          />
          <svg
            ref={svgRef}
            viewBox="0 0 1000 562"
            preserveAspectRatio="none"
            onClick={handleSvgClick}
            onPointerMove={handleSvgPointerMove}
            onPointerUp={endDrag}
            onPointerCancel={endDrag}
            onLostPointerCapture={() => setDrag(null)}
            style={{
              position: "absolute",
              inset: 0,
              width: "100%",
              height: "100%",
              cursor: tool !== "none" ? "crosshair" : drag ? "grabbing" : "default",
              touchAction: "none",
              WebkitUserSelect: "none",
              userSelect: "none",
            }}
          >
            <defs>
              <marker id="door-in-arrow" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto">
                <path d="M0,0 L8,4 L0,8 Z" fill="#10B981" />
              </marker>
            </defs>

            {regions.map((r) => {
              const isSelected = r.id === selectedId && tool === "none";
              const pts = r.polygon;
              return (
                <g key={r.id}>
                  <polygon
                    points={pts.map(([x, y]) => `${x * 1000},${y * 562}`).join(" ")}
                    fill={r.color_hex}
                    fill-opacity={isSelected ? "0.32" : "0.20"}
                    stroke={isSelected ? "#FFFFFF" : r.color_hex}
                    stroke-width={isSelected ? "3.5" : "2.5"}
                    stroke-dasharray={isSelected ? "7 3" : undefined}
                    style={{ cursor: tool === "none" ? (drag ? "grabbing" : "grab") : "crosshair" }}
                    onPointerDown={(e) => {
                      if (tool !== "none") return;
                      setSelectedId(r.id);
                      const norm = clientToNorm(e.clientX, e.clientY);
                      startDrag(e, {
                        type: "polygon",
                        regionId: r.id,
                        startNorm: norm,
                        origPoly: pts.map((p) => [p[0], p[1]]),
                      });
                    }}
                  />
                  {pts.length > 0 && (
                    <text
                      x={pts[0][0] * 1000 + 8}
                      y={pts[0][1] * 562 + 18}
                      fill="#FFFFFF"
                      font-size="13"
                      font-weight="700"
                      style={{ pointerEvents: "none" }}
                    >
                      {r.name}
                    </text>
                  )}

                  {/* Interactive Edge Midpoint (+) & Draggable Vertex Handles for Selected Polygon */}
                  {isSelected &&
                    pts.map((pt, i) => {
                      const nextPt = pts[(i + 1) % pts.length];
                      const mx = ((pt[0] + nextPt[0]) * 0.5) * 1000;
                      const my = ((pt[1] + nextPt[1]) * 0.5) * 562;
                      return (
                        <g
                          key={`mid-${r.id}-${i}`}
                          style={{ cursor: "copy" }}
                          onPointerDown={(e) => {
                            e.stopPropagation();
                            e.preventDefault();
                            suppressNextClickRef.current = true;
                            insertVertex(r.id, i, [(pt[0] + nextPt[0]) * 0.5, (pt[1] + nextPt[1]) * 0.5]);
                          }}
                        >
                          <circle cx={mx} cy={my} r="6.5" fill="#0F172A" fill-opacity="0.82" stroke="#E2E8F0" stroke-width="1.5" />
                          <text x={mx} y={my + 3.5} text-anchor="middle" fill="#FFFFFF" font-size="10" font-weight="700" style={{ pointerEvents: "none" }}>
                            +
                          </text>
                        </g>
                      );
                    })}

                  {isSelected &&
                    pts.map((pt, i) => (
                      <circle
                        key={`v-${r.id}-${i}`}
                        cx={pt[0] * 1000}
                        cy={pt[1] * 562}
                        r="8"
                        fill="#FFFFFF"
                        stroke={r.color_hex}
                        stroke-width="3"
                        tabIndex={0}
                        role="button"
                        aria-label={`${r.name} köşe ${i + 1}. Taşımak için sürükleyin veya yön tuşlarını kullanın.`}
                        style={{ cursor: drag ? "grabbing" : "grab", outline: "none" }}
                        onPointerDown={(e) => startDrag(e, { type: "vertex", regionId: r.id, idx: i })}
                        onDblClick={(e) => {
                          e.stopPropagation();
                          removeVertex(r.id, i);
                        }}
                        onContextMenu={(e) => {
                          e.preventDefault();
                          e.stopPropagation();
                          removeVertex(r.id, i);
                        }}
                        onKeyDown={(e) => {
                          const step = e.shiftKey ? 0.02 : 0.005;
                          if (e.key === "ArrowLeft") { e.preventDefault(); nudgeVertex(r.id, i, -step, 0); }
                          else if (e.key === "ArrowRight") { e.preventDefault(); nudgeVertex(r.id, i, step, 0); }
                          else if (e.key === "ArrowUp") { e.preventDefault(); nudgeVertex(r.id, i, 0, -step); }
                          else if (e.key === "ArrowDown") { e.preventDefault(); nudgeVertex(r.id, i, 0, step); }
                          else if (e.key === "Delete" || e.key === "Backspace") { e.preventDefault(); removeVertex(r.id, i); }
                        }}
                      />
                    ))}
                </g>
              );
            })}

            {doorLine?.enabled && (
              <g>
                <line
                  x1={doorLine.start[0] * 1000}
                  y1={doorLine.start[1] * 562}
                  x2={doorLine.end[0] * 1000}
                  y2={doorLine.end[1] * 562}
                  stroke="#F59E0B"
                  stroke-width="4.5"
                />
                {doorArrow && (
                  <>
                    <line
                      x1={doorArrow.mx}
                      y1={doorArrow.my}
                      x2={doorArrow.tx}
                      y2={doorArrow.ty}
                      stroke="#10B981"
                      stroke-width="3.5"
                      marker-end="url(#door-in-arrow)"
                    />
                    <text
                      x={doorArrow.tx + 6}
                      y={doorArrow.ty + 4}
                      fill="#10B981"
                      font-size="12"
                      font-weight="700"
                      style={{ pointerEvents: "none" }}
                    >
                      GİRİŞ
                    </text>
                  </>
                )}
                {(["start", "end"] as const).map((ep) => {
                  const pt = doorLine[ep];
                  return (
                    <circle
                      key={`door-${ep}`}
                      cx={pt[0] * 1000}
                      cy={pt[1] * 562}
                      r="8.5"
                      fill="#FEF3C7"
                      stroke="#F59E0B"
                      stroke-width="3"
                      style={{ cursor: tool === "none" ? (drag ? "grabbing" : "grab") : "crosshair" }}
                      onPointerDown={(e) => startDrag(e, { type: "door", endpoint: ep })}
                    />
                  );
                })}
              </g>
            )}

            {homographyQuad && homographyQuad.length === 4 && (
              <g>
                <polygon
                  points={homographyQuad.map(([x, y]) => `${x * 1000},${y * 562}`).join(" ")}
                  fill="#06B6D4"
                  fill-opacity="0.14"
                  stroke="#06B6D4"
                  stroke-width="2.5"
                  stroke-dasharray="8 4"
                />
                {homographyQuad.map((pt, i) => (
                  <g key={`hom-${i}`}>
                    <circle
                      cx={pt[0] * 1000}
                      cy={pt[1] * 562}
                      r="7.5"
                      fill="#CFFAFE"
                      stroke="#06B6D4"
                      stroke-width="2.5"
                      style={{ cursor: tool === "none" ? (drag ? "grabbing" : "grab") : "crosshair" }}
                      onPointerDown={(e) => startDrag(e, { type: "homography", idx: i })}
                    />
                    <text
                      x={pt[0] * 1000 + 10}
                      y={pt[1] * 562 - 6}
                      fill="#67E8F9"
                      font-size="11"
                      font-weight="700"
                      style={{ pointerEvents: "none" }}
                    >
                      H{i + 1}
                    </text>
                  </g>
                ))}
              </g>
            )}

            {checkoutAnchor && (
              <circle
                cx={checkoutAnchor[0] * 1000}
                cy={checkoutAnchor[1] * 562}
                r="10"
                fill="#4B5882"
                stroke="#FFFFFF"
                stroke-width="3"
                style={{ cursor: tool === "none" ? (drag ? "grabbing" : "grab") : "crosshair" }}
                onPointerDown={(e) => startDrag(e, { type: "anchor" })}
              />
            )}

            {draftPts.length > 0 && (
              <g>
                <polyline
                  points={draftPts.map(([x, y]) => `${x * 1000},${y * 562}`).join(" ")}
                  fill="none"
                  stroke="#10B981"
                  stroke-width="3"
                  stroke-dasharray="6 4"
                />
                {draftPts.map((pt, i) => (
                  <circle key={`draft-${i}`} cx={pt[0] * 1000} cy={pt[1] * 562} r="6" fill="#10B981" stroke="#FFFFFF" stroke-width="2" />
                ))}
              </g>
            )}
          </svg>
        </div>
      </div>

      {/* Right Configuration Column */}
      <div class="surface-card" style={{ padding: "16px", display: "flex", flexDirection: "column", gap: "12px" }}>
        <h4 style={{ fontSize: "14px", fontWeight: 700 }}>Senaryo & Bölge Listesi</h4>
        <div>
          <label class="metric-label">İşletme Profili</label>
          <select
            class="select-ctrl"
            value={profile}
            onChange={(e) => setProfile((e.target as HTMLSelectElement).value as BusinessProfile)}
          >
            <option value="cafe">Kafe / Restoran</option>
            <option value="market">Market / Perakende</option>
          </select>
        </div>

        <div style={{ borderTop: "1px solid var(--divider)", paddingTop: "10px" }}>
          <label class="metric-label">Yeni Çizilecek Bölge Adı & Tipi</label>
          <input
            class="input-ctrl"
            style={{ marginTop: "4px" }}
            value={newName}
            onInput={(e) => setNewName((e.target as HTMLInputElement).value)}
          />
          <select
            class="select-ctrl"
            style={{ marginTop: "6px" }}
            value={newKind}
            onChange={(e) => setNewKind((e.target as HTMLSelectElement).value as RegionKind)}
          >
            <option value="table">Masa (3-Durumlu Kafe)</option>
            <option value="aisle">Reyon / Koridor (Market)</option>
            <option value="exclusion">Personel / Bar Dışlama</option>
          </select>
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: "6px", marginTop: "6px" }}>
          {regions.map((r) => {
            const isSelected = r.id === selectedId;
            return (
              <div
                key={r.id}
                onClick={() => {
                  setTool("none");
                  setSelectedId(r.id);
                }}
                style={{
                  display: "flex",
                  flexDirection: "column",
                  gap: "6px",
                  padding: "8px 10px",
                  borderRadius: "9px",
                  background: isSelected ? "var(--accent-indigo-soft)" : "var(--bg-subtle)",
                  border: isSelected ? "1.5px solid var(--accent-indigo)" : "1px solid var(--border-subtle)",
                  cursor: "pointer",
                }}
              >
                <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "8px" }}>
                  <div style={{ display: "flex", alignItems: "center", gap: "6px", minWidth: 0, flex: 1 }}>
                    <span style={{ width: "9px", height: "9px", borderRadius: "50%", background: r.color_hex, flexShrink: 0 }} />
                    <div style={{ fontWeight: 600, fontSize: "12.5px", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                      {r.name}
                    </div>
                  </div>
                  <button
                    class="btn btn-sm btn-danger-soft"
                    onClick={(e) => {
                      e.stopPropagation();
                      setRegions(regions.filter((x) => x.id !== r.id));
                      if (selectedId === r.id) setSelectedId(null);
                    }}
                  >
                    Sil
                  </button>
                </div>

                <div class="mono-code" style={{ fontSize: "10.5px", color: "var(--text-muted)" }}>
                  {r.kind.toUpperCase()} · {r.polygon.length} köşe {isSelected ? "· Düzenleniyor" : ""}
                </div>

                {isSelected && (
                  <div
                    style={{ display: "flex", flexDirection: "column", gap: "5px", marginTop: "2px" }}
                    onClick={(e) => e.stopPropagation()}
                  >
                    <input
                      class="input-ctrl"
                      value={r.name}
                      aria-label="Bölge adını düzenle"
                      onInput={(e) => updateRegionField(r.id, { name: (e.target as HTMLInputElement).value })}
                    />
                    <select
                      class="select-ctrl"
                      value={r.kind}
                      aria-label="Bölge tipini düzenle"
                      onChange={(e) => {
                        const nextKind = (e.target as HTMLSelectElement).value as RegionKind;
                        updateRegionField(r.id, {
                          kind: nextKind,
                          color_hex: kindColor(nextKind),
                          category: kindCategory(nextKind),
                        });
                      }}
                    >
                      <option value="table">Masa (3-Durumlu Kafe)</option>
                      <option value="aisle">Reyon / Koridor (Market)</option>
                      <option value="exclusion">Personel / Bar Dışlama</option>
                    </select>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
