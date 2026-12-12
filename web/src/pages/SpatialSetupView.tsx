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

type ToolMode = "none" | "polygon" | "door" | "anchor";

export function SpatialSetupView({ cameraId, snapshotUrl, onSaved }: SpatialSetupViewProps) {
  const [profile, setProfile] = useState<BusinessProfile>("cafe");
  const [regions, setRegions] = useState<RegionConfig[]>([]);
  const [doorLine, setDoorLine] = useState<DoorLineConfig | null>(null);
  const [checkoutAnchor, setCheckoutAnchor] = useState<[number, number] | null>(null);
  const [tool, setTool] = useState<ToolMode>("none");
  const [draftPts, setDraftPts] = useState<[number, number][]>([]);
  const [newName, setNewName] = useState("Yeni Bölge");
  const [newKind, setNewKind] = useState<RegionKind>("table");
  const [msg, setMsg] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const svgRef = useRef<SVGSVGElement | null>(null);

  useEffect(() => {
    api
      .getLayout(cameraId)
      .then((l) => {
        setProfile(l.profile);
        setRegions(l.regions);
        setDoorLine(l.door_line);
        setCheckoutAnchor(l.settings.checkout_anchor);
        setNewKind(l.profile === "market" ? "aisle" : "table");
        setNewName(l.profile === "market" ? `Reyon ${l.regions.length + 1}` : `Masa ${l.regions.length + 1}`);
      })
      .catch((e) => setMsg(e.message));
  }, [cameraId]);

  function handleSvgClick(e: MouseEvent) {
    if (tool === "none" || !svgRef.current) return;
    const rect = svgRef.current.getBoundingClientRect();
    const nx = Number(Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width)).toFixed(4));
    const ny = Number(Math.min(1, Math.max(0, (e.clientY - rect.top) / rect.height)).toFixed(4));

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
        color_hex: "#4B5882",
      });
      setDraftPts([]);
      setTool("none");
      setMsg("Kapı giriş/çıkış çizgisi oluşturuldu.");
      return;
    }
    setDraftPts(next);
  }

  function finishPolygon() {
    if (draftPts.length < 3) return;
    const id = `${newKind}_${Date.now().toString().slice(-4)}`;
    const color =
      newKind === "exclusion" ? "#8B5CF6" : newKind === "table" ? "#10B981" : "#4B5882";
    setRegions([
      ...regions,
      {
        id,
        name: newName.trim() || id,
        category: newKind === "exclusion" ? "Personel" : "Analiz Bölgesi",
        kind: newKind,
        color_hex: color,
        capacity_alert: 4,
        polygon: draftPts,
      },
    ]);
    setDraftPts([]);
    setTool("none");
  }

  async function saveAll(andReanalyze = false) {
    setBusy(true);
    setMsg(null);
    try {
      await api.saveLayout(cameraId, { profile, regions, door_line: doorLine });
      const settings = await api.getSettings(cameraId);
      await api.saveSettings(cameraId, { ...settings, checkout_anchor: checkoutAnchor });
      if (andReanalyze) {
        await api.reanalyze(cameraId);
        setMsg(
          regions.length === 0
            ? "Bölgeler sıfırlandı ve Otomatik Alan Keşfi ile video yeniden analiz edildi!"
            : "Bölgeler kaydedildi ve video yeniden analiz edildi!"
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
            <button
              class={`btn btn-sm ${tool === "anchor" ? "btn-primary" : "btn-outline"}`}
              onClick={() => setTool(tool === "anchor" ? "none" : "anchor")}
            >
              📍 Kasa Çıpası Koy
            </button>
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
            style={{
              position: "absolute",
              inset: 0,
              width: "100%",
              height: "100%",
              cursor: tool !== "none" ? "crosshair" : "default",
            }}
          >
            {regions.map((r) => (
              <g key={r.id}>
                <polygon
                  points={r.polygon.map(([x, y]) => `${x * 1000},${y * 562}`).join(" ")}
                  fill={r.color_hex}
                  fill-opacity="0.22"
                  stroke={r.color_hex}
                  stroke-width="3"
                />
                <text
                  x={r.polygon[0][0] * 1000 + 8}
                  y={r.polygon[0][1] * 562 + 18}
                  fill="#FFFFFF"
                  font-size="13"
                  font-weight="700"
                >
                  {r.name}
                </text>
              </g>
            ))}

            {doorLine?.enabled && (
              <line
                x1={doorLine.start[0] * 1000}
                y1={doorLine.start[1] * 562}
                x2={doorLine.end[0] * 1000}
                y2={doorLine.end[1] * 562}
                stroke="#F59E0B"
                stroke-width="4"
              />
            )}

            {checkoutAnchor && (
              <circle
                cx={checkoutAnchor[0] * 1000}
                cy={checkoutAnchor[1] * 562}
                r="10"
                fill="#4B5882"
                stroke="#FFFFFF"
                stroke-width="3"
              />
            )}

            {draftPts.length > 0 && (
              <polyline
                points={draftPts.map(([x, y]) => `${x * 1000},${y * 562}`).join(" ")}
                fill="none"
                stroke="#10B981"
                stroke-width="3"
                stroke-dasharray="6 4"
              />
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
          {regions.map((r) => (
            <div
              key={r.id}
              style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                padding: "8px 10px",
                borderRadius: "9px",
                background: "var(--bg-subtle)",
                border: "1px solid var(--border-subtle)",
              }}
            >
              <div>
                <div style={{ fontWeight: 600, fontSize: "12.5px" }}>{r.name}</div>
                <div class="mono-code" style={{ fontSize: "10.5px", color: "var(--text-muted)" }}>
                  {r.kind.toUpperCase()} · {r.polygon.length} köşe
                </div>
              </div>
              <button
                class="btn btn-sm btn-danger-soft"
                onClick={() => setRegions(regions.filter((x) => x.id !== r.id))}
              >
                Sil
              </button>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
