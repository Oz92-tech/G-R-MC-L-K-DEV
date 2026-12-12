import { useEffect, useState } from "preact/hooks";
import { api, type SensorHubSnapshot, type SpatialSnapshot } from "../api/client";
import { fmt2 } from "../utils/format";

interface SensorHubViewProps {
  cameraId: string;
  snapshot: SpatialSnapshot | null;
  sensors: SensorHubSnapshot | null;
  onRefresh: () => void;
}

interface SimStep {
  time: string;
  entriesDelta: number;
  exitsDelta: number;
  tableLoadGrams: number;
  waiterCall: boolean;
  queuePressure: number;
  eventTitle: string;
  actuatorOutput: string;
  tone: "emerald" | "indigo" | "amber" | "coral";
}

const CAFE_STEPS: SimStep[] = [
  { time: "09:00", entriesDelta: 2, exitsDelta: 0, tableLoadGrams: 0, waiterCall: false, queuePressure: 1, eventTitle: "Açılış — Salon Müsait", actuatorOutput: "Masa LED → YEŞİL (Müsait)", tone: "emerald" },
  { time: "10:00", entriesDelta: 3, exitsDelta: 1, tableLoadGrams: 185, waiterCall: false, queuePressure: 2, eventTitle: "Sabah Kahvesi — Oturum Başladı", actuatorOutput: "Masa LED → MAVİ (Dolu)", tone: "indigo" },
  { time: "11:00", entriesDelta: 4, exitsDelta: 2, tableLoadGrams: 290, waiterCall: false, queuePressure: 3, eventTitle: "Artan Müşteri Trafiği", actuatorOutput: "Masa LED → MAVİ (Dolu)", tone: "indigo" },
  { time: "12:00", entriesDelta: 5, exitsDelta: 1, tableLoadGrams: 360, waiterCall: true, queuePressure: 5, eventTitle: "Öğle Zirvesi — Garson Çağrısı", actuatorOutput: "Masa LED → KIRMIZI (Servis Bekliyor)", tone: "coral" },
  { time: "13:00", entriesDelta: 4, exitsDelta: 3, tableLoadGrams: 310, waiterCall: false, queuePressure: 4, eventTitle: "Servis Tamamlandı", actuatorOutput: "Masa LED → MAVİ (Dolu)", tone: "indigo" },
  { time: "14:00", entriesDelta: 2, exitsDelta: 4, tableLoadGrams: 215, waiterCall: false, queuePressure: 2, eventTitle: "Müşteri Kalktı — Masada Fincan Kaldı", actuatorOutput: "Masa LED → SARI (Temizlenmeli)", tone: "amber" },
  { time: "15:00", entriesDelta: 3, exitsDelta: 2, tableLoadGrams: 0, waiterCall: false, queuePressure: 2, eventTitle: "Masa Temizlendi — Yeni Müşteri Hazır", actuatorOutput: "Masa LED → YEŞİL (Müsait)", tone: "emerald" },
  { time: "16:00", entriesDelta: 5, exitsDelta: 2, tableLoadGrams: 340, waiterCall: true, queuePressure: 5, eventTitle: "İkindi Yoğunluğu — Garson Çağrısı", actuatorOutput: "Masa LED → KIRMIZI (Servis Bekliyor)", tone: "coral" },
  { time: "17:00", entriesDelta: 6, exitsDelta: 3, tableLoadGrams: 410, waiterCall: false, queuePressure: 6, eventTitle: "Gün İçi Pik Doluluk", actuatorOutput: "Masa LED → MAVİ (Dolu)", tone: "indigo" },
  { time: "18:00", entriesDelta: 3, exitsDelta: 5, tableLoadGrams: 195, waiterCall: false, queuePressure: 3, eventTitle: "Boşalan Masada Tabak Algılandı", actuatorOutput: "Masa LED → SARI (Temizlenmeli)", tone: "amber" },
  { time: "19:00", entriesDelta: 2, exitsDelta: 4, tableLoadGrams: 0, waiterCall: false, queuePressure: 1, eventTitle: "Sakin Akşam Akışı", actuatorOutput: "Masa LED → YEŞİL (Müsait)", tone: "emerald" },
  { time: "20:00", entriesDelta: 1, exitsDelta: 3, tableLoadGrams: 0, waiterCall: false, queuePressure: 0, eventTitle: "Kapanış — Tüm Masalar Müsait", actuatorOutput: "Masa LED → YEŞİL (Müsait)", tone: "emerald" },
];

const MARKET_STEPS: SimStep[] = [
  { time: "09:00", entriesDelta: 3, exitsDelta: 1, tableLoadGrams: 0, waiterCall: false, queuePressure: 1, eventTitle: "Açılış — Akış Rahat", actuatorOutput: "Kasa Panosu → 1 Açık Kasa", tone: "emerald" },
  { time: "10:00", entriesDelta: 5, exitsDelta: 3, tableLoadGrams: 0, waiterCall: false, queuePressure: 2, eventTitle: "Sabah Alışverişi", actuatorOutput: "Kasa Panosu → 1 Açık Kasa", tone: "emerald" },
  { time: "11:00", entriesDelta: 7, exitsDelta: 4, tableLoadGrams: 0, waiterCall: false, queuePressure: 4, eventTitle: "Kuyruk Uzuyor (4 Kişi)", actuatorOutput: "Kasa Panosu → 2. Kasayı Hazırla", tone: "amber" },
  { time: "12:00", entriesDelta: 10, exitsDelta: 5, tableLoadGrams: 0, waiterCall: false, queuePressure: 7, eventTitle: "Öğle Giriş Dalgası (+10 Giriş)", actuatorOutput: "Kasa Panosu → 2. Kasayı Aç", tone: "coral" },
  { time: "13:00", entriesDelta: 8, exitsDelta: 7, tableLoadGrams: 0, waiterCall: false, queuePressure: 6, eventTitle: "Yüksek Kasa Devir Hızı", actuatorOutput: "Kasa Panosu → 2 Açık Kasa", tone: "amber" },
  { time: "14:00", entriesDelta: 4, exitsDelta: 6, tableLoadGrams: 0, waiterCall: false, queuePressure: 2, eventTitle: "Öğle Sonrası Sakinleşme", actuatorOutput: "Kasa Panosu → 1 Açık Kasa", tone: "emerald" },
  { time: "15:00", entriesDelta: 6, exitsDelta: 4, tableLoadGrams: 0, waiterCall: false, queuePressure: 4, eventTitle: "Reyon Yoğunluğu Artışı", actuatorOutput: "Kasa Panosu → 2. Kasa Beklemede", tone: "indigo" },
  { time: "16:00", entriesDelta: 9, exitsDelta: 5, tableLoadGrams: 0, waiterCall: false, queuePressure: 7, eventTitle: "İş Çıkışı Yoğunluğu", actuatorOutput: "Kasa Panosu → 2. Kasayı Aç", tone: "coral" },
  { time: "17:00", entriesDelta: 13, exitsDelta: 6, tableLoadGrams: 0, waiterCall: false, queuePressure: 10, eventTitle: "Gün İçi Pik Darboğaz (+13 Giriş)", actuatorOutput: "Kasa Panosu → 3. Kasayı Aç + Uyarı", tone: "coral" },
  { time: "18:00", entriesDelta: 9, exitsDelta: 10, tableLoadGrams: 0, waiterCall: false, queuePressure: 6, eventTitle: "Kuyruk Eriyor", actuatorOutput: "Kasa Panosu → 2 Açık Kasa", tone: "amber" },
  { time: "19:00", entriesDelta: 5, exitsDelta: 8, tableLoadGrams: 0, waiterCall: false, queuePressure: 3, eventTitle: "Dengeli Akşam Trafiği", actuatorOutput: "Kasa Panosu → 1 Açık Kasa", tone: "emerald" },
  { time: "20:00", entriesDelta: 2, exitsDelta: 5, tableLoadGrams: 0, waiterCall: false, queuePressure: 1, eventTitle: "Kapanış Öncesi Sakinlik", actuatorOutput: "Kasa Panosu → 1 Açık Kasa", tone: "emerald" },
];

/** Minimal, Venue-Focused Sensor Fusion Hub: 2 Core Sensors per Business Profile + Playable Mock Timeline. */
export function SensorHubView({ cameraId, snapshot, sensors, onRefresh }: SensorHubViewProps) {
  const [simIdx, setSimIdx] = useState(0);
  const [simPlaying, setSimPlaying] = useState(false);

  const profile = snapshot?.profile ?? "cafe";
  const isCafe = profile === "cafe";
  const targetCameraId = cameraId || snapshot?.camera_id || "";
  const firstTable = snapshot?.cafe?.tables?.[0];
  const targetTableId = firstTable?.table_id || "auto_seat_01";
  const targetTableName = firstTable?.name || "Oturma Alanı 1";

  const steps = isCafe ? CAFE_STEPS : MARKET_STEPS;
  const safeIdx = Math.min(Math.max(0, simIdx), steps.length - 1);
  const active = steps[safeIdx];

  useEffect(() => {
    setSimPlaying(false);
    setSimIdx(0);
  }, [profile, targetCameraId]);

  async function sendStepToBackend(step: SimStep) {
    if (!targetCameraId) return;
    try {
      await api.ingestSensor({
        packet_type: "door_tof",
        node_id: "esp32_door_tof_01",
        camera_id: targetCameraId,
        entries_delta: step.entriesDelta,
        exits_delta: step.exitsDelta,
        distance_mm: 620,
      });
      if (isCafe) {
        await api.ingestSensor({
          packet_type: "smart_table",
          node_id: "esp32_tbl_01",
          camera_id: targetCameraId,
          table_id: targetTableId,
          load_grams: step.tableLoadGrams,
          waiter_call: step.waiterCall,
          battery_pct: 95,
        });
      }
      onRefresh();
    } catch {
      // ignore transient errors
    }
  }

  useEffect(() => {
    if (!simPlaying) return;
    const timer = setInterval(() => {
      setSimIdx((prev) => {
        const next = prev + 1 >= steps.length ? 0 : prev + 1;
        sendStepToBackend(steps[next]);
        return next;
      });
    }, 1300);
    return () => clearInterval(timer);
  }, [simPlaying, steps, targetCameraId, targetTableId, isCafe]);

  function seekStep(idx: number) {
    const clamped = Math.min(Math.max(0, idx), steps.length - 1);
    setSimIdx(clamped);
    sendStepToBackend(steps[clamped]);
  }

  // Clean 2-series SVG timeline
  const W = 600;
  const H = 110;
  const padY = 12;
  const xOf = (i: number) => (i / Math.max(1, steps.length - 1)) * W;
  const yPrimary = (s: SimStep) => {
    const v = isCafe ? s.tableLoadGrams : s.queuePressure;
    const maxV = isCafe ? 450 : 12;
    return H - padY - (v / maxV) * (H - padY * 2);
  };
  const yDoor = (s: SimStep) => {
    const maxD = isCafe ? 8 : 15;
    return H - padY - (s.entriesDelta / maxD) * (H - padY * 2);
  };

  const primaryPath = steps.map((s, i) => `${i === 0 ? "M" : "L"} ${xOf(i).toFixed(1)} ${yPrimary(s).toFixed(1)}`).join(" ");
  const primaryArea = `${primaryPath} L ${W} ${H} L 0 ${H} Z`;
  const doorPath = steps.map((s, i) => `${i === 0 ? "M" : "L"} ${xOf(i).toFixed(1)} ${yDoor(s).toFixed(1)}`).join(" ");
  const cursorX = xOf(safeIdx);
  const cursorPct = (safeIdx / Math.max(1, steps.length - 1)) * 100;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "18px" }}>
      {/* Clean 7/5 Bento Split: Playable Sensor Timeline | 2 Focused Venue Sensors */}
      <div class="bento-split">
        {/* Left (7 cols): Interactive Mock Sensor Timeline */}
        <div class="surface-card" style={{ padding: "18px 20px", display: "flex", flexDirection: "column", gap: "14px" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "10px" }}>
            <div>
              <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
                <span class="status-pill indigo">{isCafe ? "☕ Kafe" : "🛒 Market"}</span>
                <span style={{ fontWeight: 700, fontSize: "14.5px", color: "#111827" }}>
                  Sensör Füzyon Zaman Çizelgesi (Mock Simülasyon)
                </span>
              </div>
              <p style={{ fontSize: "12px", color: "var(--text-muted)", marginTop: "4px" }}>
                Backend giriş/çıkış uçlarına bağlı simülasyon akışı — gerçek sensörler bağlandığında aynı boru hattı sıfır kod değişikliğiyle gerçek veriyi işler.
              </p>
            </div>

            <button
              class={`btn btn-sm ${simPlaying ? "btn-outline" : "btn-primary"}`}
              onClick={() => {
                if (!simPlaying) sendStepToBackend(active);
                setSimPlaying((p) => !p);
              }}
            >
              {simPlaying ? "⏸ Duraklat" : "▶ Akışı Oynat"}
            </button>
          </div>

          {/* Active Hour Event Strip */}
          <div
            style={{
              padding: "10px 12px",
              borderRadius: "10px",
              background: "var(--bg-subtle)",
              border: "1px solid var(--border-subtle)",
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              flexWrap: "wrap",
              gap: "8px",
            }}
          >
            <div style={{ display: "flex", alignItems: "center", gap: "8px", flexWrap: "wrap" }}>
              <span class="status-pill indigo mono-code">{active.time}</span>
              <span class={`status-pill ${active.tone}`}>{active.eventTitle}</span>
            </div>
            <span class="mono-code" style={{ fontSize: "11px", fontWeight: 600, color: "#334155" }}>
              Çıkış: {active.actuatorOutput}
            </span>
          </div>

          {/* 2-Series SVG Chart */}
          <div style={{ position: "relative", background: "#FAFBFD", border: "1px solid var(--border-subtle)", borderRadius: "9px", overflow: "hidden" }}>
            <svg
              viewBox={`0 0 ${W} ${H}`}
              preserveAspectRatio="none"
              style={{ width: "100%", height: "110px", display: "block", cursor: "pointer" }}
              onClick={(e) => {
                const rect = (e.currentTarget as SVGSVGElement).getBoundingClientRect();
                const ratio = Math.min(1, Math.max(0, (e.clientX - rect.left) / Math.max(1, rect.width)));
                seekStep(Math.round(ratio * (steps.length - 1)));
              }}
            >
              <defs>
                <linearGradient id="sens-grad-clean" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stop-color="#4B5882" stop-opacity="0.20" />
                  <stop offset="100%" stop-color="#4B5882" stop-opacity="0.02" />
                </linearGradient>
              </defs>
              <line x1="0" y1={H / 2} x2={W} y2={H / 2} stroke="#EEF0F5" stroke-dasharray="3 3" />
              <path d={primaryArea} fill="url(#sens-grad-clean)" />
              <path d={primaryPath} fill="none" stroke="#4B5882" stroke-width="2.2" vector-effect="non-scaling-stroke" />
              <path d={doorPath} fill="none" stroke="#10B981" stroke-width="1.8" stroke-dasharray="4 3" vector-effect="non-scaling-stroke" />
              <line x1={cursorX} y1="0" x2={cursorX} y2={H} stroke="#111827" stroke-width="1.5" vector-effect="non-scaling-stroke" />
            </svg>
            <div
              style={{
                position: "absolute",
                left: `calc(${cursorPct}% - 5px)`,
                top: `${(yPrimary(active) / H) * 110 - 5}px`,
                width: "10px",
                height: "10px",
                borderRadius: "50%",
                background: "#FFFFFF",
                border: "2.5px solid #4B5882",
                pointerEvents: "none",
              }}
            />
          </div>

          <input
            type="range"
            min={0}
            max={steps.length - 1}
            value={safeIdx}
            onInput={(e) => seekStep(Number((e.target as HTMLInputElement).value))}
            style={{ width: "100%", accentColor: "#4B5882", margin: "-4px 0 0", height: "14px", cursor: "pointer" }}
          />

          <div class="mono-code" style={{ display: "flex", justifyContent: "space-between", fontSize: "10px", color: "var(--text-faint)", marginTop: "-6px" }}>
            {steps.filter((_, i) => i % 2 === 0 || i === steps.length - 1).map((s) => (
              <span key={s.time}>{s.time}</span>
            ))}
          </div>

          <div style={{ display: "flex", justifyContent: "space-between", fontSize: "11px", color: "var(--text-muted)", flexWrap: "wrap", gap: "8px" }}>
            <div style={{ display: "flex", gap: "14px" }}>
              <span>
                <strong style={{ color: "#4B5882" }}>━</strong>{" "}
                {isCafe ? `Masa Yükü: ${fmt2(active.tableLoadGrams)} g` : `Kasa Kuyruğu: ${fmt2(active.queuePressure)} kişi`}
              </span>
              <span>
                <strong style={{ color: "#10B981" }}>┄</strong> Kapı Giriş: +{active.entriesDelta} / Çıkış: -{active.exitsDelta}
              </span>
            </div>
            <span>İşlenen Paket: <strong>{sensors?.packets_received ?? 0}</strong></span>
          </div>
        </div>

        {/* Right (5 cols): ONLY 2 Focused, Logical Sensors for This Venue */}
        <div style={{ display: "flex", flexDirection: "column", gap: "14px" }}>
          {/* Sensor 1 (Shared): Door Laser Counter */}
          <div class="surface-card" style={{ padding: "16px 18px", display: "flex", flexDirection: "column", gap: "8px" }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <span style={{ fontWeight: 700, fontSize: "13.5px" }}>🚪 1. Kapı Lazer Kişi Sayacı (ToF)</span>
              <span class="status-pill emerald">Giriş Kanalı</span>
            </div>
            <p style={{ fontSize: "12px", color: "var(--text-muted)", lineHeight: 1.45 }}>
              Kapı eşiğinden geçen kişilerin giriş/çıkış yönünü sayar ve kamera sayımı ile ağırlıklı füzyon yaparak içerideki net kişi sayısını doğrular.
            </p>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: "8px", marginTop: "4px" }}>
              <div style={{ background: "var(--bg-subtle)", padding: "8px 10px", borderRadius: "8px" }}>
                <div class="metric-label">Kamera</div>
                <div class="tabular-nums" style={{ fontWeight: 700, fontSize: "15px" }}>
                  {fmt2(snapshot?.door_counter.camera_entries ?? 0)}
                </div>
              </div>
              <div style={{ background: "var(--bg-subtle)", padding: "8px 10px", borderRadius: "8px" }}>
                <div class="metric-label">Lazer ToF</div>
                <div class="tabular-nums" style={{ fontWeight: 700, fontSize: "15px" }}>
                  {fmt2(snapshot?.door_counter.sensor_tof_entries ?? 0)}
                </div>
              </div>
              <div style={{ background: "var(--bg-subtle)", padding: "8px 10px", borderRadius: "8px" }}>
                <div class="metric-label">Füzyon Net</div>
                <div class="tabular-nums" style={{ fontWeight: 700, fontSize: "15px", color: "var(--accent-indigo)" }}>
                  {fmt2(snapshot?.door_counter.fused_entries ?? 0)}
                </div>
              </div>
            </div>
          </div>

          {/* Sensor 2 (Venue-Specific): Smart Table (Cafe) OR Checkout Sign Actuator (Market) */}
          {isCafe ? (
            <div class="surface-card" style={{ padding: "16px 18px", display: "flex", flexDirection: "column", gap: "8px" }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <span style={{ fontWeight: 700, fontSize: "13.5px" }}>🍽️ 2. Akıllı Masa Ağırlık &amp; Çağrı</span>
                <span class="status-pill indigo">Kafe Özel</span>
              </div>
              <p style={{ fontSize: "12px", color: "var(--text-muted)", lineHeight: 1.45 }}>
                <strong>{targetTableName}</strong> üzerindeki tabak/fincan ağırlığını ve garson çağrı butonunu okuyup masa durum LED'ini (Yeşil / Sarı / Kırmızı) otomatik yönetir.
              </p>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "8px", marginTop: "4px" }}>
                <div style={{ background: "var(--bg-subtle)", padding: "8px 10px", borderRadius: "8px" }}>
                  <div class="metric-label">Anlık Yük</div>
                  <div class="tabular-nums" style={{ fontWeight: 700, fontSize: "15px" }}>
                    {fmt2(active.tableLoadGrams)} g
                  </div>
                </div>
                <div style={{ background: "var(--bg-subtle)", padding: "8px 10px", borderRadius: "8px" }}>
                  <div class="metric-label">Aktüatör Çıkışı</div>
                  <div style={{ fontWeight: 700, fontSize: "12.5px", marginTop: "2px" }}>
                    {active.waiterCall ? "🔴 Servis Çağrısı" : active.tableLoadGrams > 150 ? "🟡 Dolu / Tabak" : "🟢 Müsait"}
                  </div>
                </div>
              </div>
            </div>
          ) : (
            <div class="surface-card" style={{ padding: "16px 18px", display: "flex", flexDirection: "column", gap: "8px" }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <span style={{ fontWeight: 700, fontSize: "13.5px" }}>🚨 2. Kasa Kuyruk Uyarı Panosu</span>
                <span class="status-pill indigo">Market Özel</span>
              </div>
              <p style={{ fontSize: "12px", color: "var(--text-muted)", lineHeight: 1.45 }}>
                Kamera kuyruk uzunluğu ve kapı giriş dalgasını birleştirerek darboğaz anında ek kasa açılması için fiziksel LED/sesli uyarı çıkışı üretir.
              </p>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "8px", marginTop: "4px" }}>
                <div style={{ background: "var(--bg-subtle)", padding: "8px 10px", borderRadius: "8px" }}>
                  <div class="metric-label">Kuyruk Baskısı</div>
                  <div class="tabular-nums" style={{ fontWeight: 700, fontSize: "15px" }}>
                    {fmt2(active.queuePressure)} kişi
                  </div>
                </div>
                <div style={{ background: "var(--bg-subtle)", padding: "8px 10px", borderRadius: "8px" }}>
                  <div class="metric-label">Önerilen Kasa</div>
                  <div style={{ fontWeight: 700, fontSize: "15px", color: active.queuePressure >= 6 ? "#DC2626" : "var(--emerald-text)" }}>
                    {active.queuePressure >= 9 ? "3 Kasa" : active.queuePressure >= 5 ? "2 Kasa" : "1 Kasa"}
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* Compact Outgoing Actuator Log */}
          {sensors && sensors.recent_actions.length > 0 && (
            <div class="surface-card" style={{ padding: "12px 16px", display: "flex", flexDirection: "column", gap: "6px" }}>
              <div style={{ fontWeight: 700, fontSize: "12px", color: "#111827" }}>
                Son Gönderilen Çıkış Komutları ({sensors.recent_actions.length})
              </div>
              {sensors.recent_actions.slice(-3).reverse().map((act, i) => (
                <div key={i} class="mono-code" style={{ fontSize: "10.5px", color: "var(--text-muted)", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                  {JSON.stringify(act)}
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
