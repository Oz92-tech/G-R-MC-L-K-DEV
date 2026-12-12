import { useEffect, useState } from "preact/hooks";
import { api, type BusinessProfile, type SensorHubSnapshot, type SpatialSnapshot } from "../api/client";
import { fmt2 } from "../utils/format";

interface SensorHubViewProps {
  cameraId: string;
  snapshot: SpatialSnapshot | null;
  sensors: SensorHubSnapshot | null;
  onRefresh: () => void;
}

interface CafeSimPoint {
  time: string;
  tableLoadGrams: number;
  doorEntries: number;
  doorExits: number;
  waiterCall: boolean;
  ledState: "YEŞİL" | "MAVİ" | "SARI" | "KIRMIZI";
  statusLabel: string;
  tone: "emerald" | "indigo" | "amber" | "coral";
}

interface MarketSimPoint {
  time: string;
  doorEntries: number;
  doorExits: number;
  queueCount: number;
  activeCheckouts: number;
  signState: string;
  statusLabel: string;
  tone: "emerald" | "indigo" | "amber" | "coral";
}

const CAFE_SERIES: CafeSimPoint[] = [
  { time: "09:00", tableLoadGrams: 0, doorEntries: 2, doorExits: 0, waiterCall: false, ledState: "YEŞİL", statusLabel: "Masa Müsait", tone: "emerald" },
  { time: "10:00", tableLoadGrams: 185, doorEntries: 3, doorExits: 1, waiterCall: false, ledState: "MAVİ", statusLabel: "Oturum Aktif", tone: "indigo" },
  { time: "11:00", tableLoadGrams: 290, doorEntries: 4, doorExits: 2, waiterCall: false, ledState: "MAVİ", statusLabel: "Oturum Aktif", tone: "indigo" },
  { time: "12:00", tableLoadGrams: 360, doorEntries: 5, doorExits: 1, waiterCall: true, ledState: "KIRMIZI", statusLabel: "Servis Çağrısı", tone: "coral" },
  { time: "13:00", tableLoadGrams: 310, doorEntries: 4, doorExits: 3, waiterCall: false, ledState: "MAVİ", statusLabel: "Oturum Aktif", tone: "indigo" },
  { time: "14:00", tableLoadGrams: 215, doorEntries: 2, doorExits: 4, waiterCall: false, ledState: "SARI", statusLabel: "Boş Masada Yük", tone: "amber" },
  { time: "15:00", tableLoadGrams: 0, doorEntries: 3, doorExits: 2, waiterCall: false, ledState: "YEŞİL", statusLabel: "Masa Temizlendi", tone: "emerald" },
  { time: "16:00", tableLoadGrams: 340, doorEntries: 5, doorExits: 2, waiterCall: true, ledState: "KIRMIZI", statusLabel: "Servis Çağrısı", tone: "coral" },
  { time: "17:00", tableLoadGrams: 410, doorEntries: 6, doorExits: 3, waiterCall: false, ledState: "MAVİ", statusLabel: "Yoğun Oturum", tone: "indigo" },
  { time: "18:00", tableLoadGrams: 195, doorEntries: 3, doorExits: 5, waiterCall: false, ledState: "SARI", statusLabel: "Boş Masada Yük", tone: "amber" },
  { time: "19:00", tableLoadGrams: 0, doorEntries: 2, doorExits: 4, waiterCall: false, ledState: "YEŞİL", statusLabel: "Masa Müsait", tone: "emerald" },
  { time: "20:00", tableLoadGrams: 0, doorEntries: 1, doorExits: 3, waiterCall: false, ledState: "YEŞİL", statusLabel: "Masa Müsait", tone: "emerald" },
];

const MARKET_SERIES: MarketSimPoint[] = [
  { time: "09:00", doorEntries: 3, doorExits: 1, queueCount: 1, activeCheckouts: 1, signState: "KASA-1 AKTİF", statusLabel: "Düşük Yoğunluk", tone: "emerald" },
  { time: "10:00", doorEntries: 5, doorExits: 3, queueCount: 2, activeCheckouts: 1, signState: "KASA-1 AKTİF", statusLabel: "Normal Akış", tone: "emerald" },
  { time: "11:00", doorEntries: 7, doorExits: 4, queueCount: 4, activeCheckouts: 2, signState: "KASA-2 TETİKLENDİ", statusLabel: "Orta Yoğunluk", tone: "amber" },
  { time: "12:00", doorEntries: 10, doorExits: 5, queueCount: 7, activeCheckouts: 2, signState: "KASA-2 AKTİF", statusLabel: "Yüksek Yoğunluk", tone: "coral" },
  { time: "13:00", doorEntries: 8, doorExits: 7, queueCount: 6, activeCheckouts: 2, signState: "KASA-2 AKTİF", statusLabel: "Orta Yoğunluk", tone: "amber" },
  { time: "14:00", doorEntries: 4, doorExits: 6, queueCount: 2, activeCheckouts: 1, signState: "KASA-1 AKTİF", statusLabel: "Normal Akış", tone: "emerald" },
  { time: "15:00", doorEntries: 6, doorExits: 4, queueCount: 4, activeCheckouts: 2, signState: "KASA-2 TETİKLENDİ", statusLabel: "Orta Yoğunluk", tone: "indigo" },
  { time: "16:00", doorEntries: 9, doorExits: 5, queueCount: 7, activeCheckouts: 2, signState: "KASA-2 AKTİF", statusLabel: "Yüksek Yoğunluk", tone: "coral" },
  { time: "17:00", doorEntries: 13, doorExits: 6, queueCount: 10, activeCheckouts: 3, signState: "KASA-3 TETİKLENDİ", statusLabel: "Pik Kuyruk", tone: "coral" },
  { time: "18:00", doorEntries: 9, doorExits: 10, queueCount: 6, activeCheckouts: 2, signState: "KASA-2 AKTİF", statusLabel: "Orta Yoğunluk", tone: "amber" },
  { time: "19:00", doorEntries: 5, doorExits: 8, queueCount: 3, activeCheckouts: 1, signState: "KASA-1 AKTİF", statusLabel: "Normal Akış", tone: "emerald" },
  { time: "20:00", doorEntries: 2, doorExits: 5, queueCount: 1, activeCheckouts: 1, signState: "KASA-1 AKTİF", statusLabel: "Düşük Yoğunluk", tone: "emerald" },
];

/** Professional Venue-Separated IoT Sensor Telemetry & Hardware-in-the-Loop (HIL) Console. */
export function SensorHubView({ cameraId, snapshot, sensors, onRefresh }: SensorHubViewProps) {
  const [venueTab, setVenueTab] = useState<BusinessProfile>(snapshot?.profile ?? "cafe");
  const [simIdx, setSimIdx] = useState(0);
  const [simPlaying, setSimPlaying] = useState(false);

  const isCafe = venueTab === "cafe";
  const targetCameraId = cameraId || snapshot?.camera_id || "";
  const firstTable = snapshot?.cafe?.tables?.[0];
  const targetTableId = firstTable?.table_id || "auto_seat_01";
  const targetTableName = firstTable?.name || "Oturma Alanı 1";

  useEffect(() => {
    if (snapshot?.profile) {
      setVenueTab(snapshot.profile);
    }
  }, [snapshot?.camera_id, snapshot?.profile]);

  useEffect(() => {
    setSimPlaying(false);
    setSimIdx(0);
  }, [venueTab]);

  const count = isCafe ? CAFE_SERIES.length : MARKET_SERIES.length;
  const safeIdx = Math.min(Math.max(0, simIdx), count - 1);
  const cafePt = CAFE_SERIES[safeIdx];
  const marketPt = MARKET_SERIES[safeIdx];

  async function dispatchCurrentStep(idx: number) {
    if (!targetCameraId) return;
    try {
      if (isCafe) {
        const pt = CAFE_SERIES[idx];
        await api.ingestSensor({
          packet_type: "smart_table",
          node_id: "esp32_tbl_01",
          camera_id: targetCameraId,
          table_id: targetTableId,
          load_grams: pt.tableLoadGrams,
          waiter_call: pt.waiterCall,
          battery_pct: 96,
        });
      } else {
        const pt = MARKET_SERIES[idx];
        await api.ingestSensor({
          packet_type: "door_tof",
          node_id: "esp32_door_tof_01",
          camera_id: targetCameraId,
          entries_delta: pt.doorEntries,
          exits_delta: pt.doorExits,
          distance_mm: 610,
        });
      }
      onRefresh();
    } catch {
      // ignore transient errors during rapid scrubbing
    }
  }

  useEffect(() => {
    if (!simPlaying) return;
    const timer = setInterval(() => {
      setSimIdx((prev) => {
        const next = prev + 1 >= count ? 0 : prev + 1;
        dispatchCurrentStep(next);
        return next;
      });
    }, 1300);
    return () => clearInterval(timer);
  }, [simPlaying, isCafe, count, targetCameraId, targetTableId]);

  function handleSeek(idx: number) {
    const clamped = Math.min(Math.max(0, idx), count - 1);
    setSimIdx(clamped);
    dispatchCurrentStep(clamped);
  }

  // SVG Timeline geometry
  const W = 620;
  const H = 120;
  const padY = 14;
  const xOf = (i: number) => (i / Math.max(1, count - 1)) * W;

  const primaryY = (i: number) => {
    if (isCafe) {
      return H - padY - (CAFE_SERIES[i].tableLoadGrams / 450) * (H - padY * 2);
    }
    return H - padY - (MARKET_SERIES[i].queueCount / 12) * (H - padY * 2);
  };

  const secondaryY = (i: number) => {
    if (isCafe) {
      return H - padY - (CAFE_SERIES[i].doorEntries / 8) * (H - padY * 2);
    }
    return H - padY - (MARKET_SERIES[i].doorEntries / 15) * (H - padY * 2);
  };

  const indices = Array.from({ length: count }, (_, i) => i);
  const primaryPath = indices.map((i) => `${i === 0 ? "M" : "L"} ${xOf(i).toFixed(1)} ${primaryY(i).toFixed(1)}`).join(" ");
  const primaryArea = `${primaryPath} L ${W} ${H} L 0 ${H} Z`;
  const secondaryPath = indices.map((i) => `${i === 0 ? "M" : "L"} ${xOf(i).toFixed(1)} ${secondaryY(i).toFixed(1)}`).join(" ");
  const cursorX = xOf(safeIdx);
  const cursorPct = (safeIdx / Math.max(1, count - 1)) * 100;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "18px" }}>
      {/* Top Venue Switcher & Protocol Bar */}
      <div
        class="surface-card"
        style={{
          padding: "14px 18px",
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          flexWrap: "wrap",
          gap: "12px",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: "12px", flexWrap: "wrap" }}>
          <div class="segmented-group">
            <button
              class={`seg-btn ${isCafe ? "active" : ""}`}
              onClick={() => setVenueTab("cafe")}
            >
              Kafe Sensör Mimarisi
            </button>
            <button
              class={`seg-btn ${!isCafe ? "active" : ""}`}
              onClick={() => setVenueTab("market")}
            >
              Market Sensör Mimarisi
            </button>
          </div>
          <span class="tag-chip mono-code">
            Protokol: {sensors?.mqtt_connected ? "MQTT :1883" : "HTTP REST /api/v1/sensors/ingest"}
          </span>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
          <span class="tag-chip">Hedef: {snapshot?.camera_name || "—"}</span>
          <button
            class={`btn btn-sm ${simPlaying ? "btn-outline" : "btn-primary"}`}
            onClick={() => {
              if (!simPlaying) dispatchCurrentStep(safeIdx);
              setSimPlaying((p) => !p);
            }}
          >
            {simPlaying ? "⏸ Akışı Duraklat" : "▶ Telemetri Akışını Başlat"}
          </button>
        </div>
      </div>

      {/* 4-Column Executive KPI Well (Strictly Separated by Venue) */}
      <div class="kpi-well">
        {isCafe ? (
          <>
            <div class="surface-card" style={{ padding: "14px 16px" }}>
              <div class="metric-label">Masa Ağırlık Sensörü (HX711)</div>
              <div class="tabular-nums" style={{ fontSize: "22px", fontWeight: 700, marginTop: "4px" }}>
                {fmt2(cafePt.tableLoadGrams)} g
              </div>
              <div style={{ fontSize: "11px", color: "var(--text-muted)", marginTop: "2px" }}>
                {targetTableName} · Saat {cafePt.time}
              </div>
            </div>
            <div class="surface-card" style={{ padding: "14px 16px" }}>
              <div class="metric-label">Servis Çağrı Girişi</div>
              <div style={{ fontSize: "20px", fontWeight: 700, marginTop: "4px", color: cafePt.waiterCall ? "#DC2626" : "#059669" }}>
                {cafePt.waiterCall ? "AKTİF" : "PASİF"}
              </div>
              <div style={{ fontSize: "11px", color: "var(--text-muted)", marginTop: "2px" }}>
                Buton Dijital Girişi (GPIO)
              </div>
            </div>
            <div class="surface-card" style={{ padding: "14px 16px" }}>
              <div class="metric-label">Masa Durum LED Çıkışı</div>
              <div style={{ fontSize: "20px", fontWeight: 700, marginTop: "4px", color: "#4B5882" }}>
                {cafePt.ledState}
              </div>
              <div style={{ fontSize: "11px", color: "var(--text-muted)", marginTop: "2px" }}>
                Komut: SetTableLed
              </div>
            </div>
            <div class="surface-card" style={{ padding: "14px 16px" }}>
              <div class="metric-label">Backend İşlenen Paket</div>
              <div class="tabular-nums" style={{ fontSize: "22px", fontWeight: 700, marginTop: "4px" }}>
                {fmt2(sensors?.packets_received ?? 0)}
              </div>
              <div style={{ fontSize: "11px", color: "var(--text-muted)", marginTop: "2px" }}>
                Aktüatör Çıkışı: {fmt2(sensors?.actions_dispatched ?? 0)}
              </div>
            </div>
          </>
        ) : (
          <>
            <div class="surface-card" style={{ padding: "14px 16px" }}>
              <div class="metric-label">Kapı Lazer Girişi (VL53L1X)</div>
              <div class="tabular-nums" style={{ fontSize: "22px", fontWeight: 700, marginTop: "4px" }}>
                +{fmt2(marketPt.doorEntries)} / -{fmt2(marketPt.doorExits)}
              </div>
              <div style={{ fontSize: "11px", color: "var(--text-muted)", marginTop: "2px" }}>
                Saat {marketPt.time} · Çift Yönlü ToF
              </div>
            </div>
            <div class="surface-card" style={{ padding: "14px 16px" }}>
              <div class="metric-label">Füzyon Toplam Giriş</div>
              <div class="tabular-nums" style={{ fontSize: "22px", fontWeight: 700, marginTop: "4px", color: "#4B5882" }}>
                {fmt2(snapshot?.door_counter.fused_entries ?? 0)}
              </div>
              <div style={{ fontSize: "11px", color: "var(--text-muted)", marginTop: "2px" }}>
                %45 Kamera + %55 Lazer ToF
              </div>
            </div>
            <div class="surface-card" style={{ padding: "14px 16px" }}>
              <div class="metric-label">Kasa Kuyruk &amp; Pano Çıkışı</div>
              <div style={{ fontSize: "18px", fontWeight: 700, marginTop: "4px", color: marketPt.queueCount >= 6 ? "#DC2626" : "#059669" }}>
                {marketPt.signState}
              </div>
              <div style={{ fontSize: "11px", color: "var(--text-muted)", marginTop: "2px" }}>
                Ölçülen Kuyruk: {fmt2(marketPt.queueCount)} kişi
              </div>
            </div>
            <div class="surface-card" style={{ padding: "14px 16px" }}>
              <div class="metric-label">Backend İşlenen Paket</div>
              <div class="tabular-nums" style={{ fontSize: "22px", fontWeight: 700, marginTop: "4px" }}>
                {fmt2(sensors?.packets_received ?? 0)}
              </div>
              <div style={{ fontSize: "11px", color: "var(--text-muted)", marginTop: "2px" }}>
                Aktüatör Çıkışı: {fmt2(sensors?.actions_dispatched ?? 0)}
              </div>
            </div>
          </>
        )}
      </div>

      {/* 7 / 5 Bento Split: Synchronized Telemetry Chart | Venue Hardware Node Specs */}
      <div class="bento-split">
        {/* Left (7 cols): Clean Telemetric Timeline */}
        <div class="surface-card" style={{ padding: "18px 20px", display: "flex", flexDirection: "column", gap: "12px" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "8px" }}>
            <div>
              <div style={{ fontWeight: 700, fontSize: "14px", color: "#111827" }}>
                {isCafe
                  ? "Kafe Sensör Telemetri Akışı (09:00 – 20:00)"
                  : "Market Sensör Telemetri Akışı (09:00 – 20:00)"}
              </div>
              <div style={{ fontSize: "11.5px", color: "var(--text-muted)", marginTop: "2px" }}>
                Hardware-in-the-Loop (HIL) simülasyonu — her zaman adımı gerçek backend giriş/çıkış uçlarını tetikler.
              </div>
            </div>
            <span class={`status-pill ${isCafe ? cafePt.tone : marketPt.tone}`}>
              {isCafe ? `${cafePt.time} · ${cafePt.statusLabel}` : `${marketPt.time} · ${marketPt.statusLabel}`}
            </span>
          </div>

          <div
            style={{
              position: "relative",
              background: "#FAFBFD",
              border: "1px solid var(--border-subtle)",
              borderRadius: "10px",
              overflow: "hidden",
            }}
          >
            <svg
              viewBox={`0 0 ${W} ${H}`}
              preserveAspectRatio="none"
              style={{ width: "100%", height: "120px", display: "block", cursor: "pointer" }}
              onClick={(e) => {
                const rect = (e.currentTarget as SVGSVGElement).getBoundingClientRect();
                const ratio = Math.min(1, Math.max(0, (e.clientX - rect.left) / Math.max(1, rect.width)));
                handleSeek(Math.round(ratio * (count - 1)));
              }}
            >
              <defs>
                <linearGradient id="hil-area-grad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stop-color="#4B5882" stop-opacity="0.20" />
                  <stop offset="100%" stop-color="#4B5882" stop-opacity="0.01" />
                </linearGradient>
              </defs>
              <line x1="0" y1={H * 0.25} x2={W} y2={H * 0.25} stroke="#EEF0F5" stroke-dasharray="3 3" />
              <line x1="0" y1={H * 0.5} x2={W} y2={H * 0.5} stroke="#EEF0F5" stroke-dasharray="3 3" />
              <line x1="0" y1={H * 0.75} x2={W} y2={H * 0.75} stroke="#EEF0F5" stroke-dasharray="3 3" />
              <path d={primaryArea} fill="url(#hil-area-grad)" />
              <path d={primaryPath} fill="none" stroke="#4B5882" stroke-width="2.2" vector-effect="non-scaling-stroke" />
              <path d={secondaryPath} fill="none" stroke="#10B981" stroke-width="1.8" stroke-dasharray="4 3" vector-effect="non-scaling-stroke" />
              <line x1={cursorX} y1="0" x2={cursorX} y2={H} stroke="#111827" stroke-width="1.5" vector-effect="non-scaling-stroke" />
            </svg>
            <div
              style={{
                position: "absolute",
                left: `calc(${cursorPct}% - 5px)`,
                top: `${(primaryY(safeIdx) / H) * 120 - 5}px`,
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
            max={count - 1}
            value={safeIdx}
            onInput={(e) => handleSeek(Number((e.target as HTMLInputElement).value))}
            style={{ width: "100%", accentColor: "#4B5882", margin: "-2px 0 0", height: "14px", cursor: "pointer" }}
          />

          <div class="mono-code" style={{ display: "flex", justifyContent: "space-between", fontSize: "10px", color: "var(--text-faint)", marginTop: "-4px" }}>
            {(isCafe ? CAFE_SERIES : MARKET_SERIES)
              .filter((_, i) => i % 2 === 0 || i === count - 1)
              .map((p) => (
                <span key={p.time}>{p.time}</span>
              ))}
          </div>

          <div style={{ display: "flex", justifyContent: "space-between", fontSize: "11px", color: "var(--text-muted)", flexWrap: "wrap", gap: "8px", paddingTop: "2px" }}>
            <div style={{ display: "flex", gap: "16px" }}>
              <span>
                <strong style={{ color: "#4B5882" }}>━</strong>{" "}
                {isCafe ? "Masa Yükü (gram)" : "Kasa Kuyruğu (kişi)"}
              </span>
              <span>
                <strong style={{ color: "#10B981" }}>┄</strong> Kapı Giriş Akışı (kişi/saat)
              </span>
            </div>
            <span class="mono-code">MQTT: retail_vision/sensors/+</span>
          </div>
        </div>

        {/* Right (5 cols): Strictly 2 Hardware Node Specification Cards for the Selected Venue */}
        <div style={{ display: "flex", flexDirection: "column", gap: "14px" }}>
          {isCafe ? (
            <>
              <div class="surface-card" style={{ padding: "16px 18px", display: "flex", flexDirection: "column", gap: "8px" }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <span style={{ fontWeight: 700, fontSize: "13.5px", color: "#111827" }}>
                    Akıllı Masa Ağırlık Modülü (HX711)
                  </span>
                  <span class="status-pill indigo">Giriş (Input)</span>
                </div>
                <p style={{ fontSize: "12px", color: "var(--text-muted)", lineHeight: 1.5 }}>
                  Masa tablası altındaki yük hücresinden gram bazlı ağırlık okur. Kamera masayı boş gördüğünde <code>&ge; 150 g</code> yük tespit edilirse durum otomatik <strong>Temizlenmeli</strong> olarak güncellenir.
                </p>
                <div class="mono-code" style={{ fontSize: "11px", color: "var(--text-secondary)", background: "var(--bg-subtle)", padding: "7px 10px", borderRadius: "8px" }}>
                  packet_type: "smart_table" · target: "{targetTableId}"
                </div>
              </div>

              <div class="surface-card" style={{ padding: "16px 18px", display: "flex", flexDirection: "column", gap: "8px" }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <span style={{ fontWeight: 700, fontSize: "13.5px", color: "#111827" }}>
                    Çağrı Butonu &amp; Masa LED Aktüatörü
                  </span>
                  <span class="status-pill emerald">Çıkış (Output)</span>
                </div>
                <p style={{ fontSize: "12px", color: "var(--text-muted)", lineHeight: 1.5 }}>
                  Müşteri servis çağrı butonunu dinler ve analitik motorun ürettiği masa durumunu (<code>YEŞİL / MAVİ / SARI / KIRMIZI</code>) masa üstü RGB LED göstergesine iletir.
                </p>
                <div class="mono-code" style={{ fontSize: "11px", color: "var(--text-secondary)", background: "var(--bg-subtle)", padding: "7px 10px", borderRadius: "8px" }}>
                  action_type: "set_table_led" · color: "{cafePt.ledState}"
                </div>
              </div>
            </>
          ) : (
            <>
              <div class="surface-card" style={{ padding: "16px 18px", display: "flex", flexDirection: "column", gap: "8px" }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <span style={{ fontWeight: 700, fontSize: "13.5px", color: "#111827" }}>
                    Kapı Lazer Kişi Sayacı (VL53L1X ToF)
                  </span>
                  <span class="status-pill indigo">Giriş (Input)</span>
                </div>
                <p style={{ fontSize: "12px", color: "var(--text-muted)", lineHeight: 1.5 }}>
                  Giriş kapısındaki geçişleri çift yönlü lazer mesafe ölçümüyle sayar; kamera sayımıyla ağırlıklı füzyon (<code>%45 Kamera + %55 ToF</code>) yaparak net içerideki kişi sayısını doğrular.
                </p>
                <div class="mono-code" style={{ fontSize: "11px", color: "var(--text-secondary)", background: "var(--bg-subtle)", padding: "7px 10px", borderRadius: "8px" }}>
                  packet_type: "door_tof" · +{marketPt.doorEntries} / -{marketPt.doorExits}
                </div>
              </div>

              <div class="surface-card" style={{ padding: "16px 18px", display: "flex", flexDirection: "column", gap: "8px" }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <span style={{ fontWeight: 700, fontSize: "13.5px", color: "#111827" }}>
                    Kasa Kuyruk Uyarı Panosu (LED / Buzzer)
                  </span>
                  <span class="status-pill emerald">Çıkış (Output)</span>
                </div>
                <p style={{ fontSize: "12px", color: "var(--text-muted)", lineHeight: 1.5 }}>
                  Kamera kuyruk ölçümü eşik değerini aştığında kasa hattındaki yönlendirme panosuna ve sesli uyarı modülüne <code>retail_vision/actuators/cmd</code> kanalından komut yayınlar.
                </p>
                <div class="mono-code" style={{ fontSize: "11px", color: "var(--text-secondary)", background: "var(--bg-subtle)", padding: "7px 10px", borderRadius: "8px" }}>
                  action_type: "set_checkout_sign" · checkouts: {marketPt.activeCheckouts}
                </div>
              </div>
            </>
          )}
        </div>
      </div>

      {/* Structured Outgoing Hardware Actuator Telemetry Log */}
      {sensors && sensors.recent_actions.length > 0 && (
        <div class="surface-card" style={{ padding: "14px 18px", display: "flex", flexDirection: "column", gap: "8px" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <span style={{ fontWeight: 700, fontSize: "13px", color: "#111827" }}>
              Backend Donanım Çıkış (Aktüatör) Kayıtları
            </span>
            <span class="tag-chip mono-code">{sensors.recent_actions.length} kayıt</span>
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: "5px" }}>
            {sensors.recent_actions.slice(0, 4).map((act, i) => (
              <div
                key={i}
                class="mono-code"
                style={{
                  fontSize: "11px",
                  padding: "7px 10px",
                  borderRadius: "8px",
                  background: "var(--bg-subtle)",
                  border: "1px solid var(--border-subtle)",
                  color: "#334155",
                  overflow: "hidden",
                  textOverflow: "ellipsis",
                  whiteSpace: "nowrap",
                }}
              >
                {JSON.stringify(act)}
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
