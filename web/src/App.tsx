import { useEffect, useState } from "preact/hooks";
import {
  api,
  type BusinessProfile,
  type CameraListItem,
  type HealthInfo,
  type SensorHubSnapshot,
  type SpatialSnapshot,
} from "./api/client";
import { UploadAnalyzeModal } from "./components/modals/UploadAnalyzeModal";
import { OperationsView } from "./pages/OperationsView";
import { PosEfficiencyView } from "./pages/PosEfficiencyView";
import { SensorHubView } from "./pages/SensorHubView";
import { SettingsView } from "./pages/SettingsView";
import { SpatialSetupView } from "./pages/SpatialSetupView";
import { stopWebcamCapture } from "./utils/webcamBridge";

type NavPage = "operations" | "setup" | "sensors" | "pos" | "settings";

export function App() {
  const [page, setPage] = useState<NavPage>("operations");
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [cameras, setCameras] = useState<CameraListItem[]>([]);
  const [selectedId, setSelectedId] = useState<string>("");
  const [snapshot, setSnapshot] = useState<SpatialSnapshot | null>(null);
  const [sensors, setSensors] = useState<SensorHubSnapshot | null>(null);
  const [liveRunningId, setLiveRunningId] = useState<string | null>(null);
  const [showStats, setShowStats] = useState(true);
  const [modalOpen, setModalOpen] = useState(false);
  const [modalProfile, setModalProfile] = useState<BusinessProfile>("cafe");

  async function refreshAll(preferredCamId?: string) {
    try {
      const [h, list, sens, liveSt] = await Promise.all([
        api.health(),
        api.listCameras(),
        api.sensorsStatus(),
        api.liveStatus(),
      ]);
      setHealth(h);
      setCameras(list);
      setSensors(sens);
      setLiveRunningId(liveSt.running ? liveSt.camera_id : null);

      const target =
        preferredCamId ||
        (list.some((c) => c.camera_id === selectedId) ? selectedId : list[0]?.camera_id || "");
      if (target) {
        setSelectedId(target);
        const snap = await api.getCamera(target);
        setSnapshot(snap);
      } else {
        setSelectedId("");
        setSnapshot(null);
      }
    } catch {
      // ignore transient startup
    }
  }

  useEffect(() => {
    refreshAll();
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${proto}//${window.location.host}/ws/telemetry`);
    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (
          (msg.event === "live_telemetry" || msg.event === "camera_updated") &&
          msg.data?.camera_id
        ) {
          setSnapshot((prev) =>
            !prev || prev.camera_id === msg.data.camera_id ? msg.data : prev
          );
        } else if (msg.event === "sensor_updated") {
          setSensors(msg.data);
        }
      } catch {
        // ignore malformed WS frames
      }
    };
    const healthTimer = setInterval(() => {
      api.health().then(setHealth).catch(() => {});
    }, 5000);
    return () => {
      ws.close();
      clearInterval(healthTimer);
    };
  }, []);

  async function handleQuickScenario(profile: BusinessProfile) {
    const existing = cameras.find((c) => c.profile === profile);
    if (existing) {
      setSelectedId(existing.camera_id);
      const snap = await api.getCamera(existing.camera_id);
      setSnapshot(snap);
      setPage("operations");
    } else {
      const snap = await api.seedDemo(profile);
      await refreshAll(snap.camera_id);
      setPage("operations");
    }
  }

  async function handleCleanTable(tableId: string) {
    if (!snapshot) return;
    await api.cleanTable(snapshot.camera_id, tableId);
    await refreshAll(snapshot.camera_id);
  }

  const pageLabels: Record<NavPage, { title: string; subtitle: string }> = {
    operations: {
      title:
        snapshot?.profile === "market"
          ? "Market İşletmesi — Dinamik Kuyruk & Reyon Verimliliği"
          : "Kafe İşletmesi — Salon Dijital İkiz & Masa Yaşam Döngüsü",
      subtitle:
        "Kamera ve IoT sensör füzyonu ile işletme darboğazlarını, bekleme sürelerini ve alan verimini gerçek zamanlı yönetin.",
    },
    setup: {
      title: "Mekân Poligonları, Kapı Çizgisi & Kasa Çıpası",
      subtitle: "Her işletmenin kamera açısına özel bölge, dışlama alanı ve kasa noktası tanımlayın.",
    },
    sensors: {
      title: "IoT Sensör Füzyonu & Donanım Kontrol Merkezi",
      subtitle: "İşletme tipine göre ayrılmış kapı sayacı, akıllı masa, kasa yönlendirme ve ortam sensörlerini yönetin ve simüle edin.",
    },
    pos: {
      title: "POS Satış Füzyonu & Ciro Analizi",
      subtitle: "Kamera ziyaretçi yoğunluğu ile kasa CSV satış verilerini tek ekranda inceleyin.",
    },
    settings: {
      title: "Analitik Motoru & Algılama Eşikleri",
      subtitle: "RF-DETR ONNX algılama güven eşiği, masa yaşam döngüsü ve dinamik kuyruk parametreleri.",
    },
  };

  return (
    <div class="app-shell">
      {/* Left Sidebar (Catalox Clean White Sidebar) */}
      <aside class="sidebar">
        <div>
          <div class="brand-row">
            <div class="brand-mark">
              <div class="brand-icon">◈</div>
              <div>
                <div style={{ fontWeight: 700, fontSize: "15px", letterSpacing: "-0.02em" }}>
                  Retail Vision
                </div>
                <div style={{ fontSize: "10.5px", color: "var(--text-muted)" }}>
                  v2 Rust · KVKK 6698
                </div>
              </div>
            </div>
          </div>

          {/* 2 Scenario Quick Switcher Pills */}
          <div style={{ margin: "6px 0 14px", display: "flex", gap: "6px" }}>
            <button
              class={`btn btn-sm ${snapshot?.profile === "cafe" ? "btn-primary" : "btn-outline"}`}
              style={{ flex: 1 }}
              onClick={() => handleQuickScenario("cafe")}
            >
              ☕ Kafe
            </button>
            <button
              class={`btn btn-sm ${snapshot?.profile === "market" ? "btn-primary" : "btn-outline"}`}
              style={{ flex: 1 }}
              onClick={() => handleQuickScenario("market")}
            >
              🛒 Market
            </button>
          </div>

          <nav class="nav-list">
            <button
              class={`nav-btn ${page === "operations" ? "active" : ""}`}
              onClick={() => setPage("operations")}
            >
              <span class="nav-btn-left">
                <span>▣</span> Canlı Operasyon
              </span>
              <span class="nav-count">{cameras.length}</span>
            </button>
            <button
              class={`nav-btn ${page === "setup" ? "active" : ""}`}
              onClick={() => setPage("setup")}
            >
              <span class="nav-btn-left">
                <span>⬠</span> Mekân &amp; Poligonlar
              </span>
            </button>
            <button
              class={`nav-btn ${page === "sensors" ? "active" : ""}`}
              onClick={() => setPage("sensors")}
            >
              <span class="nav-btn-left">
                <span>⚡</span> Sensör Füzyon Hub
              </span>
              <span class="nav-count">2</span>
            </button>
            <button
              class={`nav-btn ${page === "pos" ? "active" : ""}`}
              onClick={() => setPage("pos")}
            >
              <span class="nav-btn-left">
                <span>▤</span> POS &amp; Verimlilik
              </span>
            </button>
          </nav>
        </div>

        {/* Clean Minimal Sidebar Footer (Settings only — RAM card removed) */}
        <div style={{ borderTop: "1px solid var(--divider)", paddingTop: "10px" }}>
          <button
            class={`nav-btn ${page === "settings" ? "active" : ""}`}
            onClick={() => setPage("settings")}
          >
            <span class="nav-btn-left">
              <span>⚙</span> Motor Ayarları
            </span>
          </button>
        </div>
      </aside>

      {/* Main Content Area */}
      <div class="main-area">
        {/* Top Breadcrumb & Runtime Status Bar */}
        <header class="topbar">
          <div class="breadcrumb">
            <span>Retail Vision v2</span>
            <span>›</span>
            <strong>{snapshot ? snapshot.camera_name : "Senaryo Seçimi"}</strong>
          </div>

          <div style={{ display: "flex", alignItems: "center", gap: "10px", flexWrap: "wrap" }}>
            <span class="status-pill emerald">KVKK 6698 Aktif</span>

            <select
              class="select-ctrl"
              style={{ width: "auto", height: "32px" }}
              value={selectedId}
              onChange={async (e) => {
                const id = (e.target as HTMLSelectElement).value;
                if (!id) return;
                setSelectedId(id);
                setSnapshot(await api.getCamera(id));
              }}
            >
              {cameras.length === 0 ? (
                <option value="">Kamera seçin veya demo yükleyin</option>
              ) : (
                cameras.map((c) => (
                  <option key={c.camera_id} value={c.camera_id}>
                    [{c.profile.toUpperCase()}] {c.camera_name}
                  </option>
                ))
              )}
            </select>

            {selectedId && (
              <button
                class="btn btn-sm btn-danger-soft"
                title="Seçili kamerayı ve analiz kayıtlarını sil"
                onClick={async () => {
                  if (!confirm(`"${snapshot?.camera_name || selectedId}" kaydını silmek istiyor musunuz?`)) {
                    return;
                  }
                  await api.deleteCamera(selectedId);
                  await refreshAll("");
                }}
              >
                Sil
              </button>
            )}

            {liveRunningId && (
              <button
                class="btn btn-sm btn-danger-soft"
                onClick={async () => {
                  stopWebcamCapture();
                  await api.stopLive();
                  await refreshAll();
                }}
              >
                ■ Canlı Akışı Durdur
              </button>
            )}
          </div>
        </header>

        <main class="page-body">
          {/* Page Header Row (Title + Show Statistic Switch + Export + Add Video CTA) */}
          <div class="page-header">
            <div>
              <h1 class="page-title">{pageLabels[page].title}</h1>
              <p class="page-subtitle">{pageLabels[page].subtitle}</p>
            </div>

            <div style={{ display: "flex", alignItems: "center", gap: "10px", flexWrap: "wrap" }}>
              {page === "operations" && (
                <div class="toggle-pill" onClick={() => setShowStats(!showStats)}>
                  <span>İstatistikleri Göster</span>
                  <div class={`switch-track ${showStats ? "on" : ""}`}>
                    <div class="switch-thumb" />
                  </div>
                </div>
              )}

              {selectedId && (
                <>
                  <a
                    class="btn btn-outline"
                    href={`/api/v1/reports/daily-export?camera_id=${encodeURIComponent(selectedId)}`}
                    download
                  >
                    ↓ Gün Sonu CSV
                  </a>
                  <button
                    class="btn btn-outline"
                    onClick={() => window.print()}
                    title="Mevcut ekranı PDF olarak kaydet veya yazdır"
                  >
                    Yazdır / PDF
                  </button>
                </>
              )}

              <button
                class="btn btn-primary"
                onClick={() => {
                  setModalProfile(snapshot?.profile || "cafe");
                  setModalOpen(true);
                }}
              >
                + Video / Kamera Ekle
              </button>
            </div>
          </div>

          {/* Empty State with Instant 1-Click Cafe & Market Scenario Launchers */}
          {!snapshot && page === "operations" ? (
            <div
              class="surface-card"
              style={{
                padding: "42px 24px",
                textAlign: "center",
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
                gap: "14px",
              }}
            >
              <div style={{ fontSize: "17px", fontWeight: 700 }}>
                İşletme Verimlilik Senaryosu Seçin veya Kendi Videonuzu Yükleyin
              </div>
              <p style={{ maxWidth: "560px", color: "var(--text-muted)" }}>
                Rust v2 motoru şu an sıfır sahte veriyle hazır bekliyor. Aşağıdan örnek{" "}
                <strong>Kafe</strong> veya <strong>Market</strong> mekân senaryosunu tek tıkla başlatabilir ya da kendi MP4 / RTSP kameranızı bağlayabilirsiniz.
              </p>
              <div style={{ display: "flex", gap: "10px", flexWrap: "wrap", justifyContent: "center" }}>
                <button class="btn btn-primary" onClick={() => handleQuickScenario("cafe")}>
                  ☕ Senaryo 1: Kafe İşletmesini Başlat
                </button>
                <button class="btn btn-outline" onClick={() => handleQuickScenario("market")}>
                  🛒 Senaryo 2: Market İşletmesini Başlat
                </button>
                <button class="btn btn-outline" onClick={() => setModalOpen(true)}>
                  + Kendi MP4 Videonu Analiz Et
                </button>
              </div>
            </div>
          ) : null}

          {snapshot && page === "operations" && (
            <OperationsView
              snapshot={snapshot}
              sensors={sensors}
              showStats={showStats}
              isStreaming={liveRunningId === snapshot.camera_id}
              onCleanTable={handleCleanTable}
              onReanalyzed={() => refreshAll(snapshot.camera_id)}
              onToggleLiveCctv={async () => {
                if (liveRunningId === snapshot.camera_id) {
                  stopWebcamCapture();
                  await api.stopLive().catch(() => {});
                  setLiveRunningId(null);
                  await refreshAll(snapshot.camera_id);
                } else {
                  const res = await api.startLive({
                    camera_id: snapshot.camera_id,
                    source: "camera_video",
                    camera_name: snapshot.camera_name,
                    profile: snapshot.profile,
                    sample_fps: 4,
                  });
                  setLiveRunningId(res.camera_id);
                }
              }}
            />
          )}

          {page === "setup" &&
            (snapshot ? (
              <SpatialSetupView
                cameraId={snapshot.camera_id}
                snapshotUrl={`${snapshot.snapshot_url}?t=${encodeURIComponent(snapshot.updated_at)}`}
                onSaved={() => refreshAll(snapshot.camera_id)}
              />
            ) : (
              <div class="surface-card" style={{ padding: "28px", textAlign: "center", color: "var(--text-muted)" }}>
                Poligon düzenlemek için önce bir video yükleyin veya üst bardan bir kamera seçin.
              </div>
            ))}

          {page === "sensors" && (
            <SensorHubView
              cameraId={selectedId}
              snapshot={snapshot}
              sensors={sensors}
              onRefresh={() => refreshAll(selectedId)}
            />
          )}

          {page === "pos" && <PosEfficiencyView cameraId={selectedId} snapshot={snapshot} />}

          {page === "settings" && (
            <SettingsView
              cameraId={selectedId}
              health={health}
              onSaved={() => refreshAll(selectedId)}
            />
          )}
        </main>
      </div>

      <UploadAnalyzeModal
        open={modalOpen}
        defaultProfile={modalProfile}
        onClose={() => setModalOpen(false)}
        onCompleted={(camId) => refreshAll(camId)}
      />
    </div>
  );
}
