import { useEffect, useRef, useState } from "preact/hooks";
import { api, type AnalysisJobStatus, type BusinessProfile } from "../../api/client";
import { fmt2 } from "../../utils/format";
import { startWebcamCapture } from "../../utils/webcamBridge";
import { JobProgressBanner } from "../ui/JobProgressBanner";

interface UploadAnalyzeModalProps {
  open: boolean;
  defaultProfile: BusinessProfile;
  onClose: () => void;
  onCompleted: (camId: string) => void;
}

export function UploadAnalyzeModal({
  open,
  defaultProfile,
  onClose,
  onCompleted,
}: UploadAnalyzeModalProps) {
  const [tab, setTab] = useState<"upload" | "webcam" | "live">("upload");
  const [name, setName] = useState("Kafe Ana Salon");
  const [profile, setProfile] = useState<BusinessProfile>(defaultProfile);
  const [file, setFile] = useState<File | null>(null);
  const [rawVideos, setRawVideos] = useState<string[]>([]);
  const [liveSource, setLiveSource] = useState("");
  const [rtspUrl, setRtspUrl] = useState("");
  const [sampleFps, setSampleFps] = useState(4);
  const [uploadFps, setUploadFps] = useState(0);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);
  const [activeJob, setActiveJob] = useState<AnalysisJobStatus | null>(null);
  const [cancelling, setCancelling] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const pollRef = useRef<number | null>(null);

  useEffect(() => {
    setProfile(defaultProfile);
    setName(defaultProfile === "cafe" ? "Kafe Ana Salon" : "Market Kasa & Reyon");
  }, [defaultProfile]);

  useEffect(() => {
    if (!open) return;
    setMsg(null);
    api
      .listRawVideos()
      .then((list) => {
        setRawVideos(list);
        if (list.length > 0 && !liveSource) setLiveSource(list[0]);
      })
      .catch(() => {});
  }, [open]);

  if (!open) return null;

  async function handleUpload(e: Event) {
    e.preventDefault();
    if (!file) {
      setMsg("Lütfen bir video (.mp4, .avi, .mov) veya anlık görüntü (.jpg, .png, .webp) seçin.");
      return;
    }
    const isImage =
      file.type.startsWith("image/") || /\.(jpe?g|png|webp|bmp)$/i.test(file.name);
    setBusy(true);
    setCancelling(false);
    setActiveJob(null);
    setMsg(isImage ? "Anlık kare Pose + SAHI ile analiz ediliyor..." : "Dosya sunucuya aktarılıyor...");
    try {
      const form = new FormData();
      form.append("file", file);
      form.append("camera_name", name);
      form.append("profile", profile);
      if (isImage) {
        const snap = await api.analyzeImage(form);
        setBusy(false);
        setFile(null);
        onCompleted(snap.camera_id);
        onClose();
        return;
      }
      form.append("analysis_fps", String(uploadFps));
      const job = await api.startAnalyzeUpload(form);
      setActiveJob(job);
      setMsg(null);

      pollRef.current = window.setInterval(async () => {
        try {
          const st = await api.getJob(job.job_id);
          setActiveJob(st);
          if (st.status !== "running") {
            if (pollRef.current !== null) {
              window.clearInterval(pollRef.current);
              pollRef.current = null;
            }
            setBusy(false);
            setCancelling(false);
            if (st.status === "completed") {
              setFile(null);
              onCompleted(st.camera_id);
              onClose();
            } else if (st.status === "cancelled") {
              setMsg("İşlem iptal edildi — yüklenen video ve geçici kayıtların tamamı silindi.");
            } else {
              setMsg(st.error || "Analiz başarısız oldu.");
            }
          }
        } catch {
          if (pollRef.current !== null) {
            window.clearInterval(pollRef.current);
            pollRef.current = null;
          }
          setBusy(false);
        }
      }, 450);
    } catch (err) {
      setMsg(err instanceof Error ? err.message : "Yükleme başarısız.");
      setBusy(false);
    }
  }

  async function handleStartWebcam(e: Event) {
    e.preventDefault();
    setBusy(true);
    setMsg("Bilgisayar kamerasından izin isteniyor...");
    try {
      const res = await api.startLive({
        source: "browser_capture",
        camera_name: name.trim() || "Bilgisayar Kamerası (Canlı)",
        profile,
        sample_fps: sampleFps,
      });
      await startWebcamCapture(sampleFps);
      setMsg(`✓ Kamera bağlandı (${sampleFps} FPS). Canlı analiz başlatılıyor...`);
      setTimeout(() => {
        onCompleted(res.camera_id);
        onClose();
      }, 600);
    } catch (err) {
      await api.stopLive().catch(() => {});
      setMsg(
        err instanceof Error
          ? `Kamera erişimi başarısız: ${err.message}`
          : "Kamera erişimi reddedildi veya başlatılamadı."
      );
    } finally {
      setBusy(false);
    }
  }

  async function handleStartLive(e: Event) {
    e.preventDefault();
    const src = rtspUrl.trim() || liveSource;
    if (!src) {
      setMsg("Lütfen kayıtlı bir video seçin veya RTSP/HTTP kamera adresi girin.");
      return;
    }
    setBusy(true);
    setMsg("Canlı akış arka plan işçisinde başlatılıyor...");
    try {
      const res = await api.startLive({
        source: src,
        camera_name: name,
        profile,
        sample_fps: sampleFps,
      });
      setTimeout(() => {
        onCompleted(res.camera_id);
        onClose();
      }, 1500);
    } catch (err) {
      setMsg(err instanceof Error ? err.message : "Canlı akış başlatılamadı.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div class="modal-backdrop" onClick={onClose}>
      <div
        class="surface-card"
        style={{ width: "100%", maxWidth: "480px", padding: "22px", boxShadow: "var(--shadow-float)" }}
        onClick={(e) => e.stopPropagation()}
      >
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <h3 style={{ fontSize: "16px", fontWeight: 700, color: "#111827" }}>
            Yeni Video veya Canlı Kamera Ekle
          </h3>
          <button type="button" class="btn btn-sm btn-outline" onClick={onClose}>
            ✕
          </button>
        </div>

        <div class="segmented-group" style={{ marginTop: "14px", width: "100%" }}>
          <button
            type="button"
            class={`seg-btn ${tab === "upload" ? "active" : ""}`}
            style={{ flex: 1 }}
            onClick={() => setTab("upload")}
          >
            MP4 Analiz Et
          </button>
          <button
            type="button"
            class={`seg-btn ${tab === "webcam" ? "active" : ""}`}
            style={{ flex: 1 }}
            onClick={() => {
              setTab("webcam");
              setName("Bilgisayar Kamerası (Canlı)");
            }}
          >
            📷 Webcam (Canlı)
          </button>
          <button
            type="button"
            class={`seg-btn ${tab === "live" ? "active" : ""}`}
            style={{ flex: 1 }}
            onClick={() => setTab("live")}
          >
            RTSP / Video Akış
          </button>
        </div>

        {tab === "upload" ? (
          <form onSubmit={handleUpload} style={{ marginTop: "16px", display: "flex", flexDirection: "column", gap: "13px" }}>
            <div style={{ display: "flex", flexDirection: "column", gap: "5px" }}>
              <label class="metric-label">Kamera / Mekân Adı</label>
              <input
                class="input-ctrl"
                value={name}
                onInput={(e) => setName((e.target as HTMLInputElement).value)}
                required
              />
            </div>

            <div style={{ display: "flex", flexDirection: "column", gap: "5px" }}>
              <label class="metric-label">İşletme Senaryo Profili</label>
              <select
                class="select-ctrl"
                value={profile}
                onChange={(e) => setProfile((e.target as HTMLSelectElement).value as BusinessProfile)}
              >
                <option value="cafe">Kafe / Restoran (Otomatik Masa &amp; Barista Keşfi)</option>
                <option value="market">Market / Perakende (Otomatik Reyon &amp; Dinamik Kuyruk)</option>
              </select>
            </div>

            <div style={{ display: "flex", flexDirection: "column", gap: "5px" }}>
              <label class="metric-label">Saniyede İşlenecek Kare Sayısı (FPS)</label>
              <select
                class="select-ctrl"
                value={uploadFps}
                onChange={(e) => setUploadFps(Number((e.target as HTMLSelectElement).value))}
              >
                <option value={0}>Otomatik (Süreye göre 1–4 FPS)</option>
                <option value={1}>1 FPS (Hızlı Analiz)</option>
                <option value={2}>2 FPS (Dengeli)</option>
                <option value={4}>4 FPS (Yüksek Hassasiyet)</option>
                <option value={8}>8 FPS (Maksimum Akıcılık)</option>
              </select>
            </div>

            {/* Clean Catalox-Styled File Dropzone */}
            <div style={{ display: "flex", flexDirection: "column", gap: "6px" }}>
              <label class="metric-label">Video (.mp4, .avi, .mov) veya Anlık Görüntü (.jpg, .png, .webp)</label>
              <input
                ref={fileInputRef}
                type="file"
                accept=".mp4,.avi,.mov,.webm,.mkv,.jpg,.jpeg,.png,.webp"
                onChange={(e) => setFile((e.target as HTMLInputElement).files?.[0] || null)}
                style={{ display: "none" }}
              />
              <div
                onClick={() => fileInputRef.current?.click()}
                style={{
                  border: file ? "1.5px solid var(--accent-indigo)" : "1.5px dashed #CBD5E1",
                  background: file ? "var(--accent-indigo-soft)" : "var(--bg-subtle)",
                  borderRadius: "10px",
                  padding: "16px 14px",
                  cursor: "pointer",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: "12px",
                  transition: "border-color 0.15s ease",
                }}
              >
                <div style={{ display: "flex", alignItems: "center", gap: "10px", minWidth: 0 }}>
                  <div
                    style={{
                      width: "36px",
                      height: "36px",
                      borderRadius: "9px",
                      background: "#FFFFFF",
                      border: "1px solid var(--border-subtle)",
                      display: "grid",
                      placeItems: "center",
                      fontSize: "16px",
                      flexShrink: 0,
                    }}
                  >
                    🎬
                  </div>
                  <div style={{ minWidth: 0 }}>
                    <div
                      style={{
                        fontSize: "12.5px",
                        fontWeight: 600,
                        color: "#111827",
                        overflow: "hidden",
                        textOverflow: "ellipsis",
                        whiteSpace: "nowrap",
                      }}
                    >
                      {file ? file.name : "Video dosyası seçmek için tıklayın"}
                    </div>
                    <div style={{ fontSize: "11px", color: "var(--text-muted)", marginTop: "2px" }}>
                      {file
                        ? `${fmt2(file.size / (1024 * 1024))} MB · Analize hazır`
                        : "MP4, AVI, MOV veya MKV desteklenir"}
                    </div>
                  </div>
                </div>
                <button
                  type="button"
                  class="btn btn-sm btn-outline"
                  onClick={(e) => {
                    e.stopPropagation();
                    fileInputRef.current?.click();
                  }}
                >
                  {file ? "Değiştir" : "Dosya Seç"}
                </button>
              </div>
            </div>

            {activeJob && (
              <JobProgressBanner
                job={activeJob}
                cancelling={cancelling}
                onCancel={async () => {
                  setCancelling(true);
                  await api.cancelJob(activeJob.job_id).catch(() => {});
                }}
              />
            )}

            {msg && (
              <div
                style={{
                  fontSize: "12px",
                  color: "var(--accent-indigo)",
                  background: "var(--accent-indigo-soft)",
                  padding: "8px 11px",
                  borderRadius: "8px",
                  fontWeight: 500,
                }}
              >
                {msg}
              </div>
            )}

            <button type="submit" class="btn btn-primary" disabled={busy || !file}>
              {busy ? "Analiz Sürüyor..." : "Video Analizini Başlat"}
            </button>
          </form>
        ) : tab === "webcam" ? (
          <form onSubmit={handleStartWebcam} style={{ marginTop: "16px", display: "flex", flexDirection: "column", gap: "13px" }}>
            <div style={{ padding: "10px 12px", borderRadius: "9px", background: "var(--bg-subtle)", border: "1px solid var(--border-subtle)", fontSize: "12px", color: "var(--text-secondary)", lineHeight: 1.45 }}>
              Bilgisayar kameranızdan tarayıcı izniyle canlı kareler alınır, Rust RF-DETR ONNX motorunda <strong>KVKK yüz bulanıklaştırma + kişi/kuyruk analizi</strong> ile anlık işlenir ve Timeline grafiğinde saniye saniye çizilir.
            </div>
            <div style={{ display: "flex", flexDirection: "column", gap: "5px" }}>
              <label class="metric-label">Canlı Kamera Adı</label>
              <input
                class="input-ctrl"
                value={name}
                onInput={(e) => setName((e.target as HTMLInputElement).value)}
                required
              />
            </div>
            <div style={{ display: "flex", flexDirection: "column", gap: "5px" }}>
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
            <div style={{ display: "flex", flexDirection: "column", gap: "5px" }}>
              <label class="metric-label">Kare İşleme Hızı (FPS)</label>
              <div class="segmented-group" style={{ width: "100%" }}>
                <button
                  type="button"
                  class={`seg-btn ${sampleFps === 4 ? "active" : ""}`}
                  style={{ flex: 1 }}
                  onClick={() => setSampleFps(4)}
                >
                  4 FPS (Dengeli CPU)
                </button>
                <button
                  type="button"
                  class={`seg-btn ${sampleFps === 8 ? "active" : ""}`}
                  style={{ flex: 1 }}
                  onClick={() => setSampleFps(8)}
                >
                  8 FPS (Yüksek Akıcılık)
                </button>
              </div>
            </div>
            {msg && (
              <div
                style={{
                  fontSize: "12px",
                  color: "var(--accent-indigo)",
                  background: "var(--accent-indigo-soft)",
                  padding: "8px 11px",
                  borderRadius: "8px",
                  fontWeight: 500,
                }}
              >
                {msg}
              </div>
            )}
            <button type="submit" class="btn btn-primary" disabled={busy}>
              {busy ? "Kamera Bağlanıyor..." : `📷 Kamera İzni İste & Canlı Başlat (${sampleFps} FPS)`}
            </button>
          </form>
        ) : (
          <form onSubmit={handleStartLive} style={{ marginTop: "16px", display: "flex", flexDirection: "column", gap: "12px" }}>
            <div style={{ display: "flex", flexDirection: "column", gap: "5px" }}>
              <label class="metric-label">Canlı Akış Adı</label>
              <input
                class="input-ctrl"
                value={name}
                onInput={(e) => setName((e.target as HTMLInputElement).value)}
                required
              />
            </div>
            <div style={{ display: "flex", flexDirection: "column", gap: "5px" }}>
              <label class="metric-label">İşletme Senaryo Profili</label>
              <select
                class="select-ctrl"
                value={profile}
                onChange={(e) => setProfile((e.target as HTMLSelectElement).value as BusinessProfile)}
              >
                <option value="cafe">Kafe / Restoran</option>
                <option value="market">Market / Perakende</option>
              </select>
            </div>
            <div style={{ display: "flex", flexDirection: "column", gap: "5px" }}>
              <label class="metric-label">Kayıtlı Video Üzerinden Canlı Simülasyon</label>
              <select
                class="select-ctrl"
                value={liveSource}
                onChange={(e) => setLiveSource((e.target as HTMLSelectElement).value)}
              >
                {rawVideos.length === 0 ? (
                  <option value="">Kayıtlı video yok — RTSP URL girin veya önce MP4 yükleyin</option>
                ) : (
                  rawVideos.map((v) => (
                    <option key={v} value={v}>
                      {v}
                    </option>
                  ))
                )}
              </select>
            </div>
            <div style={{ display: "flex", flexDirection: "column", gap: "5px" }}>
              <label class="metric-label">Veya RTSP / IP Kamera Adresi (Opsiyonel)</label>
              <input
                class="input-ctrl"
                placeholder="rtsp://192.168.1.50:554/stream veya http://.../video"
                value={rtspUrl}
                onInput={(e) => setRtspUrl((e.target as HTMLInputElement).value)}
              />
            </div>
            <div style={{ display: "flex", flexDirection: "column", gap: "5px" }}>
              <label class="metric-label">Örnekleme Hızı</label>
              <select
                class="select-ctrl"
                value={sampleFps}
                onChange={(e) => setSampleFps(Number((e.target as HTMLSelectElement).value))}
              >
                <option value={2}>2 FPS (Düşük CPU)</option>
                <option value={4}>4 FPS (Önerilen Dengeli)</option>
                <option value={8}>8 FPS (Yüksek Akıcılık)</option>
              </select>
            </div>
            {msg && (
              <div
                style={{
                  fontSize: "12px",
                  color: "var(--accent-indigo)",
                  background: "var(--accent-indigo-soft)",
                  padding: "8px 11px",
                  borderRadius: "8px",
                  fontWeight: 500,
                }}
              >
                {msg}
              </div>
            )}
            <button type="submit" class="btn btn-primary" disabled={busy}>
              {busy ? "Başlatılıyor..." : "Canlı Akışı Başlat"}
            </button>
          </form>
        )}
      </div>
    </div>
  );
}
