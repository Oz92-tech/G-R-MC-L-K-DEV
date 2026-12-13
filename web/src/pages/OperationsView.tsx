import { useEffect, useRef, useState } from "preact/hooks";
import {
  api,
  type AnalysisJobStatus,
  type SensorHubSnapshot,
  type SpatialSnapshot,
} from "../api/client";
import { DigitalTwinCanvas } from "../components/canvas/DigitalTwinCanvas";
import { TimelinePlayer } from "../components/canvas/TimelinePlayer";
import { DetailMetricCard } from "../components/ui/DetailMetricCard";
import { JobProgressBanner } from "../components/ui/JobProgressBanner";
import { KpiSparklineCard } from "../components/ui/KpiSparklineCard";
import { fmt2, fmtTime, fmtTry } from "../utils/format";

interface OperationsViewProps {
  snapshot: SpatialSnapshot;
  sensors: SensorHubSnapshot | null;
  showStats: boolean;
  isStreaming: boolean;
  onCleanTable: (tableId: string) => void;
  onReanalyzed?: () => void;
  onToggleLiveCctv?: () => Promise<void> | void;
}

export function OperationsView({
  snapshot,
  sensors,
  showStats,
  isStreaming,
  onCleanTable,
  onReanalyzed,
  onToggleLiveCctv,
}: OperationsViewProps) {
  const [search, setSearch] = useState("");
  const [filter, setFilter] = useState("all");
  const [showVideoBg, setShowVideoBg] = useState(true);
  const [showKvkkBlur, setShowKvkkBlur] = useState(true);
  const [showHeatmapOverlay, setShowHeatmapOverlay] = useState(true);
  const [showTwinOverlay, setShowTwinOverlay] = useState(true);
  const [heatScope, setHeatScope] = useState<"cumulative" | "window">("cumulative");
  const [activeIdx, setActiveIdx] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [fpsChoice, setFpsChoice] = useState<number>(0);
  const [fpsBusy, setFpsBusy] = useState(false);
  const [activeJob, setActiveJob] = useState<AnalysisJobStatus | null>(null);
  const [cancellingJob, setCancellingJob] = useState(false);
  const [liveBusy, setLiveBusy] = useState(false);
  const [snapBusy, setSnapBusy] = useState(false);
  const videoRef = useRef<HTMLVideoElement | null>(null);

  const timeline = snapshot.timeline || [];
  const safeIdx = Math.min(Math.max(0, activeIdx), Math.max(0, timeline.length - 1));
  const activePoint = timeline[safeIdx] || null;

  useEffect(() => {
    setActiveIdx(0);
    setIsPlaying(false);
    const hasAnnotated = Boolean(snapshot.video_url && snapshot.video_url.includes("annotated_"));
    setShowVideoBg(Boolean(snapshot.video_url || isStreaming));
    // Annotated v1 H.264 video already contains crisp OpenCV KVKK blur, smooth Supervision heatmap, and Clean HUD;
    // avoid double-drawing duplicate SVG overlays on top unless the user explicitly toggles them on!
    setShowHeatmapOverlay(!hasAnnotated);
    setShowTwinOverlay(!hasAnnotated);
    api
      .getSettings(snapshot.camera_id)
      .then((s) => setFpsChoice(s.analysis_fps ?? 0))
      .catch(() => setFpsChoice(0));
  }, [snapshot.camera_id, snapshot.video_url, isStreaming]);

  async function applyVideoFps() {
    if (!snapshot.has_source_video || fpsBusy) return;
    setFpsBusy(true);
    setCancellingJob(false);
    try {
      const current = await api.getSettings(snapshot.camera_id);
      await api.saveSettings(snapshot.camera_id, { ...current, analysis_fps: fpsChoice });
      const job = await api.startReanalyze(snapshot.camera_id);
      setActiveJob(job);
      const poll = window.setInterval(async () => {
        try {
          const st = await api.getJob(job.job_id);
          setActiveJob(st);
          if (st.status !== "running") {
            window.clearInterval(poll);
            setFpsBusy(false);
            setCancellingJob(false);
            if (st.status === "completed") {
              onReanalyzed?.();
              setTimeout(() => setActiveJob(null), 1500);
            }
          }
        } catch {
          window.clearInterval(poll);
          setFpsBusy(false);
        }
      }, 450);
    } catch {
      setFpsBusy(false);
    }
  }

  // When live webcam/RTSP stream is active, keep timeline playhead locked to the latest incoming second
  useEffect(() => {
    if (isStreaming && timeline.length > 0) {
      setActiveIdx(timeline.length - 1);
    }
  }, [isStreaming, timeline.length]);

  // 60-FPS requestAnimationFrame sync while HTML5 <video> is playing so KVKK blur & overlays track smoothly
  useEffect(() => {
    if (!isPlaying || !showVideoBg || !snapshot.video_url) return;
    let rafId = 0;
    const tick = () => {
      const vid = videoRef.current;
      if (vid && !vid.paused) {
        handleVideoTimeUpdate(vid.currentTime);
        rafId = requestAnimationFrame(tick);
      }
    };
    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [isPlaying, showVideoBg, snapshot.video_url, timeline]);

  // Simulated timeline playback when not backed by an HTML5 <video> element
  useEffect(() => {
    if (!isPlaying) return;
    if (showVideoBg && snapshot.video_url && videoRef.current) {
      return;
    }
    if (timeline.length <= 1) {
      setIsPlaying(false);
      return;
    }
    const timer = setInterval(() => {
      setActiveIdx((prev) => (prev + 1 >= timeline.length ? 0 : prev + 1));
    }, 650);
    return () => clearInterval(timer);
  }, [isPlaying, showVideoBg, snapshot.video_url, timeline.length]);

  function handleTogglePlay() {
    if (showVideoBg && snapshot.video_url && videoRef.current) {
      if (videoRef.current.paused) {
        videoRef.current.play().catch(() => {});
        setIsPlaying(true);
      } else {
        videoRef.current.pause();
        setIsPlaying(false);
      }
      return;
    }
    setIsPlaying((p) => !p);
  }

  function handleSeekIndex(idx: number) {
    setActiveIdx(idx);
    const targetSec = timeline[idx]?.sec;
    const vid = videoRef.current;
    if (
      targetSec !== undefined &&
      showVideoBg &&
      snapshot.video_url &&
      vid
    ) {
      const lastSec = timeline[timeline.length - 1]?.sec ?? 0;
      const vidDur = Number.isFinite(vid.duration) && vid.duration > 0 ? vid.duration : 0;
      if (vidDur > 0 && lastSec > 0 && Math.abs(vidDur - lastSec) > 3.0) {
        const ratio = timeline.length > 1 ? idx / (timeline.length - 1) : 0;
        vid.currentTime = Math.max(0, Math.min(vidDur - 0.05, ratio * vidDur));
      } else {
        vid.currentTime = targetSec;
      }
    }
  }

  function handleVideoTimeUpdate(currentSec: number) {
    if (timeline.length === 0) return;
    const vid = videoRef.current;
    const lastSec = timeline[timeline.length - 1]?.sec ?? 0;
    const vidDur = vid && Number.isFinite(vid.duration) && vid.duration > 0 ? vid.duration : 0;
    if (vidDur > 0 && lastSec > 0 && Math.abs(vidDur - lastSec) > 3.0) {
      const ratio = Math.max(0, Math.min(1, currentSec / vidDur));
      setActiveIdx(Math.round(ratio * (timeline.length - 1)));
      return;
    }
    let closest = 0;
    let bestDiff = Infinity;
    for (let i = 0; i < timeline.length; i++) {
      const diff = Math.abs(timeline[i].sec - currentSec);
      if (diff < bestDiff) {
        bestDiff = diff;
        closest = i;
      }
    }
    setActiveIdx(closest);
  }

  const isCafe = snapshot.profile === "cafe";
  const cafe = snapshot.cafe;
  const market = snapshot.market;
  const dq = market?.dynamic_queue;

  // Live-synchronized frame metrics so KPI cards update in real time while video/CCTV plays!
  const liveOccTables = activePoint?.tables_occupied ?? cafe?.tables_occupied ?? 0;
  const liveTotalTables = cafe?.tables_total ?? 0;
  const liveOccPct =
    liveTotalTables > 0
      ? (liveOccTables / liveTotalTables) * 100
      : (cafe?.table_occupancy_pct ?? 0);
  const liveQueueLen = activePoint?.queue_len ?? dq?.current_queue_length ?? 0;
  const liveCamEntries = activePoint?.door_entries ?? snapshot.door_counter.camera_entries;
  const liveCamExits = activePoint?.door_exits ?? snapshot.door_counter.camera_exits;
  const liveFusedEntries = liveCamEntries + snapshot.door_counter.sensor_tof_entries;
  const liveNetInside = Math.max(
    0,
    liveFusedEntries - (liveCamExits + snapshot.door_counter.sensor_tof_exits)
  );
  const liveSeated = activePoint?.seated_count ?? 0;
  const liveStanding = activePoint?.standing_count ?? 0;

  async function handleInstantCapture() {
    const vid = videoRef.current;
    if (!vid || vid.readyState < 2 || snapBusy) return;
    setSnapBusy(true);
    try {
      const c = document.createElement("canvas");
      c.width = vid.videoWidth || 960;
      c.height = vid.videoHeight || 540;
      const ctx = c.getContext("2d");
      if (!ctx) return;
      ctx.drawImage(vid, 0, 0, c.width, c.height);
      const blob = await new Promise<Blob | null>((res) => c.toBlob(res, "image/jpeg", 0.9));
      if (!blob) return;
      const form = new FormData();
      form.append("file", blob, "instant_frame.jpg");
      form.append("camera_id", snapshot.camera_id);
      form.append("camera_name", snapshot.camera_name);
      form.append("profile", snapshot.profile);
      await api.analyzeImage(form);
      onReanalyzed?.();
    } catch {
      // ignore transient errors
    } finally {
      setSnapBusy(false);
    }
  }

  const peopleSeries = timeline.map((t) => t.total_people);
  const queueSeries = timeline.map((t) => t.queue_len);
  const labels = timeline.slice(-7).map((t) => t.label);

  const kpis = isCafe
    ? [
        {
          icon: "🪑",
          title: "Aktif Masa Doluluğu",
          value: `${fmt2(liveOccTables)} / ${fmt2(liveTotalTables)}`,
          deltaText: `%${fmt2(liveOccPct)}`,
          deltaSubtext: liveSeated > 0 ? `Pose: ${liveSeated} oturan` : "salon kapasitesi",
          tone: "emerald" as const,
          series: peopleSeries,
        },
        {
          icon: "🚪",
          title: "Kapı Füzyon Girişi",
          value: fmt2(liveFusedEntries),
          deltaText: `İçeride: ${fmt2(liveNetInside)}`,
          deltaSubtext: `Kamera ${fmt2(liveCamEntries)} · Çıkan ${fmt2(liveCamExits)}`,
          tone: "emerald" as const,
          series: peopleSeries.map((v, i) => v + i),
        },
        {
          icon: "🧹",
          title: "Temizlik & Servis",
          value: fmt2((cafe?.tables_needs_cleaning ?? 0) + (cafe?.tables_needs_service ?? 0)),
          deltaText: `${fmt2(cafe?.tables_needs_cleaning ?? 0)} temizlik`,
          deltaSubtext: `· ${fmt2(cafe?.tables_needs_service ?? 0)} servis bekliyor`,
          tone:
            (cafe?.tables_needs_cleaning ?? 0) + (cafe?.tables_needs_service ?? 0) > 0
              ? ("coral" as const)
              : ("emerald" as const),
          series: peopleSeries,
        },
        {
          icon: "⚡",
          title: cafe?.revpash_try ? "Gerçek RevPASH" : "Masa Devir Hızı",
          value: cafe?.revpash_try
            ? fmtTry(cafe.revpash_try)
            : `${fmt2(cafe?.total_turnovers ?? 0)} devir`,
          deltaText: sensors
            ? `${fmt2(sensors.env_power.co2_ppm)} ppm CO₂`
            : `Ort. ${fmt2(snapshot.avg_dwell_sec)} sn`,
          deltaSubtext: "konfor & verim",
          tone: "emerald" as const,
          series: peopleSeries,
        },
      ]
    : [
        {
          icon: "🛒",
          title: "Anlık Kasa Kuyruğu",
          value: `${fmt2(liveQueueLen)} kişi`,
          deltaText: `Zirve: ${fmt2(dq?.peak_queue_length ?? 0)}`,
          deltaSubtext: `Ort: ${fmt2(dq?.avg_queue_length ?? 0)} kişi`,
          tone: dq?.bottleneck_alert ? ("coral" as const) : ("emerald" as const),
          series: queueSeries.length >= 2 ? queueSeries : peopleSeries,
        },
        {
          icon: "⏱️",
          title: "Kuyruk Bekleme & Vazgeçme",
          value: `${fmt2(dq?.avg_wait_sec ?? 0)} sn`,
          deltaText: `${fmt2(dq?.abandoned_count ?? 0)} vazgeçen`,
          deltaSubtext: `Maks: ${fmt2(dq?.max_wait_sec ?? 0)} sn`,
          tone: (dq?.abandoned_count ?? 0) > 0 ? ("coral" as const) : ("emerald" as const),
          series: queueSeries.length >= 2 ? queueSeries : peopleSeries,
        },
        {
          icon: "🚪",
          title: "Mağaza Giriş (Kamera+ToF)",
          value: fmt2(liveFusedEntries),
          deltaText: `${fmt2(snapshot.unique_visitors)} tekil`,
          deltaSubtext: `İçeride net: ${fmt2(liveNetInside)}`,
          tone: "emerald" as const,
          series: peopleSeries,
        },
        {
          icon: "📦",
          title: "En Yoğun Reyon",
          value: snapshot.hottest_region,
          deltaText: `Ort. ${fmt2(snapshot.avg_dwell_sec)} sn`,
          deltaSubtext: "reyon etkileşim süresi",
          tone: "emerald" as const,
          series: peopleSeries,
        },
      ];

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "18px" }}>
      {/* Row 1: 4-Column Catalox KPI Sparkline Well */}
      {showStats && (
        <div class="kpi-well">
          {kpis.map((k) => (
            <KpiSparklineCard key={k.title} {...k} labels={labels.length ? labels : undefined} />
          ))}
        </div>
      )}

      {/* Row 2: Balanced 7 / 5 Bento Split — Compact Visual Player + Timeline | Live Readout & Alerts */}
      <div class="bento-split">
        {/* Left (7 cols): Compact Media Card + Synchronized Timeline Scrubber */}
        <div
          class="surface-card"
          style={{ padding: "14px 16px", display: "flex", flexDirection: "column", gap: "12px" }}
        >
          <div
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: "10px",
              flexWrap: "wrap",
            }}
          >
            <div>
              <div style={{ fontWeight: 700, fontSize: "14px", color: "#111827" }}>
                Görsel Analiz &amp; Kayıt Oynatıcı
              </div>
              <div style={{ display: "flex", alignItems: "center", gap: "8px", flexWrap: "wrap", marginTop: "3px" }}>
                <span style={{ fontSize: "11.5px", color: "var(--text-muted)" }}>
                  {snapshot.processed_frames} işlenen kare · {fmt2(snapshot.effective_fps)} FPS · KVKK Blur
                </span>
                {snapshot.has_source_video && (
                  <div style={{ display: "inline-flex", alignItems: "center", gap: "4px", flexWrap: "wrap" }}>
                    {onToggleLiveCctv && (
                      <button
                        type="button"
                        class={`btn btn-sm ${isStreaming ? "btn-danger-soft" : "btn-primary"}`}
                        style={{ height: "26px", padding: "0 9px", fontSize: "11px" }}
                        disabled={liveBusy}
                        onClick={async () => {
                          setLiveBusy(true);
                          try {
                            await onToggleLiveCctv();
                          } finally {
                            setLiveBusy(false);
                          }
                        }}
                        title="Videoyu gerçek zamanlı aktif CCTV kamerası gibi kare kare canlı analiz et"
                      >
                        {isStreaming ? "⏹ Canlı CCTV Durdur" : "🔴 Canlı CCTV İzle"}
                      </button>
                    )}
                    {!isStreaming && (
                      <>
                        <select
                          class="select-ctrl"
                          style={{ width: "auto", height: "26px", fontSize: "11px", padding: "0 8px" }}
                          value={fpsChoice}
                          onChange={(e) => setFpsChoice(Number((e.target as HTMLSelectElement).value))}
                          title="Bu video için saniyede işlenecek kare sayısı"
                        >
                          <option value={0}>FPS: Otomatik</option>
                          <option value={1}>1 FPS</option>
                          <option value={2}>2 FPS</option>
                          <option value={4}>4 FPS</option>
                          <option value={8}>8 FPS</option>
                        </select>
                        <button
                          type="button"
                          class="btn btn-sm btn-outline"
                          style={{ height: "26px", padding: "0 8px", fontSize: "11px" }}
                          disabled={fpsBusy}
                          onClick={applyVideoFps}
                        >
                          {fpsBusy ? "İşleniyor..." : "↻ Uygula"}
                        </button>
                        <button
                          type="button"
                          class="btn btn-sm btn-outline"
                          style={{ height: "26px", padding: "0 8px", fontSize: "11px" }}
                          disabled={snapBusy}
                          onClick={handleInstantCapture}
                          title="Mevcut video karesini anında Pose + SAHI ile analiz et"
                        >
                          {snapBusy ? "Analiz..." : "📸 Anlık Kare"}
                        </button>
                      </>
                    )}
                  </div>
                )}
              </div>
            </div>

            <div style={{ display: "flex", alignItems: "center", gap: "6px", flexWrap: "wrap" }}>
              <div class="segmented-group">
                <button
                  class={`seg-btn ${showVideoBg ? "active" : ""}`}
                  onClick={() => setShowVideoBg((v) => !v)}
                  title="Arka planda video/kamera görüntüsünü aç veya kapat"
                >
                  Video
                </button>
                <button
                  class={`seg-btn ${showKvkkBlur ? "active" : ""}`}
                  onClick={() => setShowKvkkBlur((v) => !v)}
                  title="Video oynarken tespit edilen yüz/baş bölgelerini KVKK 6698 gereği anlık bulanıklaştır"
                >
                  KVKK Blur
                </button>
                <button
                  class={`seg-btn ${showTwinOverlay ? "active" : ""}`}
                  onClick={() => setShowTwinOverlay((v) => !v)}
                  title="Masa/reyon poligonları ve tespit edilen kişi noktalarını video üstünde göster"
                >
                  Bölge &amp; Kişi (İkiz)
                </button>
                <button
                  class={`seg-btn ${showHeatmapOverlay ? "active" : ""}`}
                  onClick={() => setShowHeatmapOverlay((v) => !v)}
                  title="Canlı ısı haritası katmanını video üstünde göster"
                >
                  Isı Haritası
                </button>
              </div>
              {showHeatmapOverlay && (
                <button
                  class="btn-outline"
                  style={{ height: "30px", padding: "0 9px", fontSize: "11px" }}
                  onClick={() =>
                    setHeatScope((s) => (s === "cumulative" ? "window" : "cumulative"))
                  }
                  title="Isı haritası birikim modu"
                >
                  {heatScope === "cumulative" ? "Isı: 0→An" : "Isı: Anlık"}
                </button>
              )}
            </div>
          </div>

          {activeJob && (
            <JobProgressBanner
              job={activeJob}
              cancelling={cancellingJob}
              onCancel={async () => {
                setCancellingJob(true);
                await api.cancelJob(activeJob.job_id).catch(() => {});
              }}
            />
          )}

          <DigitalTwinCanvas
            snapshot={snapshot}
            showVideoBg={showVideoBg}
            showKvkkBlur={showKvkkBlur}
            showHeatmapOverlay={showHeatmapOverlay}
            showTwinOverlay={showTwinOverlay}
            heatScope={heatScope}
            isStreaming={isStreaming}
            isPlaying={isPlaying}
            videoRef={videoRef}
            timeline={timeline}
            activeIdx={safeIdx}
            activePoint={activePoint}
            onVideoTimeUpdate={handleVideoTimeUpdate}
            onVideoPlayState={setIsPlaying}
            onCleanTable={onCleanTable}
          />

          {isStreaming && (
            <div
              style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                flexWrap: "wrap",
                gap: "8px",
                padding: "8px 11px",
                borderRadius: "9px",
                background: "var(--emerald-bg)",
                border: "1px solid rgba(16, 185, 129, 0.28)",
                fontSize: "11.5px",
              }}
            >
              <div style={{ display: "flex", alignItems: "center", gap: "8px", flexWrap: "wrap" }}>
                <span class="status-pill coral" style={{ fontWeight: 700 }}>
                  ● CANLI AKIŞ
                </span>
                <span style={{ fontWeight: 600, color: "#111827" }}>
                  İşlenen Kare: <strong>{snapshot.processed_frames}</strong>
                </span>
                <span style={{ color: "var(--text-secondary)" }}>
                  · Hız: <strong>{fmt2(snapshot.effective_fps)} FPS</strong>
                </span>
                <span style={{ color: "var(--text-secondary)" }}>
                  · Model: <strong>{snapshot.model_label}</strong>
                </span>
              </div>
              <span class="status-pill emerald">
                KVKK Yüz Blur + ByteTrack Canlı Aktif
              </span>
            </div>
          )}

          <TimelinePlayer
            timeline={timeline}
            profile={snapshot.profile}
            activeIdx={safeIdx}
            isPlaying={isPlaying}
            onTogglePlay={handleTogglePlay}
            onSeekIndex={handleSeekIndex}
          />
        </div>

        {/* Right (5 cols): Synchronized Timeline Telemetry + Operational Advisory + Alerts */}
        <div style={{ display: "flex", flexDirection: "column", gap: "14px" }}>
          {/* Synchronized Second CV Readout Card */}
          <div class="surface-card" style={{ padding: "15px 16px", display: "flex", flexDirection: "column", gap: "12px" }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <span style={{ fontWeight: 700, fontSize: "13.5px" }}>
                Seçili Zaman Dilimi CV Ölçümü
              </span>
              <span class="status-pill indigo mono-code">
                {fmtTime(activePoint?.sec ?? 0)}
              </span>
            </div>

            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "10px" }}>
              <div
                style={{
                  background: "var(--bg-subtle)",
                  border: "1px solid var(--border-subtle)",
                  borderRadius: "10px",
                  padding: "10px 12px",
                }}
              >
                <div class="metric-label">Anlık Tespit Edilen Kişi</div>
                <div class="tabular-nums" style={{ fontSize: "20px", fontWeight: 700, marginTop: "2px" }}>
                  {fmt2(activePoint?.total_people ?? snapshot.current_occupancy)}
                </div>
              </div>
              <div
                style={{
                  background: "var(--bg-subtle)",
                  border: "1px solid var(--border-subtle)",
                  borderRadius: "10px",
                  padding: "10px 12px",
                }}
              >
                <div class="metric-label">{isCafe ? "Dolu Masa (O An)" : "Kasa Kuyruğu (O An)"}</div>
                <div class="tabular-nums" style={{ fontSize: "20px", fontWeight: 700, marginTop: "2px" }}>
                  {isCafe
                    ? fmt2(activePoint?.tables_occupied ?? cafe?.tables_occupied ?? 0)
                    : fmt2(activePoint?.queue_len ?? dq?.current_queue_length ?? 0)}
                </div>
              </div>
            </div>

            {/* Pure Objective Summary Strip (no prescriptive commentary) */}
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: "8px" }}>
              <div style={{ padding: "8px 10px", borderRadius: "9px", background: "var(--bg-subtle)", border: "1px solid var(--border-subtle)" }}>
                <div class="metric-label">Pose (Oturan/Ayakta)</div>
                <div class="tabular-nums" style={{ fontWeight: 700, fontSize: "14px", marginTop: "2px" }}>
                  {liveSeated} / {liveStanding}
                </div>
              </div>
              <div style={{ padding: "8px 10px", borderRadius: "9px", background: "var(--bg-subtle)", border: "1px solid var(--border-subtle)" }}>
                <div class="metric-label">Tekil Tespit</div>
                <div class="tabular-nums" style={{ fontWeight: 700, fontSize: "14px", marginTop: "2px" }}>
                  {fmt2(snapshot.unique_visitors)}
                </div>
              </div>
              <div style={{ padding: "8px 10px", borderRadius: "9px", background: "var(--bg-subtle)", border: "1px solid var(--border-subtle)" }}>
                <div class="metric-label">Zirve / Ort. Süre</div>
                <div class="tabular-nums" style={{ fontWeight: 700, fontSize: "14px", marginTop: "2px" }}>
                  {fmt2(snapshot.peak_occupancy)} · {fmt2(snapshot.avg_dwell_sec)}s
                </div>
              </div>
            </div>
          </div>

          {/* Operational Alerts Card */}
          <div
            class="surface-card"
            style={{
              padding: "15px 16px",
              flex: 1,
              display: "flex",
              flexDirection: "column",
              gap: "8px",
            }}
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <span style={{ fontWeight: 700, fontSize: "13.5px" }}>Operasyonel Uyarılar</span>
              <span class="tag-chip">{snapshot.alerts.length} kayıt</span>
            </div>
            <div
              style={{
                display: "flex",
                flexDirection: "column",
                gap: "7px",
                maxHeight: "205px",
                overflowY: "auto",
              }}
            >
              {snapshot.alerts.slice(-5).reverse().map((a, idx) => (
                <div
                  key={idx}
                  style={{
                    padding: "9px 11px",
                    borderRadius: "9px",
                    background: "var(--bg-subtle)",
                    border: "1px solid var(--border-subtle)",
                    display: "flex",
                    justifyContent: "space-between",
                    gap: "8px",
                  }}
                >
                  <div>
                    <div style={{ display: "flex", alignItems: "center", gap: "6px" }}>
                      <span
                        class={`status-pill ${
                          a.severity === "high"
                            ? "coral"
                            : a.severity === "medium"
                            ? "amber"
                            : "emerald"
                        }`}
                      >
                        {a.category}
                      </span>
                      <span style={{ fontWeight: 600, fontSize: "12px" }}>{a.title}</span>
                    </div>
                    <div style={{ fontSize: "11.5px", color: "var(--text-muted)", marginTop: "3px" }}>
                      {a.detail}
                    </div>
                  </div>
                  <span class="mono-code" style={{ fontSize: "10.5px", color: "var(--text-faint)", flexShrink: 0 }}>
                    {a.timestamp_label}
                  </span>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>

      {/* Row 3: Catalox Search + Segmented Filter Toolbar */}
      <div class="toolbar-row">
        <div class="search-box">
          <span style={{ color: "#9CA3AF" }}>🔍</span>
          <input
            placeholder={isCafe ? "Masa veya bölge ara..." : "Reyon veya kasa bölgesi ara..."}
            value={search}
            onInput={(e) => setSearch((e.target as HTMLInputElement).value)}
          />
        </div>

        {isCafe ? (
          <div class="segmented-group">
            {[
              { id: "all", label: "Tümü" },
              { id: "empty", label: "Boş" },
              { id: "occupied", label: "Dolu" },
              { id: "needs_cleaning", label: "Temizlenmeli" },
              { id: "service", label: "Servis Bekleyen" },
            ].map((f) => (
              <button
                key={f.id}
                class={`seg-btn ${filter === f.id ? "active" : ""}`}
                onClick={() => setFilter(f.id)}
              >
                {f.label}
              </button>
            ))}
          </div>
        ) : (
          <div class="segmented-group">
            {[
              { id: "all", label: "Tüm Reyonlar" },
              { id: "high", label: "Yüksek Etkileşim (>=%50)" },
              { id: "transit", label: "Hızlı Geçiş Koridoru" },
            ].map((f) => (
              <button
                key={f.id}
                class={`seg-btn ${filter === f.id ? "active" : ""}`}
                onClick={() => setFilter(f.id)}
              >
                {f.label}
              </button>
            ))}
          </div>
        )}
      </div>

      {/* Row 4: 3-Column Catalox Modular Detail Cards */}
      {snapshot.regions.length === 0 ? (
        <div
          class="surface-card"
          style={{
            padding: "18px 20px",
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: "12px",
            flexWrap: "wrap",
          }}
        >
          <div>
            <div style={{ fontWeight: 700, fontSize: "13.5px", color: "#111827" }}>
              Bu kamera için özel bölge (masa / reyon / personel barı) henüz çizilmedi
            </div>
            <div style={{ fontSize: "12px", color: "var(--text-muted)", marginTop: "3px" }}>
              Kişi tespiti, ısı haritası ve kuyruk analizi otomatik çalışıyor. Kendi kamera açına göre masa veya barista alanlarını sol menüdeki <strong>Bölge &amp; Kişi Çizici</strong> üzerinden çizebilirsin.
            </div>
          </div>
        </div>
      ) : isCafe ? (
        <div class="card-grid-3">
          {(cafe?.tables || [])
            .filter((t) => t.name.toLowerCase().includes(search.toLowerCase()))
            .filter((t) => {
              if (filter === "all") return true;
              if (filter === "service") return t.needs_service;
              return t.status === filter;
            })
            .map((t) => {
              const liveStatus = activePoint?.table_states?.[t.table_id] ?? t.status;
              const liveCustomers =
                activePoint?.region_counts?.[t.table_id] ?? t.current_customers;
              const badgeTone = t.needs_service
                ? ("coral" as const)
                : liveStatus === "needs_cleaning"
                ? ("amber" as const)
                : liveStatus === "occupied"
                ? ("indigo" as const)
                : ("emerald" as const);
              const badgeText = t.needs_service
                ? "Servis Bekliyor"
                : liveStatus === "needs_cleaning"
                ? "Temizlenmeli"
                : liveStatus === "occupied"
                ? "Dolu"
                : "Müsait (Boş)";

              const tags = [
                `LED: ${t.led_color.toUpperCase()}`,
                t.sensor_load_grams !== null
                  ? `HX711: ${fmt2(t.sensor_load_grams)} g`
                  : "Kamera Isı Grid",
                t.waiter_call_active
                  ? "Çağrı Butonu Aktif"
                  : `${fmt2(liveCustomers)} Müşteri`,
              ];

              return (
                <DetailMetricCard
                  key={t.table_id}
                  icon="☕"
                  title={t.name}
                  subtitle="Kafe Oturma & Akıllı Masa Düğümü"
                  code={`ID: ${t.table_id.toUpperCase()}`}
                  badgeText={badgeText}
                  badgeTone={badgeTone}
                  tags={tags}
                  progressLabel="Doluluk Oranı"
                  progressPct={t.occupancy_pct}
                  progressRight={`%${fmt2(t.occupancy_pct)}`}
                  actionLabel={t.status === "needs_cleaning" ? "✓ Temizlendi" : undefined}
                  onAction={
                    t.status === "needs_cleaning" ? () => onCleanTable(t.table_id) : undefined
                  }
                  metrics={[
                    { label: "Anlık Oturum", value: `${fmt2(t.current_session_sec)} sn` },
                    { label: "Garson Bekleme", value: `${fmt2(t.waiter_wait_sec)} sn` },
                    { label: "Devir", value: fmt2(t.turnover_count) },
                  ]}
                />
              );
            })}
        </div>
      ) : (
        <div class="card-grid-3">
          {dq && (
            <DetailMetricCard
              icon="🧾"
              title="Kasa Dinamik Kuyruk Ölçümü"
              subtitle="Poligonsuz BFS / DBSCAN Kuyruk Takibi"
              code={`MOD: ${dq.mode.toUpperCase()}`}
              badgeText={
                dq.current_queue_length >= 3
                  ? `${fmt2(dq.current_queue_length)} Kişi Kuyrukta`
                  : "Kuyruk Yok"
              }
              badgeTone={dq.current_queue_length >= 4 ? "coral" : "emerald"}
              tags={[
                "Baş Mesafe Ölçekli",
                `Vazgeçen: ${fmt2(dq.abandoned_count)}`,
                `Ort: ${fmt2(dq.avg_queue_length)} kişi`,
              ]}
              progressLabel="Anlık Kuyruk"
              progressPct={Math.min(100, (dq.current_queue_length / 8) * 100)}
              progressRight={`${fmt2(dq.current_queue_length)} kişi`}
              metrics={[
                { label: "Ort. Bekleme", value: `${fmt2(dq.avg_wait_sec)} sn` },
                { label: "Zirve Kuyruk", value: `${fmt2(dq.peak_queue_length)} kişi` },
                { label: "Maks. Bekleme", value: `${fmt2(dq.max_wait_sec)} sn` },
              ]}
            />
          )}

          {(market?.aisles || [])
            .filter((a) => a.name.toLowerCase().includes(search.toLowerCase()))
            .filter((a) => {
              if (filter === "high") return a.engagement_rate_pct >= 50;
              if (filter === "transit") return a.engagement_rate_pct < 50;
              return true;
            })
            .map((a) => (
              <DetailMetricCard
                key={a.region_id}
                icon="🛍️"
                title={a.name}
                subtitle={a.category}
                code={`ZONE: ${a.region_id.toUpperCase()}`}
                badgeText={a.engagement_rate_pct >= 50 ? "Yüksek İlgi" : "Geçiş Koridoru"}
                badgeTone={a.engagement_rate_pct >= 50 ? "emerald" : "indigo"}
                tags={["Hız Vektör Analizi", `Ort. ${fmt2(a.avg_dwell_sec)} sn`, "KVKK Uyumlu"]}
                progressLabel="İnceleme Oranı"
                progressPct={a.engagement_rate_pct}
                progressRight={`%${fmt2(a.engagement_rate_pct)}`}
                metrics={[
                  { label: "İnceleyen", value: `${fmt2(a.engaged_visitors)} kişi` },
                  { label: "Transit Geçen", value: `${fmt2(a.transit_visitors)} kişi` },
                  { label: "Toplam", value: fmt2(a.total_visitors) },
                ]}
              />
            ))}
        </div>
      )}

      {/* v1-Inspired Catalox Analytics Strip: Zone Breakdown Bars + Door/Next-Free-Table/RevPASH Summary */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(300px, 1fr))",
          gap: "14px",
        }}
      >
        <div class="card">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "10px" }}>
            <div>
              <div style={{ fontWeight: 600, fontSize: "13.5px" }}>Bölge Bazlı Yoğunluk Dağılımı</div>
              <div class="muted" style={{ fontSize: "11.5px" }}>
                Tekil ziyaretçi, zirve doluluk ve ortalama kalma süresi (v1 CV Motoru)
              </div>
            </div>
            <span class="pill pill-indigo">{snapshot.regions.length} Bölge</span>
          </div>
          {snapshot.regions.length === 0 ? (
            <div class="muted" style={{ fontSize: "12px", padding: "8px 0" }}>
              Bu kamera için tanımlı bölge bulunmuyor.
            </div>
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: "10px" }}>
              {(() => {
                const maxVis = Math.max(1, ...snapshot.regions.map((r) => r.unique_visitors || 0));
                return snapshot.regions.map((r) => {
                  const pct = Math.min(100, Math.round(((r.unique_visitors || 0) / maxVis) * 100));
                  return (
                    <div key={`zb-${r.id}`}>
                      <div style={{ display: "flex", justifyContent: "space-between", fontSize: "12px", marginBottom: "4px" }}>
                        <span style={{ fontWeight: 600, color: "var(--text-primary)" }}>
                          {r.name}
                          <span class="muted" style={{ fontWeight: 400, marginLeft: "6px", fontSize: "11px" }}>
                            ({r.kind === "table" ? "Masa" : r.kind === "exclusion" ? "Personel" : "Reyon / Kasa"})
                          </span>
                        </span>
                        <span style={{ fontVariantNumeric: "tabular-nums", color: "var(--text-secondary)" }}>
                          <strong>{fmt2(r.unique_visitors)}</strong> tekil · Zirve {fmt2(r.peak_occupancy)} · {fmt2(r.avg_dwell_sec)} sn
                        </span>
                      </div>
                      <div style={{ height: "7px", borderRadius: "999px", background: "var(--surface-well)", overflow: "hidden" }}>
                        <div
                          style={{
                            width: `${pct}%`,
                            height: "100%",
                            borderRadius: "999px",
                            background: r.color_hex || "var(--accent)",
                          }}
                        />
                      </div>
                    </div>
                  );
                });
              })()}
            </div>
          )}
        </div>

        <div class="card">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "10px" }}>
            <div>
              <div style={{ fontWeight: 600, fontSize: "13.5px" }}>
                {isCafe ? "Kafe Operasyon & Kapı Özeti" : "Market Akış & Kapı Özeti"}
              </div>
              <div class="muted" style={{ fontSize: "11.5px" }}>
                Giriş/çıkış sayacı, dışlanan personel ve anlık kapasite metrikleri
              </div>
            </div>
            <span class={`pill ${snapshot.door_counter.enabled ? "pill-emerald" : "pill-neutral"}`}>
              {snapshot.door_counter.enabled ? "Kapı Aktif" : "Kapı Çizilmedi"}
            </span>
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: "8px", marginBottom: "10px" }}>
            <div style={{ padding: "8px 10px", borderRadius: "8px", background: "var(--surface-well)", border: "1px solid var(--border-subtle)" }}>
              <div class="muted" style={{ fontSize: "11px" }}>Giren / Çıkan</div>
              <div style={{ fontWeight: 700, fontSize: "15px", marginTop: "2px" }}>
                {fmt2(snapshot.door_counter.fused_entries)} / {fmt2(snapshot.door_counter.fused_exits)}
              </div>
            </div>
            <div style={{ padding: "8px 10px", borderRadius: "8px", background: "var(--surface-well)", border: "1px solid var(--border-subtle)" }}>
              <div class="muted" style={{ fontSize: "11px" }}>Net İçeride</div>
              <div style={{ fontWeight: 700, fontSize: "15px", marginTop: "2px" }}>
                {fmt2(Math.max(0, snapshot.door_counter.net_inside))}
              </div>
            </div>
            <div style={{ padding: "8px 10px", borderRadius: "8px", background: "var(--surface-well)", border: "1px solid var(--border-subtle)" }}>
              <div class="muted" style={{ fontSize: "11px" }}>
                {isCafe ? "Dışlanan Personel" : "Zirve Kuyruk"}
              </div>
              <div style={{ fontWeight: 700, fontSize: "15px", marginTop: "2px" }}>
                {isCafe ? fmt2(cafe?.excluded_count ?? 0) : fmt2(dq?.peak_queue_length ?? 0)}
              </div>
            </div>
          </div>
          {isCafe ? (
            <div style={{ display: "flex", flexWrap: "wrap", gap: "8px", fontSize: "12px", color: "var(--text-secondary)" }}>
              <span class="pill pill-neutral">Toplam Devir: <strong>{fmt2(cafe?.total_turnovers ?? 0)}</strong></span>
              <span class="pill pill-neutral">
                RevPASH: <strong>{cafe?.revpash_try != null ? fmtTry(cafe.revpash_try) : "POS CSV Gerekli"}</strong>
              </span>
              {cafe?.next_free_table && (
                <span class="pill pill-emerald">
                  Sıradaki Boş Masa: <strong>{cafe.next_free_table.name}</strong> ({cafe.next_free_table.eta_label})
                </span>
              )}
            </div>
          ) : (
            <div style={{ display: "flex", flexWrap: "wrap", gap: "8px", fontSize: "12px", color: "var(--text-secondary)" }}>
              <span class="pill pill-neutral">Ort. Kuyruk Bekleme: <strong>{fmt2(dq?.avg_wait_sec ?? 0)} sn</strong></span>
              <span class="pill pill-neutral">Maks. Bekleme: <strong>{fmt2(dq?.max_wait_sec ?? 0)} sn</strong></span>
              <span class="pill pill-neutral">Kuyruktan Vazgeçen: <strong>{fmt2(dq?.abandoned_count ?? 0)}</strong></span>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
