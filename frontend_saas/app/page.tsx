"use client";

import React, { useEffect, useState } from "react";
import {
  Activity,
  Armchair,
  Download,
  FileSpreadsheet,
  Flame,
  LayoutDashboard,
  Pentagon,
  Radio,
  ShieldCheck,
  SlidersHorizontal,
  Upload,
  Video,
  X,
} from "lucide-react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { CafeModePanel } from "@/components/CafeModePanel";
import { LiveStreamPanel } from "@/components/LiveStreamPanel";
import { PolygonEditor } from "@/components/PolygonEditor";
import { PosCsvPanel } from "@/components/PosCsvPanel";
import { SettingsPanel } from "@/components/SettingsPanel";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import {
  API_BASE,
  analyzeUploadedVideo,
  fetchCameraDetail,
  fetchCameras,
  fetchLiveStatus,
  mediaUrl,
  snapshotUrl,
  type CameraDetail,
  type CameraSummary,
  type LiveStatus,
  type ModeType,
} from "@/lib/api";

type TabId = "overview" | "live" | "polygons" | "cafe" | "pos" | "settings";

const BAR_COLORS = ["#10b981", "#3b82f6", "#8b5cf6", "#f59e0b", "#06b6d4"];

export default function RetailVisionSaaSPage() {
  const [cameras, setCameras] = useState<CameraSummary[]>([]);
  const [selectedId, setSelectedId] = useState<string>("");
  const [detail, setDetail] = useState<CameraDetail | null>(null);
  const [activeTab, setActiveTab] = useState<TabId>("overview");
  const [mediaView, setMediaView] = useState<"video" | "heatmap">("video");
  const [cacheBust, setCacheBust] = useState<number>(() => Date.now());
  const [loading, setLoading] = useState(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [uploadOpen, setUploadOpen] = useState(false);
  const [upCamName, setUpCamName] = useState("Kafe Test Kamerasi");
  const [upMode, setUpMode] = useState<ModeType>("cafe");
  const [upFile, setUpFile] = useState<File | null>(null);
  const [uploadAutoDiscover, setUploadAutoDiscover] = useState<boolean>(true);
  const [upBusy, setUpBusy] = useState(false);
  const [upElapsed, setUpElapsed] = useState(0);
  const [upStatus, setUpStatus] = useState<string | null>(null);
  const [liveStatus, setLiveStatus] = useState<LiveStatus | null>(null);
  const [liveStreamKey, setLiveStreamKey] = useState<number>(() => Date.now());

  const isLiveCamera = Boolean(
    detail &&
      (detail.source_video?.startsWith("live:") ||
        detail.annotated_video?.endsWith(".jpg") ||
        detail.annotated_video?.includes("/live/stream/"))
  );

  const isActivelyStreaming = Boolean(
    liveStatus?.running && liveStatus.camera_id && liveStatus.camera_id === selectedId
  );

  useEffect(() => {
    const syncLiveStatus = () => {
      fetchLiveStatus()
        .then((nextStatus) => setLiveStatus(nextStatus))
        .catch(() => {});
    };
    syncLiveStatus();
    const statusTimer = setInterval(syncLiveStatus, 3000);
    return () => clearInterval(statusTimer);
  }, []);

  useEffect(() => {
    if (isActivelyStreaming) {
      setLiveStreamKey(Date.now());
    }
  }, [isActivelyStreaming, selectedId]);

  useEffect(() => {
    if (!isActivelyStreaming || !selectedId) return;
    const dataTimer = setInterval(() => {
      fetchCameraDetail(selectedId)
        .then((camDetail) => {
          setDetail(camDetail);
          setCacheBust(Date.now());
        })
        .catch(() => {});
    }, 5000);
    return () => clearInterval(dataTimer);
  }, [isActivelyStreaming, selectedId]);

  useEffect(() => {
    const camPoll = setInterval(() => {
      fetchCameras()
        .then((list) => setCameras(list))
        .catch(() => {});
    }, 8000);
    return () => clearInterval(camPoll);
  }, []);

  useEffect(() => {
    if (!upBusy) {
      setUpElapsed(0);
      return;
    }
    const timer = setInterval(() => setUpElapsed((s) => s + 1), 1000);
    return () => clearInterval(timer);
  }, [upBusy]);

  async function refreshCameras(targetId?: string) {
    setLoading(true);
    setErrorMsg(null);
    try {
      const list = await fetchCameras();
      setCameras(list);
      const nextId = targetId || selectedId || list[0]?.camera_id || "";
      if (nextId) {
        setSelectedId(nextId);
        const camDetail = await fetchCameraDetail(nextId);
        setDetail(camDetail);
        setCacheBust(Date.now());
      }
    } catch (err) {
      setErrorMsg(
        err instanceof Error
          ? err.message
          : "FastAPI sunucusuna (http://127.0.0.1:8000) baglanilamadi."
      );
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    refreshCameras();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  async function handleSelectCamera(camId: string) {
    setSelectedId(camId);
    setErrorMsg(null);
    try {
      const camDetail = await fetchCameraDetail(camId);
      setDetail(camDetail);
      setCacheBust(Date.now());
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Kamera verisi alinamadi.");
    }
  }

  async function handleVideoUploadSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!upFile) {
      setUpStatus("Lutfen bir video dosyasi (.mp4, .avi, .mov) secin.");
      return;
    }
    setUpBusy(true);
    setUpStatus(
      uploadAutoDiscover
        ? "Video RF-DETR (Apache-2.0) ile otomatik bolge kesfi + ByteTrack (+ KVKK yuz bulaniklastirma) ile isleniyor..."
        : "Video RF-DETR (Apache-2.0) + ByteTrack (+ KVKK yuz bulaniklastirma) ile isleniyor..."
    );
    try {
      const form = new FormData();
      form.append("file", upFile);
      form.append("camera_name", upCamName);
      form.append("mode", upMode);
      const res = await analyzeUploadedVideo(form, { autoDiscover: uploadAutoDiscover });
      const summarySuffix = res.auto_discover_summary ? ` · ${res.auto_discover_summary}` : "";
      setUpStatus(
        `Tamamlandi! ${res.kpis.unique_visitors} tekil musteri analiz edildi.${summarySuffix}`
      );
      await refreshCameras(res.camera_id);
      setTimeout(() => {
        setUploadOpen(false);
        setUpStatus(null);
        setUpFile(null);
      }, 800);
    } catch (err) {
      setUpStatus(`Hata: ${err instanceof Error ? err.message : "Analiz basarisiz"}`);
    } finally {
      setUpBusy(false);
    }
  }

  const maxZoneVisitors = Math.max(
    1,
    ...(detail?.zones.map((z) => z.unique_visitors) || [1])
  );

  return (
    <div className="min-h-screen flex flex-col">
      {/* Top SaaS Navbar */}
      <header className="sticky top-0 z-30 border-b border-slate-800/80 bg-slate-950/90 backdrop-blur-md">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 py-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-emerald-400 to-cyan-500 flex items-center justify-center shadow-lg shadow-cyan-500/20">
              <Video className="w-5 h-5 text-slate-950" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base sm:text-lg font-bold tracking-tight text-white">
                  Retail Vision AI
                </h1>
                <Badge variant="emerald">V2 · Apache-2.0</Badge>
              </div>
              <p className="text-xs text-slate-400">
                RF-DETR (Apache-2.0) + ByteTrack · Kapi &amp; Masa Durum · Kuyruk Analitigi
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <Badge variant="emerald" className="py-1 px-2.5">
              <ShieldCheck className="w-3.5 h-3.5" />
              KVKK 6698 Anonimlestirme Aktif
            </Badge>

            <select
              data-testid="camera-select"
              value={selectedId}
              onChange={(e) => handleSelectCamera(e.target.value)}
              className="text-xs sm:text-sm bg-slate-900 border border-slate-700 text-slate-100 rounded-lg px-3 py-1.5 focus:outline-none focus:border-cyan-400"
            >
              {cameras.length === 0 ? (
                <option value="">Kamera bulunamadi</option>
              ) : (
                cameras.map((c) => (
                  <option key={c.camera_id} value={c.camera_id}>
                    {c.name}
                  </option>
                ))
              )}
            </select>

            {selectedId && (
              <a
                href={`${API_BASE}/api/v1/reports/daily-export?camera_id=${encodeURIComponent(
                  selectedId
                )}`}
                download
                className="inline-flex items-center gap-1.5 h-8 px-2.5 rounded-lg text-xs font-medium bg-emerald-500/15 hover:bg-emerald-500/25 text-emerald-300 border border-emerald-500/30 transition"
              >
                <Download className="w-3.5 h-3.5" /> Gun Sonu Raporu (CSV)
              </a>
            )}

            <Button size="sm" variant="secondary" onClick={() => setActiveTab("live")}>
              <Radio className="w-3.5 h-3.5 text-rose-400" /> Canli Takip
            </Button>

            <Button size="sm" onClick={() => setUploadOpen(true)}>
              <Upload className="w-3.5 h-3.5" /> Yeni Video Analiz Et
            </Button>
          </div>
        </div>

        {/* Sub-navigation Tabs */}
        <div className="max-w-7xl mx-auto px-4 sm:px-6 flex items-center gap-1 overflow-x-auto border-t border-slate-800/60 py-1.5">
          {[
            { id: "overview" as const, label: "Genel Bakis", icon: LayoutDashboard },
            { id: "live" as const, label: "Canli Takip (MJPEG)", icon: Radio },
            { id: "polygons" as const, label: "Poligon & Kapi Cizgisi", icon: Pentagon },
            { id: "cafe" as const, label: "Masa & Oturum Analizi", icon: Armchair },
            { id: "pos" as const, label: "POS CSV & Birlesik Rapor", icon: FileSpreadsheet },
            { id: "settings" as const, label: "Ayarlar", icon: SlidersHorizontal },
          ].map((tab) => {
            const Icon = tab.icon;
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                data-testid={`tab-${tab.id}`}
                onClick={() => setActiveTab(tab.id)}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium whitespace-nowrap transition ${
                  active
                    ? "bg-cyan-500/15 text-cyan-300 border border-cyan-500/30"
                    : "text-slate-400 hover:text-slate-100 hover:bg-slate-800/60 border border-transparent"
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                {tab.label}
              </button>
            );
          })}
        </div>
      </header>

      <main className="max-w-7xl w-full mx-auto px-4 sm:px-6 py-6 flex-1 space-y-6">
        {errorMsg && (
          <div className="p-4 rounded-xl bg-rose-500/10 border border-rose-500/30 text-rose-300 text-xs sm:text-sm">
            {errorMsg}
          </div>
        )}

        {/* TAB 2: IN-BROWSER LIVE STREAM — kept mounted so tab switching never kills getDisplayMedia */}
        <div className={activeTab === "live" ? "" : "hidden"}>
          <LiveStreamPanel
            isVisible={activeTab === "live"}
            onStatusChange={setLiveStatus}
            onLiveStarted={(camId) => {
              setLiveStreamKey(Date.now());
              setTimeout(() => refreshCameras(camId), 2000);
            }}
            onLiveStopped={(camId) => {
              refreshCameras(camId);
            }}
          />
        </div>

        {activeTab !== "live" &&
          (loading && !detail ? (
            <Card>
              <CardContent className="py-16 text-center text-sm text-slate-400">
                FastAPI analitik verileri yukleniyor...
              </CardContent>
            </Card>
          ) : !detail ? (
            <Card>
              <CardContent className="py-16 text-center text-sm text-slate-400">
                Gosterilecek kamera verisi bulunamadi. Yeni bir video yukleyin.
              </CardContent>
            </Card>
          ) : (
            <>
              {/* TAB 1: OVERVIEW */}
              {activeTab === "overview" && (
                <div className="space-y-6">
                  {/* KPI Cards */}
                  <section className="grid grid-cols-2 lg:grid-cols-5 gap-3 sm:gap-4">
                    <Card>
                      <CardContent className="p-4">
                        <div className="flex items-center justify-between text-xs text-slate-400">
                          <span>Tekil Musteri (CV)</span>
                          <span className="text-cyan-400 font-semibold">ByteTrack</span>
                        </div>
                        <div className="text-2xl sm:text-3xl font-bold text-white mt-2">
                          {detail.kpis.unique_visitors}
                        </div>
                        <div className="text-[11px] text-slate-400 mt-1">
                          {detail.door_counter?.enabled
                            ? `${detail.door_counter.entries} giren · ${detail.door_counter.exits} cikan`
                            : `${detail.kpis.excluded_count ?? 0} dislanan (bar/personel)`}
                        </div>
                      </CardContent>
                    </Card>

                    <Card>
                      <CardContent className="p-4">
                        <div className="flex items-center justify-between text-xs text-slate-400">
                          <span>Anlik Zirve Doluluk</span>
                          <span className="text-amber-400 font-semibold">Peak</span>
                        </div>
                        <div className="text-2xl sm:text-3xl font-bold text-white mt-2">
                          {detail.kpis.peak_occupancy} kisi
                        </div>
                        <div className="text-[11px] text-slate-400 mt-1">
                          Dislama haric ayni karede maks.
                        </div>
                      </CardContent>
                    </Card>

                    <Card>
                      <CardContent className="p-4">
                        <div className="flex items-center justify-between text-xs text-slate-400">
                          <span>Ort. Kalma Suresi</span>
                          <span className="text-violet-400 font-semibold">Dwell</span>
                        </div>
                        <div className="text-2xl sm:text-3xl font-bold text-white mt-2">
                          {detail.kpis.avg_dwell_sec} sn
                        </div>
                        <div className="text-[11px] text-slate-400 mt-1">Musteri basi ortalama sure</div>
                      </CardContent>
                    </Card>

                    <Card>
                      <CardContent className="p-4">
                        <div className="flex items-center justify-between text-xs text-slate-400">
                          <span>En Yogun Saat</span>
                          <span className="text-emerald-400 font-semibold">Vardiya</span>
                        </div>
                        <div className="text-2xl sm:text-3xl font-bold text-emerald-400 mt-2">
                          {detail.kpis.peak_hour}
                        </div>
                        <div className="text-[11px] text-slate-400 mt-1">Peak hour yogunlugu</div>
                      </CardContent>
                    </Card>

                    <Card className="col-span-2 lg:col-span-1">
                      <CardContent className="p-4">
                        <div className="flex items-center justify-between text-xs text-slate-400">
                          <span>Donusum Orani</span>
                          <span className="text-rose-400 font-semibold">
                            {detail.pos_source === "csv" ? "POS CSV" : "CV x POS"}
                          </span>
                        </div>
                        <div className="text-2xl sm:text-3xl font-bold text-white mt-2">
                          %{detail.kpis.conversion_rate_pct}
                        </div>
                        <div className="text-[11px] text-cyan-300 mt-1 truncate">
                          En sicak: {detail.kpis.hottest_zone}
                        </div>
                      </CardContent>
                    </Card>
                  </section>

                  {/* Video / Heatmap + Zone Breakdown & Timeline */}
                  <section className="grid grid-cols-1 lg:grid-cols-12 gap-5">
                    <Card className="lg:col-span-7 flex flex-col">
                      <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2">
                        <div>
                          <CardTitle className="flex items-center gap-2">
                            {detail.name}
                            {isActivelyStreaming && (
                              <Badge variant="rose" className="animate-pulse">
                                <Radio className="w-3 h-3" /> CANLI AKIS
                              </Badge>
                            )}
                          </CardTitle>
                          <CardDescription>
                            Model: {detail.video_meta.model} · {detail.video_meta.width}x
                            {detail.video_meta.height} · Mod: {detail.mode.toUpperCase()}
                            {typeof detail.video_meta.filtered_non_humans === "number"
                              ? ` · Elenen: ${detail.video_meta.filtered_non_humans}`
                              : ""}
                          </CardDescription>
                        </div>
                        <div className="inline-flex rounded-lg bg-slate-950 p-1 border border-slate-800 text-xs">
                          <button
                            onClick={() => setMediaView("video")}
                            className={`px-3 py-1 rounded-md font-medium transition ${
                              mediaView === "video"
                                ? "bg-cyan-500 text-slate-950"
                                : "text-slate-300 hover:text-white"
                            }`}
                          >
                            Islenmis Video
                          </button>
                          <button
                            onClick={() => setMediaView("heatmap")}
                            className={`px-3 py-1 rounded-md font-medium transition inline-flex items-center gap-1 ${
                              mediaView === "heatmap"
                                ? "bg-cyan-500 text-slate-950"
                                : "text-slate-300 hover:text-white"
                            }`}
                          >
                            <Flame className="w-3.5 h-3.5" /> Isi Haritasi
                          </button>
                        </div>
                      </CardHeader>
                      <CardContent className="space-y-3">
                        <div className="rounded-xl overflow-hidden bg-slate-950 border border-slate-800 aspect-video flex items-center justify-center">
                          {mediaView === "video" ? (
                            isActivelyStreaming ? (
                              <img
                                key={liveStreamKey}
                                src={`${API_BASE}/api/v1/live/stream/${encodeURIComponent(selectedId)}?k=${liveStreamKey}`}
                                alt="Canli Analiz Akisi"
                                className="w-full h-full object-contain"
                              />
                            ) : isLiveCamera ? (
                              <img
                                src={snapshotUrl(selectedId, cacheBust)}
                                alt="Kamera Onizleme Karesi"
                                className="w-full h-full object-contain"
                              />
                            ) : (
                              <video
                                key={`${detail.annotated_video}-${cacheBust}`}
                                src={mediaUrl(detail.annotated_video, cacheBust)}
                                className="w-full h-full object-contain"
                                controls
                                autoPlay
                                loop
                                muted
                                playsInline
                              />
                            )
                          ) : (
                            <img
                              src={mediaUrl(detail.heatmap_image, cacheBust)}
                              alt="Ayak Izi Isi Haritasi"
                              className="w-full h-full object-contain"
                            />
                          )}
                        </div>
                        <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
                          <span>Poligon ayak-noktasi takibi + kapi cizgisi + KVKK yuz bulaniklastirma</span>
                          <span className="text-cyan-300 font-medium">
                            {detail.door_counter?.enabled
                              ? `Kapi: ${detail.door_counter.entries} giren / ${detail.door_counter.exits} cikan`
                              : "RF-DETR (Apache-2.0) + ByteTrack aktif"}
                          </span>
                        </div>
                      </CardContent>
                    </Card>

                    <div className="lg:col-span-5 flex flex-col gap-5">
                      <Card>
                        <CardHeader className="flex flex-row items-center justify-between">
                          <CardTitle>Bolge Bazli Yogunluk &amp; Dwell Time</CardTitle>
                          <Badge variant="secondary">V2 Poligon</Badge>
                        </CardHeader>
                        <CardContent className="space-y-2.5">
                          {detail.zones.map((z) => {
                            const isExcl = z.zone_type === "exclusion";
                            const pct = isExcl
                              ? 0
                              : Math.round((z.unique_visitors / maxZoneVisitors) * 100);
                            return (
                              <div
                                key={z.id}
                                className="p-3 rounded-xl bg-slate-950/75 border border-slate-800"
                              >
                                <div className="flex items-center justify-between text-xs mb-1.5">
                                  <span className="font-semibold text-white flex items-center gap-2">
                                    <span
                                      className="w-2.5 h-2.5 rounded-full"
                                      style={{ backgroundColor: z.color_hex }}
                                    />
                                    {z.name}
                                  </span>
                                  <span className={isExcl ? "text-violet-300 font-semibold" : "text-cyan-300 font-semibold"}>
                                    {isExcl
                                      ? "Bar/Personel Dislandi"
                                      : `${z.unique_visitors} musteri · ${z.avg_dwell_sec} sn`}
                                  </span>
                                </div>
                                <div className="w-full h-2 rounded-full bg-slate-800 overflow-hidden">
                                  <div
                                    className="h-full rounded-full"
                                    style={{ width: `${pct}%`, backgroundColor: z.color_hex }}
                                  />
                                </div>
                              </div>
                            );
                          })}
                        </CardContent>
                      </Card>

                      <Card className="flex-1">
                        <CardHeader>
                          <CardTitle className="flex items-center gap-2">
                            <Activity className="w-4 h-4 text-cyan-400" />
                            Video Ici Anlik Musteri Akisi
                          </CardTitle>
                        </CardHeader>
                        <CardContent>
                          <div className="h-44 w-full">
                            <ResponsiveContainer width="100%" height="100%">
                              <AreaChart data={detail.timeline}>
                                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" />
                                <XAxis dataKey="label" stroke="#94a3b8" fontSize={10} />
                                <YAxis allowDecimals={false} stroke="#94a3b8" fontSize={10} />
                                <Tooltip
                                  contentStyle={{
                                    backgroundColor: "#0f172a",
                                    borderColor: "#334155",
                                    borderRadius: "10px",
                                    fontSize: "12px",
                                  }}
                                />
                                <Area
                                  type="monotone"
                                  dataKey="total_people"
                                  name="Anlik Musteri"
                                  stroke="#38bdf8"
                                  fill="#38bdf8"
                                  fillOpacity={0.22}
                                />
                              </AreaChart>
                            </ResponsiveContainer>
                          </div>
                        </CardContent>
                      </Card>
                    </div>
                  </section>

                  {/* Hourly Peak Hours + Consumption Ranking */}
                  <section className="grid grid-cols-1 lg:grid-cols-12 gap-5">
                    <Card className="lg:col-span-7">
                      <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2">
                        <div>
                          <CardTitle>Saatlik Yogunluk &amp; Siparis Analizi (Peak Hours)</CardTitle>
                          <CardDescription>
                            Kamera bolge yogunlugu x POS satis verisi fuzyonu
                          </CardDescription>
                        </div>
                        <Badge variant={detail.pos_source === "csv" ? "emerald" : "violet"}>
                          {detail.pos_source === "csv" ? "Gercek POS CSV" : "Kamera + Mock POS"}
                        </Badge>
                      </CardHeader>
                      <CardContent>
                        <div className="h-64 w-full">
                          <ResponsiveContainer width="100%" height="100%">
                            <BarChart data={detail.hourly_projection}>
                              <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" />
                              <XAxis dataKey="hour" stroke="#94a3b8" fontSize={10} />
                              <YAxis stroke="#94a3b8" fontSize={10} />
                              <Tooltip
                                contentStyle={{
                                  backgroundColor: "#0f172a",
                                  borderColor: "#334155",
                                  borderRadius: "10px",
                                  fontSize: "12px",
                                }}
                              />
                              <Legend wrapperStyle={{ fontSize: "11px" }} />
                              <Bar dataKey="visitors" name="Ziyaretci" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                              <Bar dataKey="orders" name="POS Siparis" fill="#10b981" radius={[4, 4, 0, 0]} />
                            </BarChart>
                          </ResponsiveContainer>
                        </div>
                      </CardContent>
                    </Card>

                    <Card className="lg:col-span-5">
                      <CardHeader>
                        <CardTitle>En Cok Ilgi Goren &amp; Tuketilen Kategoriler</CardTitle>
                      </CardHeader>
                      <CardContent className="space-y-3">
                        <div className="h-40 w-full">
                          <ResponsiveContainer width="100%" height="100%">
                            <BarChart data={detail.consumption_ranking} layout="vertical">
                              <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" />
                              <XAxis type="number" stroke="#94a3b8" fontSize={10} />
                              <YAxis type="category" dataKey="category" stroke="#e2e8f0" fontSize={10} width={115} />
                              <Tooltip
                                contentStyle={{
                                  backgroundColor: "#0f172a",
                                  borderColor: "#334155",
                                  borderRadius: "10px",
                                  fontSize: "12px",
                                }}
                              />
                              <Bar dataKey="estimated_units_sold" name="Satis Adedi" radius={[0, 6, 6, 0]}>
                                {detail.consumption_ranking.map((entry, idx) => (
                                  <Cell key={entry.zone_id} fill={BAR_COLORS[idx % BAR_COLORS.length]} />
                                ))}
                              </Bar>
                            </BarChart>
                          </ResponsiveContainer>
                        </div>
                        <div className="space-y-2 text-xs">
                          {detail.consumption_ranking.map((r, idx) => (
                            <div
                              key={r.zone_id}
                              className="p-2.5 rounded-xl bg-slate-950/75 border border-slate-800 flex items-center justify-between gap-2"
                            >
                              <div>
                                <div className="font-semibold text-white">
                                  #{idx + 1} {r.category}{" "}
                                  <span className="text-emerald-400 font-normal">
                                    (%{r.conversion_rate_pct} donusum)
                                  </span>
                                </div>
                                <div className="text-[11px] text-slate-400">
                                  {r.top_products.join(" · ")}
                                </div>
                              </div>
                              <div className="text-right shrink-0">
                                <div className="font-bold text-cyan-300">{r.estimated_units_sold} adet</div>
                                <div className="text-[11px] text-slate-400">
                                  ₺{r.estimated_revenue_try.toLocaleString("tr-TR")}
                                </div>
                              </div>
                            </div>
                          ))}
                        </div>
                      </CardContent>
                    </Card>
                  </section>

                  {/* Conversion Funnel + Operational Alerts */}
                  <section className="grid grid-cols-1 lg:grid-cols-12 gap-5">
                    <Card className="lg:col-span-5">
                      <CardHeader>
                        <CardTitle>Magaza Donusum Hunisi (Conversion Funnel)</CardTitle>
                      </CardHeader>
                      <CardContent className="space-y-3">
                        {[
                          { label: "Magaza / Kafe Girisi", val: detail.funnel.store_entry, color: "#38bdf8" },
                          { label: "Masa / Reyon Etkilesimi", val: detail.funnel.zone_engaged, color: "#8b5cf6" },
                          { label: "Kasa / Siparis Bolgesi", val: detail.funnel.checkout_reached, color: "#f59e0b" },
                          { label: "Satin Alma (POS Islemi)", val: detail.funnel.purchased, color: "#10b981" },
                        ].map((step) => {
                          const pct = Math.round(
                            (step.val / Math.max(1, detail.funnel.store_entry)) * 100
                          );
                          return (
                            <div key={step.label}>
                              <div className="flex justify-between text-xs mb-1">
                                <span className="text-slate-200">{step.label}</span>
                                <span className="font-semibold text-white">
                                  {step.val} <span className="text-slate-400 font-normal">(%{pct})</span>
                                </span>
                              </div>
                              <div className="w-full h-3 rounded-full bg-slate-800 overflow-hidden">
                                <div
                                  className="h-full rounded-full"
                                  style={{ width: `${pct}%`, backgroundColor: step.color }}
                                />
                              </div>
                            </div>
                          );
                        })}
                      </CardContent>
                    </Card>

                    <Card className="lg:col-span-7">
                      <CardHeader className="flex flex-row items-center justify-between">
                        <div>
                          <CardTitle>Operasyonel Uyarilar &amp; Isletme Onerileri</CardTitle>
                          <CardDescription>
                            Kuyruk yogunlugu, sicak bolge firsatlari ve KVKK denetim gunlugu
                          </CardDescription>
                        </div>
                        <Badge variant="emerald">SQLite WAL</Badge>
                      </CardHeader>
                      <CardContent className="space-y-2.5">
                        {detail.alerts.map((a, idx) => {
                          const v =
                            a.severity === "high"
                              ? "rose"
                              : a.severity === "medium"
                              ? "amber"
                              : "emerald";
                          return (
                            <div
                              key={idx}
                              className="p-3 rounded-xl bg-slate-950/75 border border-slate-800 flex items-start justify-between gap-3"
                            >
                              <div>
                                <div className="flex items-center gap-2 mb-1">
                                  <Badge variant={v}>{a.category}</Badge>
                                  <span className="text-xs font-semibold text-white">{a.title}</span>
                                </div>
                                <p className="text-xs text-slate-400">{a.detail}</p>
                              </div>
                              <span className="text-[11px] text-slate-500 shrink-0">
                                {a.timestamp_label}
                              </span>
                            </div>
                          );
                        })}
                      </CardContent>
                    </Card>
                  </section>
                </div>
              )}

              {/* TAB 3: POLYGON & DOOR LINE EDITOR */}
              {activeTab === "polygons" && (
                <PolygonEditor
                  cameraId={detail.camera_id}
                  onZonesSaved={() => refreshCameras(detail.camera_id)}
                  onReanalyzed={(updated) => {
                    setDetail(updated);
                    setCacheBust(Date.now());
                  }}
                />
              )}

              {/* TAB 4: TABLE & CUSTOMER SESSIONS */}
              {activeTab === "cafe" && (
                <CafeModePanel
                  camera={detail}
                  onUpdated={(updated) => {
                    setDetail(updated);
                    setCacheBust(Date.now());
                  }}
                />
              )}

              {/* TAB 5: POS CSV & COMBINED REPORT */}
              {activeTab === "pos" && (
                <PosCsvPanel
                  cameraId={detail.camera_id}
                  onPosUploaded={() => refreshCameras(detail.camera_id)}
                />
              )}

              {/* TAB 6: SETTINGS & THRESHOLDS */}
              {activeTab === "settings" && (
                <SettingsPanel
                  cameraId={detail.camera_id}
                  cameraMode={detail.mode}
                  onSettingsSaved={() => refreshCameras(detail.camera_id)}
                  onReanalyzed={(updated) => {
                    setDetail(updated);
                    setCacheBust(Date.now());
                  }}
                />
              )}
            </>
          ))}
      </main>

      {/* Upload Video Modal */}
      {uploadOpen && (
        <div className="fixed inset-0 z-50 bg-slate-950/80 backdrop-blur-sm flex items-center justify-center p-4">
          <Card className="max-w-md w-full border-slate-700 shadow-2xl">
            <CardHeader className="flex flex-row items-center justify-between">
              <CardTitle>Yeni Kamera Kaydi Yukle &amp; Analiz Et</CardTitle>
              <button
                onClick={() => setUploadOpen(false)}
                className="text-slate-400 hover:text-white"
              >
                <X className="w-4 h-4" />
              </button>
            </CardHeader>
            <CardContent>
              <form onSubmit={handleVideoUploadSubmit} className="space-y-4 text-xs">
                <div>
                  <label className="block text-slate-300 mb-1">Kamera / Lokasyon Adi</label>
                  <input
                    type="text"
                    value={upCamName}
                    onChange={(e) => setUpCamName(e.target.value)}
                    required
                    className="w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2 text-white"
                  />
                </div>
                <div>
                  <label className="block text-slate-300 mb-1">Isletme Modu</label>
                  <select
                    value={upMode}
                    onChange={(e) => setUpMode(e.target.value as ModeType)}
                    className="w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2 text-white"
                  >
                    <option value="cafe">Kafe / Restoran (Masa + Bar Dislama)</option>
                    <option value="market">Market / Perakende (Reyon + Kuyruk)</option>
                  </select>
                </div>
                <div>
                  <label className="block text-slate-300 mb-1">Video Dosyasi (.mp4, .avi, .mov)</label>
                  <input
                    type="file"
                    accept=".mp4,.avi,.mov,.webm,.mkv"
                    onChange={(e) => setUpFile(e.target.files?.[0] || null)}
                    required
                    className="w-full text-slate-300 file:mr-3 file:py-1.5 file:px-3 file:rounded-lg file:border-0 file:bg-cyan-500/20 file:text-cyan-300"
                  />
                </div>
                <label className="flex items-start gap-2.5 p-2.5 rounded-lg bg-slate-950/80 border border-slate-800 hover:border-cyan-500/40 transition cursor-pointer">
                  <input
                    type="checkbox"
                    checked={uploadAutoDiscover}
                    onChange={(e) => setUploadAutoDiscover(e.target.checked)}
                    disabled={upBusy}
                    className="mt-0.5 h-4 w-4 rounded border-slate-600 bg-slate-900 accent-cyan-400 cursor-pointer"
                  />
                  <span className="space-y-0.5">
                    <span className="block font-medium text-slate-100">
                      Yüklerken bölgeleri otomatik keşfet (Önerilen)
                    </span>
                    <span className="block text-[11px] text-slate-400 leading-snug">
                      Kafede masa+sandalye alanlarını, markette kasa/kuyruk noktasını AI otomatik kurar.
                    </span>
                  </span>
                </label>
                {upStatus && (
                  <div className="text-cyan-300">
                    {upStatus} {upBusy ? `(${upElapsed} sn)` : ""}
                  </div>
                )}
                <Button type="submit" className="w-full" disabled={upBusy}>
                  {upBusy ? `Isleniyor... (${upElapsed} sn)` : "RF-DETR (Apache-2.0) ile Analiz Et"}
                </Button>
              </form>
            </CardContent>
          </Card>
        </div>
      )}
    </div>
  );
}
