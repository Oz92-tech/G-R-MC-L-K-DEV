"use client";

import React, { useEffect, useRef, useState } from "react";
import { Cpu, Download, Monitor, Play, Radio, ShieldCheck, Sparkles, Square, Video } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { API_BASE, autoCalibrateLiveStream, fetchLiveStatus, type LiveStatus, type ModeType } from "@/lib/api";

interface LiveStreamPanelProps {
  isVisible?: boolean;
  onLiveStarted?: (cameraId: string) => void;
  onLiveStopped?: (cameraId: string) => void;
  onStatusChange?: (status: LiveStatus) => void;
}

type SourceKind = "raw_video" | "phone_rtsp" | "webcam" | "screen";

export function LiveStreamPanel({
  isVisible = true,
  onLiveStarted,
  onLiveStopped,
  onStatusChange,
}: LiveStreamPanelProps) {
  const [sourceKind, setSourceKind] = useState<SourceKind>("raw_video");
  const [rawVideos, setRawVideos] = useState<string[]>([]);
  const [selectedVideo, setSelectedVideo] = useState("cafe_customers_tables.mp4");
  const [ipUrl, setIpUrl] = useState("http://192.168.1.42:8080/video");
  const [mode, setMode] = useState<ModeType>("cafe");
  const [sampleFps, setSampleFps] = useState(4);
  const [speed, setSpeed] = useState(1);
  const [cameraName, setCameraName] = useState("Canli Kafe Akisi (V2 GPU)");

  const [status, setStatus] = useState<LiveStatus | null>(null);
  const [busy, setBusy] = useState(false);
  const [streamKey, setStreamKey] = useState<number>(() => Date.now());
  const [errMsg, setErrMsg] = useState<string | null>(null);
  const [browserCapturing, setBrowserCapturing] = useState(false);
  const [calibrating, setCalibrating] = useState(false);
  const [autoCalibrateOnStart, setAutoCalibrateOnStart] = useState(true);
  const [calibrationBanner, setCalibrationBanner] = useState<{ ok: boolean; text: string } | null>(null);
  const autoCalibratedRunRef = useRef<boolean>(false);

  const mediaStreamRef = useRef<MediaStream | null>(null);
  const captureTimerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const inFlightRef = useRef<boolean>(false);
  const videoElRef = useRef<HTMLVideoElement | null>(null);
  const canvasElRef = useRef<HTMLCanvasElement | null>(null);

  const onStatusChangeRef = useRef(onStatusChange);
  onStatusChangeRef.current = onStatusChange;

  function applyStatus(nextStatus: LiveStatus) {
    setStatus(nextStatus);
    onStatusChangeRef.current?.(nextStatus);
  }

  function stopBrowserCaptureLocal() {
    if (captureTimerRef.current) {
      clearInterval(captureTimerRef.current);
      captureTimerRef.current = null;
    }
    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach((tr) => tr.stop());
      mediaStreamRef.current = null;
    }
    if (videoElRef.current) {
      videoElRef.current.srcObject = null;
    }
    inFlightRef.current = false;
    setBrowserCapturing(false);
  }

  useEffect(() => {
    return () => {
      stopBrowserCaptureLocal();
    };
  }, []);

  useEffect(() => {
    fetch(`${API_BASE}/api/v1/live/raw-videos`)
      .then((r) => r.json())
      .then((d) => {
        const list: string[] = d.videos || [];
        setRawVideos(list);
        if (list.length > 0 && !list.includes(selectedVideo)) {
          setSelectedVideo(list[0]);
        }
      })
      .catch(() => {});

    fetchLiveStatus()
      .then((nextStatus) => {
        setErrMsg(null);
        applyStatus(nextStatus);
      })
      .catch((err) => {
        setErrMsg(err instanceof Error ? err.message : "Canli durum okunamadi.");
      });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    const t = setInterval(() => {
      fetchLiveStatus()
        .then((nextStatus) => {
          setErrMsg(null);
          applyStatus(nextStatus);
        })
        .catch((err) => {
          setErrMsg(err instanceof Error ? err.message : "Canli durum okunamadi.");
        });
    }, 1500);
    return () => clearInterval(t);
  }, []);

  useEffect(() => {
    if (
      Boolean(status?.running) &&
      autoCalibrateOnStart &&
      !autoCalibratedRunRef.current &&
      (status?.buffer_frames ?? 0) >= 8 &&
      !status?.calibrated &&
      !calibrating
    ) {
      handleLiveCalibrate(true);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [status, calibrating, autoCalibrateOnStart]);

  async function handleStart() {
    autoCalibratedRunRef.current = false;
    setCalibrationBanner(null);
    setCalibrating(false);
    setBusy(true);
    setErrMsg(null);
    stopBrowserCaptureLocal();

    let source = selectedVideo;
    let camId = "live_sim_video";
    let capturedStream: MediaStream | null = null;

    if (sourceKind === "phone_rtsp") {
      source = ipUrl.trim();
      camId = "live_phone_ip";
    } else if (sourceKind === "webcam") {
      source = "0";
      camId = "live_webcam";
    } else if (sourceKind === "screen") {
      if (!navigator.mediaDevices?.getDisplayMedia) {
        setErrMsg("Bu tarayici ekran/sekme yakalamayi desteklemiyor. Chrome veya Edge ile http://localhost:3000 acin.");
        setBusy(false);
        return;
      }
      try {
        capturedStream = await navigator.mediaDevices.getDisplayMedia({
          video: { frameRate: { ideal: 10, max: 15 } },
          audio: false,
        });
      } catch (pickErr) {
        setErrMsg(
          pickErr instanceof Error && pickErr.name === "NotAllowedError"
            ? "Ekran/sekme secimi iptal edildi."
            : "Tarayici ekran secicisi acilamadi."
        );
        setBusy(false);
        return;
      }
      source = "browser_capture";
      camId = "live_screen_capture";
    }

    try {
      const res = await fetch(`${API_BASE}/api/v1/live/start`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          source,
          camera_id: camId,
          camera_name: cameraName.trim() || "Canli Kamera Akisi",
          mode,
          sample_fps: sampleFps,
          speed,
        }),
      });
      if (!res.ok) throw new Error(await res.text());
      const st: LiveStatus = await res.json();
      applyStatus(st);
      setStreamKey(Date.now());
      if (st.camera_id) onLiveStarted?.(st.camera_id);

      if (capturedStream) {
        mediaStreamRef.current = capturedStream;
        setBrowserCapturing(true);

        const videoEl = videoElRef.current || document.createElement("video");
        videoElRef.current = videoEl;
        videoEl.muted = true;
        videoEl.playsInline = true;
        videoEl.srcObject = capturedStream;
        await videoEl.play().catch(() => {});

        const canvasEl = canvasElRef.current || document.createElement("canvas");
        canvasElRef.current = canvasEl;

        const [track] = capturedStream.getVideoTracks();
        if (track) {
          track.addEventListener("ended", () => {
            stopBrowserCaptureLocal();
            fetch(`${API_BASE}/api/v1/live/stop`, { method: "POST" })
              .then((r) => r.json())
              .then((stopped: LiveStatus) => {
                applyStatus(stopped);
                if (st.camera_id) onLiveStopped?.(st.camera_id);
              })
              .catch(() => {});
          });
        }

        const intervalMs = Math.max(125, Math.round(1000 / Math.max(1, sampleFps)));
        captureTimerRef.current = setInterval(() => {
          if (inFlightRef.current || !videoEl.videoWidth || !videoEl.videoHeight) return;
          const maxW = 1280;
          const scale = videoEl.videoWidth > maxW ? maxW / videoEl.videoWidth : 1;
          const cw = Math.round(videoEl.videoWidth * scale);
          const ch = Math.round(videoEl.videoHeight * scale);
          if (canvasEl.width !== cw || canvasEl.height !== ch) {
            canvasEl.width = cw;
            canvasEl.height = ch;
          }
          const ctx = canvasEl.getContext("2d");
          if (!ctx) return;
          ctx.drawImage(videoEl, 0, 0, cw, ch);
          inFlightRef.current = true;
          canvasEl.toBlob(
            async (blob) => {
              try {
                if (blob && blob.size > 0) {
                  await fetch(`${API_BASE}/api/v1/live/push-frame`, {
                    method: "POST",
                    headers: { "Content-Type": "image/jpeg" },
                    body: blob,
                  });
                }
              } catch {
                // ignore transient frame push hiccups
              } finally {
                inFlightRef.current = false;
              }
            },
            "image/jpeg",
            0.8
          );
        }, intervalMs);
      }
    } catch (err) {
      if (capturedStream) {
        capturedStream.getTracks().forEach((tr) => tr.stop());
      }
      stopBrowserCaptureLocal();
      setErrMsg(err instanceof Error ? err.message : "Canli akis baslatilamadi.");
    } finally {
      setBusy(false);
    }
  }

  async function handleStop() {
    setBusy(true);
    autoCalibratedRunRef.current = false;
    setCalibrating(false);
    stopBrowserCaptureLocal();
    try {
      const prevCam = status?.camera_id;
      const res = await fetch(`${API_BASE}/api/v1/live/stop`, { method: "POST" });
      const st: LiveStatus = await res.json();
      applyStatus(st);
      if (prevCam) onLiveStopped?.(prevCam);
    } catch (err) {
      setErrMsg(err instanceof Error ? err.message : "Durdurma hatasi.");
    } finally {
      setBusy(false);
    }
  }

  async function handleLiveCalibrate(persist: boolean) {
    if (!status?.camera_id) return;
    setCalibrating(true);
    setErrMsg(null);
    autoCalibratedRunRef.current = true;
    try {
      const result = await autoCalibrateLiveStream({ mode, persist });
      setCalibrationBanner({
        ok: true,
        text: `Kalibre edildi: ${result.summary} (${result.buffer_frames} kare, ${result.mode})`,
      });
      try {
        const st = await fetchLiveStatus();
        setErrMsg(null);
        applyStatus(st);
      } catch {
        // status refresh is best-effort; banner already shows the result
      }
    } catch (err) {
      setCalibrationBanner({
        ok: false,
        text: err instanceof Error ? err.message : "Otomatik kalibrasyon basarisiz oldu.",
      });
    } finally {
      setCalibrating(false);
    }
  }

  const isRunning = Boolean(status?.running && status?.camera_id);
  const needsCleaning = status?.tables_needs_cleaning ?? 0;
  const needsService = status?.tables_needs_service ?? 0;
  const queueAbandoned = status?.queue_abandoned ?? 0;

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-5" data-testid="live-stream-panel">
      {/* Left: In-Browser MJPEG Live Video Player */}
      <Card className="lg:col-span-8 flex flex-col">
        <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2">
          <div>
            <CardTitle className="flex items-center gap-2">
              <Video className="w-4 h-4 text-cyan-400" />
              Tarayici Ici Canli Akis (MJPEG — V2 · RF-DETR)
              {isRunning && (
                <Badge variant="rose" className="animate-pulse">
                  <Radio className="w-3 h-3" /> CANLI YAYIN
                </Badge>
              )}
            </CardTitle>
            <CardDescription>
              RF-DETR (Apache-2.0) + ByteTrack + Kapi Cizgisi + Poligon Dislama + KVKK Blur
            </CardDescription>
          </div>
          <Badge variant="emerald">
            <Cpu className="w-3.5 h-3.5" /> {status?.device || "cuda:0"}
          </Badge>
        </CardHeader>

        <CardContent className="space-y-4">
          <div className="rounded-xl overflow-hidden bg-slate-950 border border-slate-800 aspect-video flex items-center justify-center relative">
            {isRunning && isVisible && status?.camera_id ? (
              <img
                key={streamKey}
                src={`${API_BASE}/api/v1/live/stream/${encodeURIComponent(status.camera_id)}?k=${streamKey}`}
                alt="Canli GPU Analiz Akisi"
                className="w-full h-full object-contain"
              />
            ) : (
              <div className="text-center p-6 space-y-2">
                <Radio className="w-10 h-10 text-slate-600 mx-auto" />
                <p className="text-sm text-slate-300 font-medium">Canli akis henuz baslatilmadi</p>
                <p className="text-xs text-slate-500 max-w-md">
                  Sag panelden bir video, telefon IP kamerasi, webcam veya tarayici sekmesi secip{" "}
                  <strong>&quot;Canli Takibi Baslat&quot;</strong> butonuna basin.
                </p>
              </div>
            )}
          </div>

          {/* V2 Live Telemetry Strip */}
          <div className="grid grid-cols-3 sm:grid-cols-6 gap-2 text-center">
            <div className="p-2.5 rounded-xl bg-slate-950/80 border border-slate-800">
              <div className="text-[10px] text-slate-400">Anlik Musteri</div>
              <div className="text-lg font-bold text-white">{status?.current_people ?? 0}</div>
            </div>
            <div className="p-2.5 rounded-xl bg-slate-950/80 border border-slate-800">
              <div className="text-[10px] text-slate-400">Kapidan Giren</div>
              <div className="text-lg font-bold text-emerald-400">{status?.door_entries ?? 0}</div>
            </div>
            <div className="p-2.5 rounded-xl bg-slate-950/80 border border-slate-800">
              <div className="text-[10px] text-slate-400">Kapidan Cikan</div>
              <div className="text-lg font-bold text-rose-400">{status?.door_exits ?? 0}</div>
            </div>
            <div className="p-2.5 rounded-xl bg-slate-950/80 border border-slate-800">
              <div className="text-[10px] text-slate-400">Dolu Masa</div>
              <div className="text-lg font-bold text-cyan-300">
                {status?.tables_occupied ?? 0}/{status?.tables_total ?? 0}
              </div>
            </div>
            <div className="p-2.5 rounded-xl bg-slate-950/80 border border-slate-800">
              <div className="text-[10px] text-slate-400">Dislanan (Bar)</div>
              <div className="text-lg font-bold text-violet-400">{status?.excluded_count ?? 0}</div>
            </div>
            <div className="p-2.5 rounded-xl bg-slate-950/80 border border-slate-800">
              <div className="text-[10px] text-slate-400">Gecen Sure</div>
              <div className="text-lg font-bold text-slate-200">{Math.round(status?.elapsed_sec ?? 0)} sn</div>
            </div>
          </div>

          {/* V4 Canli Telemetri Seridi */}
          {isRunning && (
            <>
              <div className="mt-3 grid grid-cols-2 sm:grid-cols-4 gap-2 text-center">
                {mode === "cafe" ? (
                  <>
                    <div className="p-2 rounded-xl bg-slate-950/80 border border-slate-800">
                      <div className="text-[10px] text-slate-400">Masa Dolulugu</div>
                      <div className="text-lg font-bold text-cyan-300">
                        {status?.live_tables_occupied ?? status?.tables_occupied ?? 0}/
                        {status?.live_tables_total ?? status?.tables_total ?? 0} Dolu
                      </div>
                    </div>
                    <div className="p-2 rounded-xl bg-slate-950/80 border border-slate-800">
                      <div className="text-[10px] text-slate-400">Giren / Cikan</div>
                      <div className="text-lg font-bold">
                        <span className="text-emerald-400">{status?.door_entries ?? 0}</span>{" "}
                        <span className="text-slate-400">/</span>{" "}
                        <span className="text-rose-400">{status?.door_exits ?? 0}</span>
                      </div>
                    </div>
                    <div className="p-2 rounded-xl bg-slate-950/80 border border-slate-800 flex items-center justify-center gap-2">
                      <div className="text-[10px] text-slate-400">Kalibrasyon</div>
                      <Badge variant={status?.calibrated ? "emerald" : "rose"} className="px-2 py-1 text-[10px]">
                        {status?.calibrated ? "Kalibreli" : "Bekliyor"}
                      </Badge>
                    </div>
                    <div className="p-2 rounded-xl bg-slate-950/80 border border-slate-800">
                      <div className="text-[10px] text-slate-400">Ornekleme</div>
                      <div className="text-lg font-bold text-slate-200">{sampleFps} FPS</div>
                    </div>
                  </>
                ) : (
                  <>
                    <div className="p-2 rounded-xl bg-slate-950/80 border border-slate-800">
                      <div className="text-[10px] text-slate-400">Dinamik Kuyruk</div>
                      <div className="text-lg font-bold text-cyan-300">
                        {status?.live_queue_count ?? 0} kisi
                      </div>
                    </div>
                    <div className="p-2 rounded-xl bg-slate-950/80 border border-slate-800">
                      <div className="text-[10px] text-slate-400">Ort. Bekleme</div>
                      <div className="text-lg font-bold text-emerald-400">
                        {Math.round(status?.live_queue_avg_wait_sec ?? 0)} sn
                      </div>
                    </div>
                    <div className="p-2 rounded-xl bg-slate-950/80 border border-slate-800">
                      <div className="text-[10px] text-slate-400">Kuyruk Modu</div>
                      <div className="text-lg font-bold text-violet-300">
                        {status?.live_queue_mode ?? "-"}
                      </div>
                    </div>
                    <div className="p-2 rounded-xl bg-slate-950/80 border border-slate-800">
                      <div className="text-[10px] text-slate-400">Giren / Cikan</div>
                      <div className="text-lg font-bold">
                        <span className="text-emerald-400">{status?.door_entries ?? 0}</span>{" "}
                        <span className="text-slate-400">/</span>{" "}
                        <span className="text-rose-400">{status?.door_exits ?? 0}</span>
                      </div>
                    </div>
                  </>
                )}
              </div>
              {calibrationBanner && (
                <div
                  className={`mt-2 px-3 py-2 rounded-lg border text-xs font-medium text-center ${
                    calibrationBanner.ok
                      ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-300"
                      : "bg-amber-500/10 border-amber-500/30 text-amber-300"
                  }`}
                >
                  {calibrationBanner.text}
                </div>
              )}
            </>
          )}

          {(needsCleaning > 0 || needsService > 0 || queueAbandoned > 0) && (
            <div className="flex flex-wrap items-center gap-2">
              {(needsCleaning > 0 || needsService > 0) && (
                <Badge variant={needsService > 0 ? "rose" : "amber"}>
                  Temizle / Servis: {needsCleaning} / {needsService}
                </Badge>
              )}
              {queueAbandoned > 0 && (
                <Badge variant="amber">Vazgecen: {queueAbandoned}</Badge>
              )}
            </div>
          )}

          {(errMsg || status?.last_error) && (
            <div className="p-3 rounded-xl bg-rose-500/10 border border-rose-500/30 text-xs text-rose-300">
              <strong>Hata:</strong> {errMsg || status?.last_error}
            </div>
          )}
        </CardContent>
      </Card>

      {/* Right: Controls */}
      <Card className="lg:col-span-4">
        <CardHeader>
          <CardTitle>Canli Kaynak &amp; Kontrol</CardTitle>
          <CardDescription>
            Hicbir ekstra pencere acmadan canli analizi tarayici icinden yonetin.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4 text-xs">
          <div className="grid grid-cols-2 gap-1.5">
            {[
              { id: "raw_video" as const, label: "Lokal Video (Canli)" },
              { id: "phone_rtsp" as const, label: "Telefon / RTSP" },
              { id: "webcam" as const, label: "Laptop Webcam" },
              { id: "screen" as const, label: "Ekran / Sekme Yakala" },
            ].map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => setSourceKind(opt.id)}
                className={`px-2.5 py-2 rounded-lg border font-medium transition ${
                  sourceKind === opt.id
                    ? "bg-cyan-500/15 border-cyan-500/50 text-cyan-300"
                    : "bg-slate-950 border-slate-800 text-slate-400 hover:text-white"
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>

          {sourceKind === "raw_video" && (
            <div className="space-y-2">
              <label className="block text-slate-300">Video Dosyasi (data/raw)</label>
              <select
                value={selectedVideo}
                onChange={(e) => setSelectedVideo(e.target.value)}
                className="w-full bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-2 text-white"
              >
                {rawVideos.map((v) => (
                  <option key={v} value={v}>
                    {v}
                  </option>
                ))}
              </select>
              <label className="block text-slate-300">Akis Hizi ({speed}x)</label>
              <select
                value={speed}
                onChange={(e) => setSpeed(Number(e.target.value))}
                className="w-full bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1.5 text-white"
              >
                <option value={1}>1x (Gercek Zamanli)</option>
                <option value={2}>2x Hizli</option>
                <option value={5}>5x Hizli Simulasyon</option>
              </select>
            </div>
          )}

          {sourceKind === "phone_rtsp" && (
            <div>
              <label className="block text-slate-300 mb-1">Telefon IP Webcam veya RTSP URL</label>
              <input
                type="text"
                value={ipUrl}
                onChange={(e) => setIpUrl(e.target.value)}
                placeholder="http://192.168.1.42:8080/video"
                className="w-full bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-2 text-white"
              />
            </div>
          )}

          {sourceKind === "screen" && (
            <div className="p-3 rounded-xl bg-cyan-950/30 border border-cyan-500/30 text-cyan-200 space-y-1.5">
              <div className="font-semibold flex items-center gap-1.5 text-cyan-300">
                <Monitor className="w-3.5 h-3.5" />
                Tarayici Sekme / Pencere Secici
              </div>
              <p className="text-[11px] text-slate-300 leading-relaxed">
                <strong>&quot;Canli Takibi Baslat&quot;</strong> butonuna bastiginizda tarayicinin paylasim penceresi acilir.
                YouTube sekmesini veya video penceresini secin; canli analiz aninda burada akar.
              </p>
              {browserCapturing && (
                <div className="text-[11px] text-emerald-300 font-medium">
                  ● Tarayici ekran/sekme yakalama aktif — kareler GPU&apos;ya gonderiliyor...
                </div>
              )}
            </div>
          )}

          <div className="grid grid-cols-2 gap-2">
            <div>
              <label className="block text-slate-300 mb-1">Isletme Modu</label>
              <select
                value={mode}
                onChange={(e) => setMode(e.target.value as ModeType)}
                className="w-full bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1.5 text-white"
              >
                <option value="cafe">Kafe Modu</option>
                <option value="market">Market Modu</option>
              </select>
            </div>
            <div>
              <label className="block text-slate-300 mb-1">Ornekleme FPS</label>
              <select
                value={sampleFps}
                onChange={(e) => setSampleFps(Number(e.target.value))}
                className="w-full bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1.5 text-white"
              >
                <option value={2}>2 FPS (Dusuk Yuk)</option>
                <option value={4}>4 FPS (Dengeli GPU)</option>
                <option value={8}>8 FPS (Akici GPU)</option>
                <option value={12}>12 FPS (Yuksek Akicilik)</option>
              </select>
            </div>
          </div>

          <div>
            <label className="block text-slate-300 mb-1">Kamera Adi</label>
            <input
              type="text"
              value={cameraName}
              onChange={(e) => setCameraName(e.target.value)}
              className="w-full bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1.5 text-white"
            />
          </div>

          <div className="pt-1 space-y-2">
            <div className="flex items-center gap-2">
              <input
                type="checkbox"
                checked={autoCalibrateOnStart}
                onChange={(e) => setAutoCalibrateOnStart(e.target.checked)}
                className="rounded bg-slate-950 border border-slate-700 text-cyan-500 focus:ring-cyan-500"
              />
              <label className="text-slate-300 text-xs cursor-pointer select-none">
                Baslangicta Otomatik Kalibre Et (Canli)
              </label>
            </div>
            {!isRunning ? (
              <Button className="w-full" onClick={handleStart} disabled={busy}>
                <Play className="w-4 h-4" /> Canli Takibi Baslat
              </Button>
            ) : (
              <Button className="w-full" variant="destructive" onClick={handleStop} disabled={busy}>
                <Square className="w-4 h-4" /> Durdur &amp; Gun Sonu Raporu Olustur
              </Button>
            )}
            {isRunning && (
              <Button
                className="w-full"
                onClick={() => handleLiveCalibrate(false)}
                disabled={calibrating || (status?.buffer_frames ?? 0) < 3}
              >
                <Sparkles className="w-4 h-4" /> Canli Sahneyi Kalibre Et
                <span className="ml-2 text-[10px] opacity-80">
                  Tampon: {status?.buffer_frames ?? 0} kare
                </span>
              </Button>
            )}

            {status?.eod_csv_url && !isRunning && (
              <a
                href={`${API_BASE}${status.eod_csv_url}`}
                download
                className="w-full inline-flex items-center justify-center gap-1.5 h-9 px-3 rounded-lg text-xs font-semibold bg-emerald-500/20 hover:bg-emerald-500/30 text-emerald-300 border border-emerald-500/40 transition"
              >
                <Download className="w-4 h-4" /> Gun Sonu Raporunu Indir (CSV)
              </a>
            )}
          </div>

          <div className="p-2.5 rounded-xl bg-emerald-950/30 border border-emerald-500/20 text-[11px] text-emerald-300 flex items-start gap-2">
            <ShieldCheck className="w-4 h-4 shrink-0 mt-0.5" />
            <span>
              KVKK 6698: Tum karelerde bas/yuz bolgesi anlik bulaniklastirilir; biyometrik veri veya ham video diske kaydedilmez.
            </span>
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
