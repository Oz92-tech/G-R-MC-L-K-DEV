"use client";

import React, { useState } from "react";
import {
  AlertTriangle,
  BellRing,
  Check,
  Clock,
  DoorOpen,
  Flame,
  GitBranch,
  RefreshCw,
  Repeat,
  Sparkles,
  TrendingUp,
  UserCheck,
  Users,
} from "lucide-react";
import { FloorPlanMap } from "@/components/FloorPlanMap";
import { MarketFloorMap } from "@/components/MarketFloorMap";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import {
  fetchCameraDetail,
  markTableCleaned,
  reanalyzeCamera,
  type CafeTableMetric,
  type CameraDetail,
} from "@/lib/api";

interface CafeModePanelProps {
  camera: CameraDetail;
  onUpdated: (detail: CameraDetail) => void;
}

function getTableBadge(status: CafeTableMetric["status"]): {
  variant: "emerald" | "amber" | "secondary";
  label: string;
} {
  if (status === "occupied") return { variant: "emerald", label: "DOLU" };
  if (status === "needs_cleaning") return { variant: "amber", label: "TEMIZLENMELI" };
  return { variant: "secondary", label: "BOS" };
}

export function CafeModePanel({ camera, onUpdated }: CafeModePanelProps) {
  const cafe = camera.cafe_analytics;
  const door = camera.door_counter;
  const queue = cafe?.queue_analytics;
  const dynamicQueue = camera.dynamic_queue;
  const showDynamicQueue = Boolean(dynamicQueue) || camera.mode === "market";
  const [running, setRunning] = useState(false);
  const [cleaningTableId, setCleaningTableId] = useState<string | null>(null);
  const [errMsg, setErrMsg] = useState<string | null>(null);

  async function runReanalyze() {
    setRunning(true);
    setErrMsg(null);
    try {
      const updated = await reanalyzeCamera(camera.camera_id, { mode: camera.mode });
      onUpdated(updated);
    } catch (err) {
      setErrMsg(err instanceof Error ? err.message : "Yeniden analiz calistirilamadi.");
    } finally {
      setRunning(false);
    }
  }

  async function handleCleanTable(tableId: string) {
    setCleaningTableId(tableId);
    setErrMsg(null);
    try {
      await markTableCleaned(camera.camera_id, tableId);
      const refreshed = await fetchCameraDetail(camera.camera_id);
      onUpdated(refreshed);
    } catch (err) {
      setErrMsg(err instanceof Error ? err.message : "Masa temizlendi isaretlenemedi.");
    } finally {
      setCleaningTableId(null);
    }
  }

  const doorEntries = door?.entries ?? camera.kpis.door_entries ?? 0;
  const doorExits = door?.exits ?? camera.kpis.door_exits ?? 0;
  const netInside = door?.net_inside ?? camera.kpis.net_inside ?? 0;
  const occupancyPct = cafe?.table_occupancy_pct ?? 0;
  const turnoversPerHour = cafe?.turnovers_per_hour ?? 0;
  const hasRealRevpash = cafe?.revpash_try != null && camera.pos_source === "csv";
  const staffingHours = camera.hourly_projection.filter(
    (slot) => typeof slot.recommended_staff === "number"
  );
  const maxStaff = staffingHours.reduce(
    (acc, slot) => Math.max(acc, slot.recommended_staff ?? 0),
    1
  );
  const peakStaffSlots = [...staffingHours]
    .sort((a, b) => (b.recommended_staff ?? 0) - (a.recommended_staff ?? 0) || b.visitors - a.visitors)
    .slice(0, 2);
  const topTwoPeakHours = new Set(peakStaffSlots.map((s) => s.hour));
  const primaryPeakSlot = peakStaffSlots[0] ?? null;

  return (
    <div className="space-y-5" data-testid="cafe-mode-panel">
      <Card>
        <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-3">
          <div>
            <CardTitle className="flex items-center gap-2">
              <Repeat className="w-4 h-4 text-cyan-400" />
              Masa Durum, Servis, Temizlik &amp; Kuyruk Analitigi (V2)
            </CardTitle>
            <CardDescription>
              3 durumlu masa takibi (Dolu / Temizlenmeli / Bos), servis bekleme uyarisi, kuyruk vazgecme ve POS-bazli RevPASH.
            </CardDescription>
          </div>
          <Button size="sm" onClick={runReanalyze} disabled={running}>
            <RefreshCw className={`w-3.5 h-3.5 ${running ? "animate-spin" : ""}`} />
            {running ? "Analiz Ediliyor..." : "Guncel Poligonlarla Yeniden Analiz Et"}
          </Button>
        </CardHeader>
        {errMsg && (
          <CardContent className="pt-0">
            <p className="text-xs text-rose-400">{errMsg}</p>
          </CardContent>
        )}
      </Card>

      {/* V2 KPI Strip */}
      <div className="grid grid-cols-2 md:grid-cols-3 xl:grid-cols-6 gap-3">
        <Card>
          <CardContent className="p-4">
            <div className="text-xs text-slate-400 flex items-center justify-between">
              <span>Kapidan Giren / Cikan</span>
              <DoorOpen className="w-3.5 h-3.5 text-emerald-400" />
            </div>
            <div className="text-2xl font-bold mt-1.5 flex items-baseline gap-1.5">
              <span className="text-emerald-400">{doorEntries}</span>
              <span className="text-slate-600 text-base">/</span>
              <span className="text-rose-400">{doorExits}</span>
            </div>
            <div className="text-[11px] text-slate-400">
              Net iceride: {netInside} · Dislanan: {cafe?.excluded_count ?? camera.kpis.excluded_count ?? 0}
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardContent className="p-4">
            <div className="text-xs text-slate-400 flex items-center justify-between">
              <span>Dolu / Toplam Masa</span>
              <Users className="w-3.5 h-3.5 text-cyan-400" />
            </div>
            <div className="text-2xl font-bold text-emerald-400 mt-1.5">
              {cafe?.tables_occupied ?? 0} / {cafe?.tables_total ?? 0}
            </div>
            <div className="text-[11px] text-cyan-300">
              Masa Doluluk: %{occupancyPct} · Bos: {cafe?.tables_empty ?? 0}
            </div>
          </CardContent>
        </Card>

        <Card className={(cafe?.tables_needs_cleaning ?? 0) > 0 ? "border-amber-500/40" : ""}>
          <CardContent className="p-4">
            <div className="text-xs text-slate-400 flex items-center justify-between">
              <span>Temizlenmeli</span>
              <Sparkles className="w-3.5 h-3.5 text-amber-400" />
            </div>
            <div className="text-2xl font-bold text-amber-300 mt-1.5">
              {cafe?.tables_needs_cleaning ?? 0}
            </div>
            <div className="text-[11px] text-slate-400">Temizlik bekleyen masa</div>
          </CardContent>
        </Card>

        <Card className={(cafe?.tables_needs_service ?? 0) > 0 ? "border-rose-500/40" : ""}>
          <CardContent className="p-4">
            <div className="text-xs text-slate-400 flex items-center justify-between">
              <span>Servis Bekleyen</span>
              <BellRing className="w-3.5 h-3.5 text-rose-400" />
            </div>
            <div className="text-2xl font-bold text-rose-400 mt-1.5">
              {cafe?.tables_needs_service ?? 0}
            </div>
            <div className="text-[11px] text-slate-400">Garson uyari esigini asan</div>
          </CardContent>
        </Card>

        <Card>
          <CardContent className="p-4">
            <div className="text-xs text-slate-400 flex items-center justify-between">
              <span>Kuyruktan Vazgecen</span>
              <AlertTriangle className="w-3.5 h-3.5 text-amber-400" />
            </div>
            <div className="text-2xl font-bold text-amber-300 mt-1.5">
              {queue?.total_abandoned ?? 0}
            </div>
            <div className="text-[11px] text-slate-400">
              Ort. bekleme: {queue?.avg_wait_sec ?? 0} sn
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardContent className="p-4">
            <div className="text-xs text-slate-400 flex items-center justify-between">
              <span>POS-Bazli Gercek RevPASH</span>
              <TrendingUp className="w-3.5 h-3.5 text-emerald-400" />
            </div>
            {hasRealRevpash ? (
              <>
                <div className="text-xl font-bold text-emerald-300 mt-1.5">
                  ₺{cafe?.revpash_try}/masa·sa
                </div>
                <div className="text-[11px] text-slate-400">
                  Devir: {turnoversPerHour}/sa · Doluluk %{occupancyPct}
                </div>
              </>
            ) : (
              <>
                <div className="text-sm font-semibold text-cyan-300 mt-2">
                  POS CSV ile hesaplanir
                </div>
                <div className="text-[11px] text-slate-400 mt-1">
                  Saatlik Devir Hizi: {turnoversPerHour}/sa · Doluluk %{occupancyPct}
                </div>
              </>
            )}
          </CardContent>
        </Card>
      </div>

      {/* V3.3 Digital Twin Floor Plan Map */}
      {cafe && cafe.tables.length > 0 && (
        <FloorPlanMap
          tables={cafe.tables}
          nextFreeTable={cafe.next_free_table}
          cleaningTableId={cleaningTableId}
          onCleanTable={handleCleanTable}
        />
      )}

      {/* Tables + Customer Sessions */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <Card className="lg:col-span-7">
          <CardHeader>
            <CardTitle>Masa Bazli Durum, Oturma Suresi &amp; Devir</CardTitle>
            <CardDescription>
              Poligon Editorunde <code>Masa Poligonu (table)</code> olarak isaretlenen her masa 3 durumlu olarak izlenir.
            </CardDescription>
          </CardHeader>
          <CardContent>
            {!cafe || cafe.tables.length === 0 ? (
              <p className="text-xs text-slate-400 py-4">
                Bu kamerada henuz <code>Masa Poligonu</code> tanimli degil. &quot;Poligon &amp; Kapi Cizgisi&quot; sekmesinden her masayi ayri poligon olarak cizebilirsiniz.
              </p>
            ) : (
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                {cafe.tables.map((t) => {
                  const statusBadge = getTableBadge(t.status);
                  const borderAccent =
                    t.needs_service
                      ? "border-rose-500/50"
                      : t.status === "needs_cleaning"
                      ? "border-amber-500/40"
                      : "border-slate-800";

                  return (
                    <div
                      key={t.table_id}
                      className={`p-3.5 rounded-xl bg-slate-950/75 border ${borderAccent} space-y-2.5`}
                    >
                      <div className="flex items-start justify-between gap-2">
                        <div className="min-w-0">
                          <span className="text-sm font-semibold text-white">{t.name}</span>
                          {t.current_session_formatted && (
                            <div className="text-[11px] text-emerald-300 font-mono flex items-center gap-1 mt-0.5">
                              <Clock className="w-3 h-3" />
                              Oturum: {t.current_session_formatted}
                            </div>
                          )}
                        </div>
                        <div className="flex flex-col items-end gap-1 shrink-0">
                          <Badge variant={statusBadge.variant}>{statusBadge.label}</Badge>
                          {t.needs_service && (
                            <Badge variant="rose" className="animate-pulse">
                              SERVIS BEKLIYOR!
                            </Badge>
                          )}
                        </div>
                      </div>

                      <div className="grid grid-cols-2 gap-2 text-xs text-slate-400">
                        <div>
                          Anlik Kisi: <strong className="text-slate-100">{t.current_customers}</strong>
                        </div>
                        <div>
                          Tekil Musteri: <strong className="text-slate-100">{t.customer_count}</strong>
                        </div>
                        <div>
                          Ort. Oturma: <strong className="text-cyan-300">{t.avg_dwell_sec} sn</strong>
                        </div>
                        <div>
                          Masa Devri: <strong className="text-amber-300">{t.turnover_count}</strong>
                        </div>
                      </div>

                      {(t.eta_label || typeof t.heat_pct === "number") && (
                        <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-slate-800/80 text-[11px]">
                          {t.eta_label ? (
                            <span
                              className={`inline-flex items-center gap-1 font-medium ${
                                t.status === "empty"
                                  ? "text-emerald-300"
                                  : t.status === "needs_cleaning"
                                  ? "text-amber-300"
                                  : "text-cyan-300"
                              }`}
                            >
                              <Clock className="w-3 h-3" />
                              {t.eta_label}
                            </span>
                          ) : (
                            <span />
                          )}
                          {typeof t.heat_pct === "number" && (
                            <span className="inline-flex items-center gap-1 text-amber-300/90 font-mono">
                              <Flame className="w-3 h-3 text-orange-400" />
                              Isı %{Math.round(t.heat_pct)}
                            </span>
                          )}
                        </div>
                      )}

                      {t.status === "needs_cleaning" && (
                        <Button
                          type="button"
                          size="sm"
                          variant="secondary"
                          data-testid={`btn-clean-${t.table_id}`}
                          disabled={cleaningTableId === t.table_id}
                          onClick={() => handleCleanTable(t.table_id)}
                          className="w-full border-amber-500/40 text-amber-200 hover:bg-amber-500/20"
                        >
                          <Check className="w-3.5 h-3.5" />
                          {cleaningTableId === t.table_id ? "Guncelleniyor..." : "Temizlendi ✓"}
                        </Button>
                      )}
                    </div>
                  );
                })}
              </div>
            )}
          </CardContent>
        </Card>

        <Card className="lg:col-span-5">
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <Clock className="w-4 h-4 text-emerald-400" />
              Musteri Bazli Oturma &amp; Kalma Sureleri
            </CardTitle>
            <CardDescription>
              Dislama poligonu haric onayli musterilerin kalma suresi (uzundan kisaya)
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-2 max-h-80 overflow-y-auto">
            {!cafe || !cafe.customer_sessions || cafe.customer_sessions.length === 0 ? (
              <p className="text-xs text-slate-400 py-3">Henuz onayli musteri oturumu yok.</p>
            ) : (
              cafe.customer_sessions.map((cs) => (
                <div
                  key={cs.track_id}
                  className="p-2.5 rounded-xl bg-slate-950/75 border border-slate-800 flex items-center justify-between gap-2 text-xs"
                >
                  <div className="min-w-0">
                    <div className="flex items-center gap-2">
                      <span className="font-semibold text-white">{cs.label}</span>
                      <Badge variant={cs.status === "oturuyor" ? "emerald" : "secondary"}>
                        {cs.status === "oturuyor" ? "Oturuyor" : "Ayrildi"}
                      </Badge>
                    </div>
                    <div className="text-[11px] text-slate-400 truncate mt-0.5">
                      Bolge: {cs.zone_name}
                    </div>
                  </div>
                  <div className="text-right shrink-0">
                    <div className="font-bold text-emerald-400 text-sm">{cs.dwell_formatted}</div>
                    <div className="text-[10px] text-slate-500">{cs.dwell_sec} sn</div>
                  </div>
                </div>
              ))
            )}
          </CardContent>
        </Card>
      </div>

      {/* Polygon-Free Dynamic Queue Analysis (V3/V4) */}
      {showDynamicQueue && (
        <>
          <MarketFloorMap
            zones={camera.zones}
            dynamicQueue={dynamicQueue}
            doorEntries={doorEntries}
            doorExits={doorExits}
            queueAnalytics={queue}
          />
          <Card data-testid="dynamic-queue-card">
          <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2 pb-3">
            <div>
              <CardTitle className="flex items-center gap-2 text-sm sm:text-base">
                <GitBranch className="w-4 h-4 text-cyan-400" />
                Poligonsuz Dinamik Kuyruk Analizi (V3)
              </CardTitle>
              <CardDescription>
                Kuyruk soldan, sağdan veya kıvrılarak uzasa da yön bağımsız zincirleme takip edilir.
              </CardDescription>
            </div>
            <Badge
              variant={
                dynamicQueue?.mode === "anchor_chain"
                  ? "emerald"
                  : dynamicQueue?.mode === "auto_dbscan"
                  ? "default"
                  : "secondary"
              }
              data-testid="dynamic-queue-mode-badge"
            >
              {dynamicQueue?.mode === "anchor_chain"
                ? "Kasa Zinciri (BFS)"
                : dynamicQueue?.mode === "auto_dbscan"
                ? "Otomatik DBSCAN"
                : dynamicQueue?.mode === "disabled"
                ? "Devre Dışı"
                : "Otomatik DBSCAN"}
            </Badge>
          </CardHeader>
          <CardContent className="space-y-3">
            <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-3">
              <div className="p-3 rounded-xl bg-slate-950/75 border border-slate-800">
                <div className="text-[11px] text-slate-400">Maks. Dinamik Kuyruk</div>
                <div className="text-xl font-bold text-cyan-300 mt-1">
                  {dynamicQueue?.peak_queue_length ?? 0} kişi
                </div>
              </div>
              <div className="p-3 rounded-xl bg-slate-950/75 border border-slate-800">
                <div className="text-[11px] text-slate-400">Ort. Kuyruk</div>
                <div className="text-xl font-bold text-slate-100 mt-1">
                  {dynamicQueue ? dynamicQueue.avg_queue_length.toFixed(1) : "0.0"} kişi
                </div>
              </div>
              <div className="p-3 rounded-xl bg-slate-950/75 border border-slate-800">
                <div className="text-[11px] text-slate-400">Ort. Bekleme Süresi</div>
                <div className="text-xl font-bold text-emerald-300 mt-1">
                  {dynamicQueue ? `${Math.round(dynamicQueue.avg_wait_sec)} sn` : "0 sn"}
                </div>
              </div>
              <div className="p-3 rounded-xl bg-slate-950/75 border border-slate-800">
                <div className="text-[11px] text-slate-400">Kuyruktan Vazgeçen</div>
                <div
                  className={`text-xl font-bold mt-1 ${
                    (dynamicQueue?.abandoned_count ?? 0) > 0 ? "text-amber-300" : "text-slate-100"
                  }`}
                >
                  {dynamicQueue?.abandoned_count ?? 0}
                </div>
              </div>
              <div className="p-3 rounded-xl bg-slate-950/75 border border-slate-800">
                <div className="text-[11px] text-slate-400">Önerilen Açık Kasa</div>
                <div
                  className={`text-xl font-bold mt-1 ${
                    (dynamicQueue?.recommended_open_checkouts ?? 1) >= 2
                      ? "text-rose-300"
                      : "text-emerald-300"
                  }`}
                >
                  {dynamicQueue?.recommended_open_checkouts ?? 1} Kasa
                </div>
              </div>
              <div className="p-3 rounded-xl bg-slate-950/75 border border-slate-800">
                <div className="text-[11px] text-slate-400">Gerçek İlgilenme</div>
                <div className="text-xl font-bold text-cyan-300 mt-1">
                  %{queue?.engagement_rate_pct ?? 0}
                </div>
              </div>
            </div>
            <p className="text-[11px] text-slate-400">
              İpucu: Kuyruklar sabit bir kutuya sıkıştırılmaz; ister sola, ister sağa, ister L şeklinde kıvrılsın zincir mesafesi (boy oranı) ile dinamik olarak ölçülür.
            </p>
          </CardContent>
        </Card>
        </>
      )}

      {/* Queue Waiting, Abandonment & Transit vs Engaged (arXiv:2601.00928) */}
      <Card data-testid="queue-analytics-card">
        <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2">
          <div>
            <CardTitle>
              Kuyruk Bekleme, Vazgecme &amp; Gecis/Inceleme (arXiv:2601.00928)
            </CardTitle>
            <CardDescription>
              Kasa/reyon (<code>market</code>) bolgelerinde bekleme suresi, kuyruktan vazgecenler ve gercek inceleme orani.
            </CardDescription>
          </div>
          {queue && (
            <div className="flex flex-wrap items-center gap-2">
              <Badge variant="default">Ilgi Orani: %{queue.engagement_rate_pct}</Badge>
              <Badge variant="emerald">Inceleyen: {queue.total_engaged}</Badge>
              <Badge variant="secondary">Gecen: {queue.total_transit}</Badge>
              <Badge variant={queue.total_abandoned > 0 ? "amber" : "secondary"}>
                Vazgecen: {queue.total_abandoned}
              </Badge>
            </div>
          )}
        </CardHeader>
        <CardContent>
          {!queue || queue.zones.length === 0 ? (
            <p className="text-xs text-slate-400 py-2">
              Kuyruk/reyon analitigi icin Poligon Editorunde <code>Market / Kasa (market)</code> bolgesi tanimlayin.
            </p>
          ) : (
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
              {queue.zones.map((z) => (
                <div
                  key={z.zone_id}
                  className={`p-3.5 rounded-xl bg-slate-950/75 border ${
                    z.wait_alert_triggered ? "border-rose-500/40" : "border-slate-800"
                  } space-y-2 text-xs`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold text-white truncate">{z.name}</span>
                    {z.wait_alert_triggered ? (
                      <Badge variant="rose">Bekleme Uyarisi</Badge>
                    ) : (
                      <Badge variant="default">Ilgi %{z.engagement_rate_pct}</Badge>
                    )}
                  </div>
                  <div className="grid grid-cols-2 gap-1.5 text-slate-400">
                    <div>
                      Ort. Bekleme: <strong className="text-cyan-300">{z.avg_wait_sec} sn</strong>
                    </div>
                    <div>
                      Vazgecen:{" "}
                      <strong className={z.abandoned_count > 0 ? "text-amber-300" : "text-slate-200"}>
                        {z.abandoned_count} (%{z.abandonment_rate_pct})
                      </strong>
                    </div>
                    <div>
                      Gercek Inceleyen (Engaged):{" "}
                      <strong className="text-emerald-300">{z.engaged_visitors}</strong>
                    </div>
                    <div>
                      Sadece Gecen (Transit):{" "}
                      <strong className="text-slate-200">{z.transit_visitors}</strong>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          )}
        </CardContent>
      </Card>

      {/* V3.3 Visual Shift Staffing Bar Chart */}
      {staffingHours.length > 0 && (
        <Card data-testid="shift-staffing-strip">
          <CardHeader className="pb-3 flex flex-row flex-wrap items-center justify-between gap-3">
            <div>
              <CardTitle className="flex items-center gap-2 text-sm sm:text-base">
                <UserCheck className="w-4 h-4 text-amber-400" />
                Vardiya Başına Doğru Personel
              </CardTitle>
              <CardDescription>
                Saatlik ziyaretçi yoğunluğuna göre zirve saatlerde önerilen minimum vardiya personel dağılımı
              </CardDescription>
            </div>
            {primaryPeakSlot && (
              <Badge variant="amber" className="shrink-0">
                <Users className="w-3 h-3" />
                Zirve Öneri: {maxStaff} Personel ({primaryPeakSlot.hour})
              </Badge>
            )}
          </CardHeader>
          <CardContent>
            <div className="overflow-x-auto pb-1">
              <div className="relative flex items-end justify-between gap-2.5 min-w-max pt-4 pb-1 px-2 rounded-xl bg-slate-950/75 border border-slate-800/90">
                {/* Subtle horizontal reference lines */}
                <div className="pointer-events-none absolute inset-x-3 top-10 border-t border-dashed border-slate-800/80" />
                <div className="pointer-events-none absolute inset-x-3 top-24 border-t border-dashed border-slate-800/60" />

                {staffingHours.map((slot) => {
                  const staff = slot.recommended_staff ?? 0;
                  const isPeak =
                    staff >= maxStaff ||
                    (staffingHours.length >= 4 && topTwoPeakHours.has(slot.hour) && staff > 1) ||
                    slot.hour === camera.kpis.peak_hour;
                  const barPx = Math.max(24, Math.round((staff / Math.max(1, maxStaff)) * 108));

                  return (
                    <div
                      key={slot.hour}
                      className="relative z-10 flex flex-col items-center justify-end flex-1 min-w-[54px] max-w-[82px]"
                    >
                      {/* Bar column container */}
                      <div className="w-full h-36 flex flex-col items-center justify-end gap-1.5">
                        {/* Staff count badge sitting right on top of bar */}
                        <div
                          className={`inline-flex items-center gap-1 px-1.5 py-0.5 rounded-md text-[11px] font-bold font-mono shrink-0 ${
                            isPeak
                              ? "bg-amber-500/20 text-amber-200 border border-amber-500/40"
                              : "text-cyan-200"
                          }`}
                        >
                          <Users
                            className={`w-3 h-3 ${isPeak ? "text-amber-400" : "text-cyan-400"}`}
                          />
                          <span>{staff}</span>
                        </div>

                        {/* Vertical bar */}
                        <div
                          style={{ height: `${barPx}px` }}
                          className={`w-9 sm:w-11 rounded-t-lg border transition-all shrink-0 ${
                            isPeak
                              ? "bg-gradient-to-t from-amber-600/90 via-amber-500/85 to-orange-400 border-amber-300/70 shadow-[0_0_16px_rgba(245,158,11,0.35)]"
                              : "bg-gradient-to-t from-slate-800/90 via-cyan-900/75 to-cyan-500/75 border-cyan-500/40"
                          }`}
                          title={`${slot.hour}: ${staff} personel önerisi (${slot.visitors} ziyaretçi)`}
                        />
                      </div>

                      {/* Hour & visitor footer */}
                      <div className="mt-2 text-center">
                        <div
                          className={`text-[11px] font-semibold font-mono ${
                            isPeak ? "text-amber-300" : "text-slate-300"
                          }`}
                        >
                          {slot.hour}
                        </div>
                        <div className="text-[10px] text-slate-500">{slot.visitors} ziy.</div>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 mt-2.5 text-[11px] text-slate-400">
              <div className="flex items-center gap-4">
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-2.5 h-2.5 rounded-sm bg-gradient-to-t from-amber-600 to-orange-400" />
                  Zirve Saat (Yüksek Personel)
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-2.5 h-2.5 rounded-sm bg-gradient-to-t from-slate-800 to-cyan-500" />
                  Normal Vardiya
                </span>
              </div>
              <span className="text-[10px] text-slate-500">
                Toplam {staffingHours.length} saatlik vardiya projeksiyonu
              </span>
            </div>
          </CardContent>
        </Card>
      )}
    </div>
  );
}
