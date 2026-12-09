"use client";

import React, { useEffect, useState } from "react";
import {
  CheckCircle2,
  Cpu,
  Eye,
  MapPin,
  RefreshCw,
  Save,
  SlidersHorizontal,
  Sparkles,
  X,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import {
  fetchCameraSettings,
  reanalyzeCamera,
  saveCameraSettings,
  type AnalyticsSettings,
  type CameraDetail,
  type HudMode,
  type ModeType,
  type RfDetrVariant,
  type TrackingAnchor,
} from "@/lib/api";

interface SettingsPanelProps {
  cameraId: string;
  cameraMode: ModeType;
  onSettingsSaved?: () => void;
  onReanalyzed?: (detail: CameraDetail) => void;
}

type DurationUnit = "sec" | "min";

type DurationFieldKey =
  | "service_wait_alert_sec"
  | "min_session_for_clean_sec"
  | "occupy_debounce_sec"
  | "vacate_debounce_sec"
  | "expected_table_dwell_sec"
  | "queue_wait_alert_sec"
  | "queue_abandon_min_sec"
  | "browse_min_sec";

interface DurationFieldSpec {
  key: DurationFieldKey;
  label: string;
  hint: string;
  group: "table" | "queue";
}

const DURATION_FIELDS: DurationFieldSpec[] = [
  {
    key: "service_wait_alert_sec",
    label: "Servis Bekleme Uyarı Eşiği",
    hint: "Masa dolduktan sonra garson gelmezse kırmızı uyarı verir (varsayılan 300 sn = 5 dk).",
    group: "table",
  },
  {
    key: "min_session_for_clean_sec",
    label: "Temizlenmeli Tetikleme Min. Oturma Süresi",
    hint: "Bu süreden uzun oturulup boşalan masalar sarı 'TEMIZLENMELI' olur (varsayılan 60 sn).",
    group: "table",
  },
  {
    key: "occupy_debounce_sec",
    label: "Masa Dolma Onay Süresi (Debounce)",
    hint: "Masadan sadece geçip gidenleri elemek için minimum oturma onay süresi.",
    group: "table",
  },
  {
    key: "vacate_debounce_sec",
    label: "Masa Boşalma Onay Süresi (Debounce)",
    hint: "Kısa süreli algılama kopmalarında masanın erken boş sayılmasını önler.",
    group: "table",
  },
  {
    key: "expected_table_dwell_sec",
    label: "Beklenen Ortalama Masa Oturma Süresi (ETA)",
    hint: "Sıradaki boşalacak masa kalan süre tahmini için baz alınır (varsayılan 1800 sn = 30 dk).",
    group: "table",
  },
  {
    key: "queue_wait_alert_sec",
    label: "Kuyruk Bekleme Uyarı Eşiği",
    hint: "Kasa/sıra bölgesinde bu süreyi aşan beklemelerde uyarı üretir (varsayılan 120 sn).",
    group: "queue",
  },
  {
    key: "queue_abandon_min_sec",
    label: "Kuyruktan Vazgeçme Min. Bekleme",
    hint: "Kuyrukta en az bu kadar bekleyip ödeme/kasa tamamlamadan ayrılanları sayar (varsayılan 20 sn).",
    group: "queue",
  },
  {
    key: "browse_min_sec",
    label: "Gerçek İnceleme (Engaged) Min. Süre",
    hint: "Reyon/kasa bölgesinde geçiş (transit) ile gerçek incelemeyi ayırır (varsayılan 4 sn).",
    group: "queue",
  },
];

const REAL_CAFE_TEMPLATE: AnalyticsSettings = {
  rfdetr_variant: "small",
  conf_threshold: 0.35,
  service_wait_alert_sec: 300,
  min_session_for_clean_sec: 60,
  occupy_debounce_sec: 4,
  vacate_debounce_sec: 6,
  expected_table_dwell_sec: 1800,
  queue_wait_alert_sec: 120,
  queue_abandon_min_sec: 20,
  browse_min_sec: 4,
  browse_max_speed_norm: 0.08,
  hud_mode: "clean",
  tracking_anchor: "head",
  dynamic_queue_enabled: true,
  queue_distance_norm: 0.9,
  checkout_anchor: null,
  telegram_enabled: false,
  telegram_bot_token: "",
  telegram_chat_id: "",
};

const QUICK_TEST_TEMPLATE: AnalyticsSettings = {
  rfdetr_variant: "small",
  conf_threshold: 0.35,
  service_wait_alert_sec: 15,
  min_session_for_clean_sec: 10,
  occupy_debounce_sec: 2,
  vacate_debounce_sec: 3,
  expected_table_dwell_sec: 45,
  queue_wait_alert_sec: 12,
  queue_abandon_min_sec: 10,
  browse_min_sec: 3,
  browse_max_speed_norm: 0.08,
  hud_mode: "clean",
  tracking_anchor: "head",
  dynamic_queue_enabled: true,
  queue_distance_norm: 0.9,
  checkout_anchor: null,
  telegram_enabled: false,
  telegram_bot_token: "",
  telegram_chat_id: "",
};

const HUD_MODES: { value: HudMode; label: string; note: string }[] = [
  {
    value: "clean",
    label: "Temiz İşletme Modu (Clean)",
    note: "Kutu gürültüsü olmadan temiz özet HUD ve KVKK gizliliği.",
  },
  {
    value: "debug",
    label: "Geliştirici Kutuları (Debug)",
    note: "Bounding box, takip ID'si ve ham tespit katmanlarını gösterir.",
  },
];

const TRACKING_ANCHORS: { value: TrackingAnchor; label: string; note: string }[] = [
  {
    value: "head",
    label: "Baş-Merkezli (Önerilen, %85 daha az çakışma)",
    note: "Masa ve kuyruk kalabalığında gövde örtüşmesini en aza indirir.",
  },
  {
    value: "body",
    label: "Tam Gövde",
    note: "Klasik ayak/gövde kutusu referanslı konumlandırma.",
  },
];

const MODEL_VARIANTS: { value: RfDetrVariant; label: string; note: string }[] = [
  { value: "nano", label: "RF-DETR Nano", note: "En yüksek FPS / düşük VRAM" },
  { value: "small", label: "RF-DETR Small", note: "Dengeli hız ve doğruluk (Önerilen)" },
  { value: "medium", label: "RF-DETR Medium", note: "Maksimum doğruluk / kalabalık sahne" },
];

// Boundary cases: 0, fractional seconds, non-finite input -> clamp to >= 0 with 2-decimal precision
function secondsToDisplay(seconds: number, unit: DurationUnit): number {
  if (!Number.isFinite(seconds) || seconds < 0) return 0;
  if (unit === "min") return Math.round((seconds / 60) * 100) / 100;
  return Math.round(seconds * 10) / 10;
}

function displayToSeconds(displayValue: number, unit: DurationUnit): number {
  if (!Number.isFinite(displayValue) || displayValue < 0) return 0;
  if (unit === "min") return Math.round(displayValue * 60 * 10) / 10;
  return Math.round(displayValue * 10) / 10;
}

function DurationFieldInput({
  field,
  seconds,
  unit,
  onChange,
}: {
  field: DurationFieldSpec;
  seconds: number;
  unit: DurationUnit;
  onChange: (key: DurationFieldKey, rawInput: string) => void;
}) {
  return (
    <div className="space-y-1">
      <div className="flex items-center justify-between gap-2 text-xs">
        <label htmlFor={`setting-${field.key}`} className="font-medium text-slate-200">
          {field.label}
        </label>
        <span className="text-[11px] text-cyan-300 font-mono">{seconds} sn</span>
      </div>
      <div className="flex items-center gap-2">
        <input
          id={`setting-${field.key}`}
          type="number"
          min={0}
          step={unit === "min" ? 0.1 : 1}
          value={secondsToDisplay(seconds, unit)}
          onChange={(e) => onChange(field.key, e.target.value)}
          className="w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-1.5 text-sm text-white focus:outline-none focus:border-cyan-400"
        />
        <span className="text-xs text-slate-400 w-8 shrink-0">
          {unit === "min" ? "dk" : "sn"}
        </span>
      </div>
      <p className="text-[11px] text-slate-400">{field.hint}</p>
    </div>
  );
}

export function SettingsPanel({
  cameraId,
  cameraMode,
  onSettingsSaved,
  onReanalyzed,
}: SettingsPanelProps) {
  const [settings, setSettings] = useState<AnalyticsSettings | null>(null);
  const [unit, setUnit] = useState<DurationUnit>("sec");
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [reanalyzing, setReanalyzing] = useState(false);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [errMsg, setErrMsg] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setErrMsg(null);
    setStatusMsg(null);

    fetchCameraSettings(cameraId)
      .then((res) => {
        if (!cancelled) {
          setSettings({
            ...res.settings,
            expected_table_dwell_sec: res.settings.expected_table_dwell_sec ?? 1800,
          });
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setErrMsg(err instanceof Error ? err.message : "Kamera ayarları yüklenemedi.");
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [cameraId]);

  function updateDurationField(key: DurationFieldKey, rawInput: string) {
    const parsed = Number(rawInput);
    const nextSeconds = rawInput === "" ? 0 : displayToSeconds(parsed, unit);
    setSettings((prev) => (prev ? { ...prev, [key]: nextSeconds } : prev));
  }

  function applyTemplate(template: AnalyticsSettings, label: string) {
    setSettings((prev) => ({
      ...template,
      checkout_anchor: prev?.checkout_anchor ?? template.checkout_anchor,
    }));
    setErrMsg(null);
    setStatusMsg(`"${label}" forma dolduruldu. Uygulamak için kaydedin.`);
  }

  async function persistSettings() {
    if (!settings) return;
    setSaving(true);
    setErrMsg(null);
    setStatusMsg(null);
    try {
      const saved = await saveCameraSettings(cameraId, settings);
      setSettings(saved.settings);
      setStatusMsg("Ayarlar kaydedildi ve aktif canlı akışa anında uygulandı (hot-reload).");
      onSettingsSaved?.();
    } catch (err) {
      setErrMsg(err instanceof Error ? err.message : "Ayarlar kaydedilemedi.");
    } finally {
      setSaving(false);
    }
  }

  async function persistAndReanalyze() {
    if (!settings) return;
    setReanalyzing(true);
    setErrMsg(null);
    setStatusMsg(null);
    try {
      const saved = await saveCameraSettings(cameraId, settings);
      setSettings(saved.settings);
      const updated = await reanalyzeCamera(cameraId, { mode: cameraMode });
      setStatusMsg("Ayarlar kaydedildi ve kamera yeni eşiklerle yeniden analiz edildi.");
      onReanalyzed?.(updated);
    } catch (err) {
      setErrMsg(err instanceof Error ? err.message : "Kaydet ve yeniden analiz başarısız.");
    } finally {
      setReanalyzing(false);
    }
  }

  const busy = saving || reanalyzing;
  const tableFields = DURATION_FIELDS.filter((field) => field.group === "table");
  const queueFields = DURATION_FIELDS.filter((field) => field.group === "queue");

  return (
    <div className="space-y-5" data-testid="settings-panel">
      <Card>
        <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-3">
          <div>
            <CardTitle className="flex items-center gap-2">
              <SlidersHorizontal className="w-4 h-4 text-cyan-400" />
              Ayarlar &amp; Eşikler (V2 · Kamera Bazlı)
            </CardTitle>
            <CardDescription>
              Masa servis/temizlik sürelerini, kuyruk vazgeçme eşiklerini ve RF-DETR (Apache-2.0) model hassasiyetini bu kamera için özelleştirin.
            </CardDescription>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div
              className="inline-flex rounded-lg bg-slate-950 p-1 border border-slate-800 text-xs"
              role="group"
              aria-label="Süre Birimi"
            >
              <button
                type="button"
                data-testid="unit-toggle-sec"
                onClick={() => setUnit("sec")}
                className={`px-2.5 py-1 rounded-md font-medium transition ${
                  unit === "sec"
                    ? "bg-cyan-500 text-slate-950"
                    : "text-slate-300 hover:text-white"
                }`}
              >
                Saniye (sn)
              </button>
              <button
                type="button"
                data-testid="unit-toggle-min"
                onClick={() => setUnit("min")}
                className={`px-2.5 py-1 rounded-md font-medium transition ${
                  unit === "min"
                    ? "bg-cyan-500 text-slate-950"
                    : "text-slate-300 hover:text-white"
                }`}
              >
                Dakika (dk)
              </button>
            </div>
          </div>
        </CardHeader>

        <CardContent className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-800/70 pt-3">
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <span className="text-slate-400 flex items-center gap-1">
              <Sparkles className="w-3.5 h-3.5 text-amber-400" /> Hızlı Şablon Doldur:
            </span>
            <Button
              type="button"
              size="sm"
              variant="secondary"
              data-testid="btn-preset-real-cafe"
              disabled={loading || busy}
              onClick={() => applyTemplate(REAL_CAFE_TEMPLATE, "Gerçek Kafe Varsayılanları")}
            >
              Gerçek Kafe Varsayılanları
            </Button>
            <Button
              type="button"
              size="sm"
              variant="outline"
              data-testid="btn-preset-quick-test"
              disabled={loading || busy}
              onClick={() => applyTemplate(QUICK_TEST_TEMPLATE, "Hızlı Test Şablonu (10-15 sn)")}
            >
              Hızlı Test Şablonu (10-15 sn)
            </Button>
          </div>
          <Badge variant="emerald">Kamera: {cameraId}</Badge>
        </CardContent>
      </Card>

      {loading || !settings ? (
        <Card>
          <CardContent className="py-12 text-center text-xs text-slate-400">
            {errMsg ? errMsg : "Kamera ayarları yükleniyor..."}
          </CardContent>
        </Card>
      ) : (
        <>
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
            {/* Table State & Service Thresholds */}
            <Card className="lg:col-span-6">
              <CardHeader>
                <CardTitle>Masa Durum, Servis &amp; Temizlik Eşikleri</CardTitle>
                <CardDescription>
                  Süreler {unit === "min" ? "dakika (dk)" : "saniye (sn)"} cinsinden düzenlenir; kaydederken saniyeye dönüştürülür.
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-4">
                {tableFields.map((field) => (
                  <DurationFieldInput
                    key={field.key}
                    field={field}
                    seconds={settings[field.key]}
                    unit={unit}
                    onChange={updateDurationField}
                  />
                ))}
              </CardContent>
            </Card>

            {/* Queue, Abandonment & Transit/Browse Thresholds */}
            <Card className="lg:col-span-6">
              <CardHeader>
                <CardTitle>Kuyruk, Vazgeçme &amp; İnceleme Eşikleri</CardTitle>
                <CardDescription>
                  Kasa/reyon bölgelerinde bekleme uyarısı, kuyruktan vazgeçme ve geçiş/inceleme ayrımı.
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-4">
                {queueFields.map((field) => (
                  <DurationFieldInput
                    key={field.key}
                    field={field}
                    seconds={settings[field.key]}
                    unit={unit}
                    onChange={updateDurationField}
                  />
                ))}

                <div className="space-y-1 pt-1 border-t border-slate-800/70">
                  <div className="flex items-center justify-between gap-2 text-xs">
                    <label htmlFor="setting-browse_max_speed_norm" className="font-medium text-slate-200">
                      Gerçek İnceleme Maks. Hız (Normalize)
                    </label>
                    <span className="text-[11px] text-cyan-300 font-mono">
                      {settings.browse_max_speed_norm}
                    </span>
                  </div>
                  <input
                    id="setting-browse_max_speed_norm"
                    type="number"
                    min={0.01}
                    max={1}
                    step={0.01}
                    value={settings.browse_max_speed_norm}
                    onChange={(e) => {
                      const val = Number(e.target.value);
                      setSettings((prev) =>
                        prev
                          ? { ...prev, browse_max_speed_norm: Number.isFinite(val) ? val : 0.08 }
                          : prev
                      );
                    }}
                    className="w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-1.5 text-sm text-white focus:outline-none focus:border-cyan-400"
                  />
                  <p className="text-[11px] text-slate-400">
                    Kare genişliğine normalize hareket hızı bu değerin altındaysa gerçek inceleme sayılır (varsayılan 0.08).
                  </p>
                </div>
              </CardContent>
            </Card>
          </div>

          {/* V3 View, Head-Centered Tracking & Polygon-Free Dynamic Queue */}
          <Card data-testid="v3-settings-card">
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <Eye className="w-4 h-4 text-cyan-400" />
                V3 Görünüm, Baş-Merkezli Takip &amp; Poligonsuz Kuyruk
              </CardTitle>
              <CardDescription>
                İşletme odaklı temiz video çıktısı, kalabalıkta çakışmayı azaltan baş-merkezli takip ve yönsüz dinamik kuyruk motoru.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-5">
              <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
                <div className="space-y-2">
                  <span className="block text-xs font-medium text-slate-200">Görünüm Modu</span>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                    {HUD_MODES.map((opt) => {
                      const active = settings.hud_mode === opt.value;
                      return (
                        <button
                          key={opt.value}
                          type="button"
                          data-testid={`hud-mode-${opt.value}`}
                          onClick={() =>
                            setSettings((prev) => (prev ? { ...prev, hud_mode: opt.value } : prev))
                          }
                          className={`p-2.5 rounded-xl border text-left transition ${
                            active
                              ? "bg-cyan-500/15 border-cyan-500/50 text-cyan-100"
                              : "bg-slate-950 border-slate-800 text-slate-300 hover:border-slate-700"
                          }`}
                        >
                          <div className="text-xs font-semibold">{opt.label}</div>
                          <div className="text-[10px] text-slate-400 mt-0.5">{opt.note}</div>
                        </button>
                      );
                    })}
                  </div>
                </div>

                <div className="space-y-2">
                  <span className="block text-xs font-medium text-slate-200">Takip Çıpası</span>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                    {TRACKING_ANCHORS.map((opt) => {
                      const active = settings.tracking_anchor === opt.value;
                      return (
                        <button
                          key={opt.value}
                          type="button"
                          data-testid={`tracking-anchor-${opt.value}`}
                          onClick={() =>
                            setSettings((prev) =>
                              prev ? { ...prev, tracking_anchor: opt.value } : prev
                            )
                          }
                          className={`p-2.5 rounded-xl border text-left transition ${
                            active
                              ? "bg-emerald-500/15 border-emerald-500/50 text-emerald-100"
                              : "bg-slate-950 border-slate-800 text-slate-300 hover:border-slate-700"
                          }`}
                        >
                          <div className="text-xs font-semibold">{opt.label}</div>
                          <div className="text-[10px] text-slate-400 mt-0.5">{opt.note}</div>
                        </button>
                      );
                    })}
                  </div>
                </div>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-5 pt-4 border-t border-slate-800/70">
                <div className="space-y-3">
                  <label className="flex items-start gap-2.5 cursor-pointer select-none">
                    <input
                      type="checkbox"
                      data-testid="toggle-dynamic-queue"
                      checked={settings.dynamic_queue_enabled}
                      onChange={(e) =>
                        setSettings((prev) =>
                          prev ? { ...prev, dynamic_queue_enabled: e.target.checked } : prev
                        )
                      }
                      className="mt-0.5 h-4 w-4 rounded border-slate-700 bg-slate-950 accent-cyan-400"
                    />
                    <span className="text-xs">
                      <span className="font-semibold text-slate-100 block">
                        Poligonsuz Dinamik Kuyruk Takibi
                      </span>
                      <span className="text-[11px] text-slate-400">
                        Kuyruk soldan, sağdan veya kıvrılarak uzasa bile poligon çizmeden zincirleme takip eder.
                      </span>
                    </span>
                  </label>

                  <div className="flex flex-wrap items-center gap-2 pt-1">
                    {settings.checkout_anchor ? (
                      <>
                        <Badge variant="amber" data-testid="badge-checkout-anchor">
                          <MapPin className="w-3 h-3" />
                          Kasa Çıpası: [{settings.checkout_anchor[0].toFixed(2)},{" "}
                          {settings.checkout_anchor[1].toFixed(2)}]
                        </Badge>
                        <Button
                          type="button"
                          size="sm"
                          variant="outline"
                          data-testid="btn-clear-checkout-anchor"
                          onClick={() =>
                            setSettings((prev) =>
                              prev ? { ...prev, checkout_anchor: null } : prev
                            )
                          }
                          className="h-6 px-2 text-[11px]"
                        >
                          <X className="w-3 h-3" /> Temizle (Otomatik DBSCAN)
                        </Button>
                      </>
                    ) : (
                      <Badge variant="secondary" data-testid="badge-checkout-anchor">
                        <MapPin className="w-3 h-3" />
                        Otomatik DBSCAN (Çıpa Yok)
                      </Badge>
                    )}
                  </div>
                </div>

                <div className="space-y-2">
                  <div className="flex items-center justify-between text-xs">
                    <label htmlFor="setting-queue_distance_norm" className="font-medium text-slate-200">
                      Kuyruk Zincir Mesafesi (Boy Oranı)
                    </label>
                    <Badge variant="default">{settings.queue_distance_norm.toFixed(2)}×</Badge>
                  </div>
                  <div className="flex items-center gap-3">
                    <input
                      id="setting-queue_distance_norm"
                      data-testid="input-queue-distance-norm"
                      type="range"
                      min={0.35}
                      max={2.5}
                      step={0.05}
                      disabled={!settings.dynamic_queue_enabled}
                      value={settings.queue_distance_norm}
                      onChange={(e) => {
                        const val = Number(e.target.value);
                        setSettings((prev) =>
                          prev
                            ? {
                                ...prev,
                                queue_distance_norm: Number.isFinite(val)
                                  ? Math.min(2.5, Math.max(0.35, val))
                                  : 0.9,
                              }
                            : prev
                        );
                      }}
                      className="w-full accent-cyan-400 disabled:opacity-40"
                    />
                    <input
                      type="number"
                      min={0.35}
                      max={2.5}
                      step={0.05}
                      disabled={!settings.dynamic_queue_enabled}
                      value={settings.queue_distance_norm}
                      onChange={(e) => {
                        const val = Number(e.target.value);
                        setSettings((prev) =>
                          prev
                            ? {
                                ...prev,
                                queue_distance_norm: Number.isFinite(val)
                                  ? Math.min(2.5, Math.max(0.35, val))
                                  : 0.9,
                              }
                            : prev
                        );
                      }}
                      className="w-20 bg-slate-950 border border-slate-700 rounded-lg px-2 py-1 text-xs text-white text-right disabled:opacity-40"
                    />
                  </div>
                  <div className="flex justify-between text-[10px] text-slate-500">
                    <span>0.35 (Çok sıkı sıra)</span>
                    <span>0.90 (Varsayılan)</span>
                    <span>2.50 (Geniş aralık)</span>
                  </div>
                </div>
              </div>
            </CardContent>
          </Card>

          {/* Telegram Staff Alerts (Optional) */}
          <Card data-testid="telegram-settings-card">
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <Sparkles className="w-4 h-4 text-amber-400" />
                Telegram Personel Bildirimi (Opsiyonel)
              </CardTitle>
              <CardDescription>
                Boş bırakılırsa kapalı kalır; aktif edildiğinde servis, temizlik ve 2. kasa darboğaz uyarılarını anında Telegram grubuna gönderir.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <label className="flex items-center gap-2.5 cursor-pointer select-none text-xs">
                <input
                  type="checkbox"
                  data-testid="toggle-telegram-enabled"
                  checked={Boolean(settings.telegram_enabled)}
                  onChange={(e) =>
                    setSettings((prev) =>
                      prev ? { ...prev, telegram_enabled: e.target.checked } : prev
                    )
                  }
                  className="h-4 w-4 rounded border-slate-700 bg-slate-950 accent-cyan-400"
                />
                <span className="font-medium text-slate-200">
                  Canlı akışta kritik uyarıları Telegram grubuna ilet
                </span>
              </label>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <div className="space-y-1">
                  <label htmlFor="setting-telegram-token" className="text-xs font-medium text-slate-200">
                    Telegram Bot Token
                  </label>
                  <input
                    id="setting-telegram-token"
                    type="password"
                    placeholder="123456:ABC-DEF..."
                    value={settings.telegram_bot_token ?? ""}
                    onChange={(e) =>
                      setSettings((prev) =>
                        prev ? { ...prev, telegram_bot_token: e.target.value } : prev
                      )
                    }
                    className="w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-1.5 text-sm text-white focus:outline-none focus:border-cyan-400"
                  />
                </div>
                <div className="space-y-1">
                  <label htmlFor="setting-telegram-chat" className="text-xs font-medium text-slate-200">
                    Personel Grubu Chat ID
                  </label>
                  <input
                    id="setting-telegram-chat"
                    type="text"
                    placeholder="-1001234567890"
                    value={settings.telegram_chat_id ?? ""}
                    onChange={(e) =>
                      setSettings((prev) =>
                        prev ? { ...prev, telegram_chat_id: e.target.value } : prev
                      )
                    }
                    className="w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-1.5 text-sm text-white focus:outline-none focus:border-cyan-400"
                  />
                </div>
              </div>
            </CardContent>
          </Card>

          {/* RF-DETR Model & Confidence */}
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <Cpu className="w-4 h-4 text-emerald-400" />
                RF-DETR (Apache-2.0) Model Boyutu &amp; Güven Eşiği
              </CardTitle>
              <CardDescription>
                Ticari kullanıma açık Apache-2.0 lisanslı RF-DETR dedektör boyutu ve algılama güven eşiği.
              </CardDescription>
            </CardHeader>
            <CardContent className="grid grid-cols-1 md:grid-cols-2 gap-5">
              <div className="space-y-2">
                <span className="block text-xs font-medium text-slate-200">
                  RF-DETR (Apache-2.0) Model Boyutu
                </span>
                <div className="grid grid-cols-3 gap-2">
                  {MODEL_VARIANTS.map((variant) => {
                    const active = settings.rfdetr_variant === variant.value;
                    return (
                      <button
                        key={variant.value}
                        type="button"
                        data-testid={`rfdetr-variant-${variant.value}`}
                        onClick={() =>
                          setSettings((prev) =>
                            prev ? { ...prev, rfdetr_variant: variant.value } : prev
                          )
                        }
                        className={`p-2.5 rounded-xl border text-left transition ${
                          active
                            ? "bg-emerald-500/15 border-emerald-500/50 text-emerald-200"
                            : "bg-slate-950 border-slate-800 text-slate-300 hover:border-slate-700"
                        }`}
                      >
                        <div className="text-xs font-semibold">{variant.label}</div>
                        <div className="text-[10px] text-slate-400 mt-0.5">{variant.note}</div>
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className="space-y-2">
                <div className="flex items-center justify-between text-xs">
                  <label htmlFor="setting-conf_threshold" className="font-medium text-slate-200">
                    Algılama Güven Eşiği (Confidence)
                  </label>
                  <Badge variant="default">{Math.round(settings.conf_threshold * 100)}%</Badge>
                </div>
                <input
                  id="setting-conf_threshold"
                  type="range"
                  min={0.1}
                  max={0.9}
                  step={0.05}
                  value={settings.conf_threshold}
                  onChange={(e) => {
                    const val = Number(e.target.value);
                    setSettings((prev) =>
                      prev ? { ...prev, conf_threshold: Number.isFinite(val) ? val : 0.35 } : prev
                    );
                  }}
                  className="w-full accent-cyan-400"
                />
                <div className="flex justify-between text-[10px] text-slate-500">
                  <span>0.10 (Daha hassas)</span>
                  <span>0.35 (Dengeli)</span>
                  <span>0.90 (Çok katı)</span>
                </div>
              </div>
            </CardContent>
          </Card>

          {/* Status & Action Footer */}
          <Card>
            <CardContent className="p-4 flex flex-wrap items-center justify-between gap-3">
              <div className="text-xs min-w-0 flex-1">
                {errMsg && <p className="text-rose-400 font-medium">{errMsg}</p>}
                {statusMsg && !errMsg && (
                  <p className="text-emerald-300 flex items-center gap-1.5">
                    <CheckCircle2 className="w-4 h-4 shrink-0" />
                    <span>{statusMsg}</span>
                  </p>
                )}
                {!errMsg && !statusMsg && (
                  <p className="text-slate-400">
                    Değişiklikler canlı akışa anında yansır; kayıtlı video metriklerini güncellemek için &quot;Kaydet &amp; Yeniden Analiz Et&quot; kullanın.
                  </p>
                )}
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <Button
                  type="button"
                  variant="secondary"
                  data-testid="btn-save-settings"
                  disabled={busy}
                  onClick={persistSettings}
                >
                  <Save className="w-3.5 h-3.5" />
                  {saving ? "Kaydediliyor..." : "Ayarları Kaydet"}
                </Button>
                <Button
                  type="button"
                  data-testid="btn-save-reanalyze-settings"
                  disabled={busy}
                  onClick={persistAndReanalyze}
                >
                  <RefreshCw className={`w-3.5 h-3.5 ${reanalyzing ? "animate-spin" : ""}`} />
                  {reanalyzing ? "Analiz Ediliyor..." : "Kaydet & Yeniden Analiz Et"}
                </Button>
              </div>
            </CardContent>
          </Card>
        </>
      )}
    </div>
  );
}
