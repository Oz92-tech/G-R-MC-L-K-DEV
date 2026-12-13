import { useEffect, useState } from "preact/hooks";
import { api, type AnalysisJobStatus, type AnalyticsSettings, type HealthInfo } from "../api/client";
import { JobProgressBanner } from "../components/ui/JobProgressBanner";

interface SettingsViewProps {
  cameraId: string;
  health?: HealthInfo | null;
  onSaved: () => void;
}

export function SettingsView({ cameraId, onSaved }: SettingsViewProps) {
  const [settings, setSettings] = useState<AnalyticsSettings | null>(null);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);
  const [activeJob, setActiveJob] = useState<AnalysisJobStatus | null>(null);
  const [cancelling, setCancelling] = useState(false);

  useEffect(() => {
    if (!cameraId) return;
    setMsg(null);
    api
      .getSettings(cameraId)
      .then((s) =>
        setSettings({
          ...s,
          analysis_fps: s.analysis_fps ?? 0,
          long_video_samples: s.long_video_samples ?? 3600,
          video_scan_mode: s.video_scan_mode ?? "full",
        })
      )
      .catch((e) => setMsg(e.message));
  }, [cameraId]);

  async function save(andReanalyze = false) {
    if (!settings || !cameraId) return;
    setBusy(true);
    setCancelling(false);
    setMsg(null);
    try {
      const saved = await api.saveSettings(cameraId, settings);
      setSettings(saved);
      if (andReanalyze) {
        const job = await api.startReanalyze(cameraId);
        setActiveJob(job);
        const poll = window.setInterval(async () => {
          try {
            const st = await api.getJob(job.job_id);
            setActiveJob(st);
            if (st.status !== "running") {
              window.clearInterval(poll);
              setBusy(false);
              setCancelling(false);
              if (st.status === "completed") {
                setMsg("✓ Ayarlar uygulandı ve video yeni parametrelerle yeniden analiz edildi.");
                onSaved();
              } else if (st.status === "cancelled") {
                setMsg("Yeniden analiz iptal edildi — önceki kayıt korundu.");
              } else {
                setMsg(st.error || "Yeniden analiz başarısız.");
              }
            }
          } catch {
            window.clearInterval(poll);
            setBusy(false);
          }
        }, 450);
      } else {
        setMsg("✓ Ayarlar kaydedildi ve aktif oturuma uygulandı.");
        onSaved();
        setBusy(false);
      }
    } catch (err) {
      setMsg(err instanceof Error ? err.message : "Ayarlar kaydedilemedi.");
      setBusy(false);
    }
  }

  if (!settings) {
    return (
      <div class="surface-card" style={{ padding: "24px", fontSize: "13px", color: "var(--text-muted)" }}>
        Ayarları düzenlemek için üst bardan bir kamera seçin.
      </div>
    );
  }

  return (
    <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(340px, 1fr))", gap: "16px" }}>
      {/* Left Card: Video Processing Frame Rate & Sampling Controls */}
      <div class="surface-card" style={{ padding: "18px 20px", display: "flex", flexDirection: "column", gap: "14px" }}>
        <div>
          <h3 style={{ fontSize: "15px", fontWeight: 700, color: "#111827" }}>
            Video İşleme Hızı &amp; Kare Örnekleme
          </h3>
          <p style={{ fontSize: "12px", color: "var(--text-muted)", marginTop: "3px" }}>
            Kayıtlı videolarda saniyede kaç kare işleneceğini seçin. Yüksek FPS daha hassas takip ve KVKK blur sağlar, analiz süresini biraz uzatır.
          </p>
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: "6px" }}>
          <label class="metric-label">Kısa / Orta Videolarda (&lt;= 5 dk) Saniyede İşlenecek Kare (FPS)</label>
          <select
            class="select-ctrl"
            value={settings.analysis_fps ?? 0}
            onChange={(e) =>
              setSettings({
                ...settings,
                analysis_fps: Number((e.target as HTMLSelectElement).value),
              })
            }
          >
            <option value={0}>Otomatik (Önerilen — Süreye göre 1–4 FPS)</option>
            <option value={1}>1 FPS (En Hızlı Analiz)</option>
            <option value={2}>2 FPS (Dengeli)</option>
            <option value={4}>4 FPS (Yüksek Takip &amp; KVKK Hassasiyeti)</option>
            <option value={8}>8 FPS (Çok Yüksek Akıcılık)</option>
          </select>
          <span style={{ fontSize: "11px", color: "var(--text-muted)", lineHeight: 1.4 }}>
            Örneğin 1 dakikalık market videosunda <strong>4 FPS</strong> seçildiğinde toplam 240 kare analiz edilir.
          </span>
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: "6px" }}>
          <label class="metric-label">Uzun Kayıtlarda (&gt; 2 dk, örn. 1 saat+) Tarama Modu</label>
          <select
            class="select-ctrl"
            value={settings.video_scan_mode ?? "full"}
            onChange={(e) =>
              setSettings({
                ...settings,
                video_scan_mode: (e.target as HTMLSelectElement).value as "fast" | "full" | "balanced",
              })
            }
          >
            <option value="fast">Hızlı (0.5 FPS — Her 2 sn'de 1 kare, 1 saat = 1800 kare)</option>
            <option value="full">Tam Süre (1 FPS — Önerilen, 1 saat = 3600 kare, kesintisiz 00:00→60:00)</option>
            <option value="balanced">Dengeli Yüksek Detay (1.5 FPS — 1 saat = 5400 kare)</option>
          </select>
          <span style={{ fontSize: "11px", color: "var(--text-muted)", lineHeight: 1.4 }}>
            320 kare kesme sınırı kaldırıldı: 1 saatlik video gerçek zaman damgasıyla baştan sona taranır, zaman çizgisi dakikalık özetlenir.
          </span>
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: "6px" }}>
          <label class="metric-label">Kişi Takip Referans Noktası</label>
          <select
            class="select-ctrl"
            value={settings.tracking_anchor}
            onChange={(e) =>
              setSettings({
                ...settings,
                tracking_anchor: (e.target as HTMLSelectElement).value as "head" | "body",
              })
            }
          >
            <option value="head">Baş / Üst Gövde (Önerilen — Kalabalıkta daha kararlı)</option>
            <option value="body">Tüm Gövde (Açık koridorlar için)</option>
          </select>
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
              fontWeight: 600,
            }}
          >
            {msg}
          </div>
        )}

        <div style={{ display: "flex", gap: "8px", flexWrap: "wrap", marginTop: "auto" }}>
          <button class="btn btn-outline" style={{ flex: 1 }} disabled={busy} onClick={() => save(false)}>
            Ayarları Kaydet
          </button>
          <button class="btn btn-primary" style={{ flex: 1 }} disabled={busy} onClick={() => save(true)}>
            {busy ? "İşleniyor..." : "Kaydet & Yeniden Analiz Et"}
          </button>
        </div>
      </div>

      {/* Right Card: Plain-Turkish Explained Detection, Table & Queue Thresholds */}
      <div class="surface-card" style={{ padding: "18px 20px", display: "flex", flexDirection: "column", gap: "14px" }}>
        <div>
          <h3 style={{ fontSize: "15px", fontWeight: 700, color: "#111827" }}>
            Algılama, Masa &amp; Kuyruk Eşikleri
          </h3>
          <p style={{ fontSize: "12px", color: "var(--text-muted)", marginTop: "3px" }}>
            Yapay zekâ modelinin kişi tespiti, garson servis uyarısı ve kasa kuyruğu kararlarını hangi eşiklere göre vereceğini ayarlayın.
          </p>
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: "12px" }}>
          <div style={{ padding: "10px 12px", borderRadius: "9px", background: "var(--bg-subtle)", border: "1px solid var(--border-subtle)" }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "10px" }}>
              <label class="metric-label" style={{ color: "#111827" }}>
                Algılama Güven Eşiği (0.15 – 0.90)
              </label>
              <input
                type="number"
                step="0.05"
                min="0.15"
                max="0.90"
                class="input-ctrl"
                style={{ width: "86px", height: "30px" }}
                value={settings.conf_threshold}
                onInput={(e) =>
                  setSettings({
                    ...settings,
                    conf_threshold: Number((e.target as HTMLInputElement).value),
                  })
                }
              />
            </div>
            <p style={{ fontSize: "11px", color: "var(--text-muted)", marginTop: "4px", lineHeight: 1.4 }}>
              Modelin bir kişiyi onaylaması için gereken minimum eminlik oranı. Düşük değer (<strong>0.25–0.30</strong>) uzaktaki veya oturan müşterileri daha kolay yakalar; yüksek değer (<strong>0.50+</strong>) yanlış tespitleri azaltır.
            </p>
          </div>

          <div style={{ padding: "10px 12px", borderRadius: "9px", background: "var(--bg-subtle)", border: "1px solid var(--border-subtle)" }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "10px" }}>
              <label class="metric-label" style={{ color: "#111827" }}>
                Garson Servis Bekleme Uyarısı (saniye)
              </label>
              <input
                type="number"
                min="3"
                class="input-ctrl"
                style={{ width: "86px", height: "30px" }}
                value={settings.service_wait_alert_sec}
                onInput={(e) =>
                  setSettings({
                    ...settings,
                    service_wait_alert_sec: Number((e.target as HTMLInputElement).value),
                  })
                }
              />
            </div>
            <p style={{ fontSize: "11px", color: "var(--text-muted)", marginTop: "4px", lineHeight: 1.4 }}>
              <strong>Kafe modu:</strong> Müşteri bir masaya oturduktan sonra bu süre içinde masaya servis yapılmazsa sistem <em>"Servis Bekliyor"</em> uyarısı üretir.
            </p>
          </div>

          <div style={{ padding: "10px 12px", borderRadius: "9px", background: "var(--bg-subtle)", border: "1px solid var(--border-subtle)" }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "10px" }}>
              <label class="metric-label" style={{ color: "#111827" }}>
                Kasa Kuyruk Bekleme Uyarısı (saniye)
              </label>
              <input
                type="number"
                min="3"
                class="input-ctrl"
                style={{ width: "86px", height: "30px" }}
                value={settings.queue_wait_alert_sec}
                onInput={(e) =>
                  setSettings({
                    ...settings,
                    queue_wait_alert_sec: Number((e.target as HTMLInputElement).value),
                  })
                }
              />
            </div>
            <p style={{ fontSize: "11px", color: "var(--text-muted)", marginTop: "4px", lineHeight: 1.4 }}>
              <strong>Market modu:</strong> Kasa sırasındaki ortalama bekleme süresi bu değeri aştığında sistem yüksek bekleme uyarısı kaydeder.
            </p>
          </div>

          <div style={{ padding: "10px 12px", borderRadius: "9px", background: "var(--bg-subtle)", border: "1px solid var(--border-subtle)" }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "10px" }}>
              <label class="metric-label" style={{ color: "#111827" }}>
                Kuyruk Yakınlık Mesafesi (0.35 – 2.00)
              </label>
              <input
                type="number"
                step="0.05"
                min="0.35"
                max="2.00"
                class="input-ctrl"
                style={{ width: "86px", height: "30px" }}
                value={settings.queue_distance_norm}
                onInput={(e) =>
                  setSettings({
                    ...settings,
                    queue_distance_norm: Number((e.target as HTMLInputElement).value),
                  })
                }
              />
            </div>
            <p style={{ fontSize: "11px", color: "var(--text-muted)", marginTop: "4px", lineHeight: 1.4 }}>
              İki müşterinin aynı kasa kuyruğunda sayılması için aralarındaki maksimum göreceli mesafe. Küçük değer (<strong>0.55</strong>) sadece sıkı sıraları, büyük değer (<strong>1.00+</strong>) daha geniş aralıklı sıraları kuyruk sayar.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
