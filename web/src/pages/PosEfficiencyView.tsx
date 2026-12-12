import { useEffect, useRef, useState } from "preact/hooks";
import { api, type PosSummaryReport, type SpatialSnapshot } from "../api/client";
import { DetailMetricCard } from "../components/ui/DetailMetricCard";
import { fmt2, fmtTry } from "../utils/format";

interface PosEfficiencyViewProps {
  cameraId: string;
  snapshot: SpatialSnapshot | null;
}

const SAMPLE_KAFE_CSV = `timestamp,product,category,quantity,unit_price_try,total_try,zone_id,order_id
2026-12-11 08:25:00,Filtre Kahve,Sicak Kahve,4,115.00,460.00,auto_seat_01,KF-2001
2026-12-11 08:40:00,Taze Kruvasan,Tatli & Firin,3,105.00,315.00,auto_seat_01,KF-2002
2026-12-11 09:15:00,Flat White,Sicak Kahve,5,140.00,700.00,auto_seat_01,KF-2003
2026-12-11 09:45:00,Taze Kruvasan,Tatli & Firin,4,105.00,420.00,auto_seat_01,KF-2004
2026-12-11 10:20:00,Iced Latte,Soguk Kahve,6,155.00,930.00,auto_seat_01,KF-2005
2026-12-11 10:50:00,Cookie Paketi,Tezgah Onu Atistirmalik,3,75.00,225.00,counter,KF-2006
2026-12-11 11:30:00,Iced Americano,Soguk Kahve,5,135.00,675.00,auto_seat_01,KF-2007
2026-12-11 12:15:00,Soguk Sandvic,Hizli Yiyecek,6,165.00,990.00,counter,KF-2008
2026-12-11 12:40:00,Iced Latte,Soguk Kahve,7,155.00,1085.00,auto_seat_01,KF-2009
2026-12-11 13:10:00,San Sebastian Cheesecake,Tatli & Firin,5,210.00,1050.00,auto_seat_01,KF-2010
2026-12-11 13:35:00,Cold Brew,Soguk Kahve,4,145.00,580.00,auto_seat_01,KF-2011
2026-12-11 14:20:00,Iced Latte,Soguk Kahve,8,155.00,1240.00,auto_seat_01,KF-2012
2026-12-11 14:55:00,Brownie,Tatli & Firin,4,150.00,600.00,auto_seat_01,KF-2013
2026-12-11 15:30:00,Iced Americano,Soguk Kahve,6,135.00,810.00,auto_seat_01,KF-2014
2026-12-11 16:05:00,San Sebastian Cheesecake,Tatli & Firin,6,210.00,1260.00,auto_seat_01,KF-2015
2026-12-11 16:40:00,Cappuccino,Sicak Kahve,5,135.00,675.00,auto_seat_01,KF-2016
2026-12-11 17:15:00,Iced Latte,Soguk Kahve,9,155.00,1395.00,auto_seat_01,KF-2017
2026-12-11 17:50:00,Cookie Paketi,Tezgah Onu Atistirmalik,5,75.00,375.00,counter,KF-2018
2026-12-11 18:20:00,Filtre Kahve,Sicak Kahve,4,115.00,460.00,auto_seat_01,KF-2019
2026-12-11 19:05:00,San Sebastian Cheesecake,Tatli & Firin,4,210.00,840.00,auto_seat_01,KF-2020
2026-12-11 19:40:00,Flat White,Sicak Kahve,3,140.00,420.00,auto_seat_01,KF-2021
2026-12-11 20:15:00,Sise Su 500ml,Tezgah Onu Atistirmalik,4,35.00,140.00,counter,KF-2022`;

const SAMPLE_MARKET_CSV = `timestamp,product,category,quantity,unit_price_try,total_try,zone_id,order_id
2026-12-11 09:10:00,Gunluk Sut 1L,Taze Gida & Sut,8,48.00,384.00,auto_aisle_01,MK-3001
2026-12-11 09:35:00,Tam Bugday Ekmek,Temel Gida,10,32.00,320.00,auto_aisle_01,MK-3002
2026-12-11 10:15:00,Organik Yumurta 10lu,Taze Gida & Sut,6,95.00,570.00,auto_aisle_01,MK-3003
2026-12-11 10:50:00,Soguk Cay 1L,Icecek & Atistirmalik,12,45.00,540.00,auto_aisle_02,MK-3004
2026-12-11 11:25:00,Maden Suyu 6li,Icecek & Atistirmalik,9,62.00,558.00,auto_aisle_02,MK-3005
2026-12-11 12:10:00,Hazir Salata Paketi,Taze Gida & Sut,7,130.00,910.00,auto_aisle_01,MK-3006
2026-12-11 12:35:00,Soguk Sandvic,Taze Gida & Sut,9,115.00,1035.00,auto_aisle_01,MK-3007
2026-12-11 12:55:00,Kasa Onu Cikolata,Kasa Onu Durtusel,14,42.00,588.00,auto_aisle_02,MK-3008
2026-12-11 13:20:00,Enerji Icecegi 250ml,Kasa Onu Durtusel,11,55.00,605.00,auto_aisle_02,MK-3009
2026-12-11 14:10:00,Protein Bar,Icecek & Atistirmalik,10,68.00,680.00,auto_aisle_02,MK-3010
2026-12-11 14:45:00,Zeytinyagi 1L,Temel Gida,3,380.00,1140.00,auto_aisle_03,MK-3011
2026-12-11 15:20:00,Cips Aile Boy,Icecek & Atistirmalik,11,58.00,638.00,auto_aisle_02,MK-3012
2026-12-11 16:05:00,Soguk Cay 1L,Icecek & Atistirmalik,14,45.00,630.00,auto_aisle_02,MK-3013
2026-12-11 16:40:00,Kasa Onu Cikolata,Kasa Onu Durtusel,16,42.00,672.00,auto_aisle_02,MK-3014
2026-12-11 17:15:00,Makarna 500g,Temel Gida,15,29.00,435.00,auto_aisle_03,MK-3015
2026-12-11 17:45:00,Gunluk Sut 1L,Taze Gida & Sut,12,48.00,576.00,auto_aisle_01,MK-3016
2026-12-11 18:10:00,Maden Suyu 6li,Icecek & Atistirmalik,13,62.00,806.00,auto_aisle_02,MK-3017
2026-12-11 18:40:00,Kasa Onu Sakiz,Kasa Onu Durtusel,18,28.00,504.00,auto_aisle_02,MK-3018
2026-12-11 19:15:00,Cips Aile Boy,Icecek & Atistirmalik,12,58.00,696.00,auto_aisle_02,MK-3019
2026-12-11 19:50:00,Hazir Salata Paketi,Taze Gida & Sut,6,130.00,780.00,auto_aisle_01,MK-3020`;

export function PosEfficiencyView({ cameraId, snapshot }: PosEfficiencyViewProps) {
  const [summary, setSummary] = useState<PosSummaryReport | null>(null);
  const [demoMode, setDemoMode] = useState(false);
  const [file, setFile] = useState<File | null>(null);
  const [msg, setMsg] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const csvInputRef = useRef<HTMLInputElement | null>(null);

  const isCafe = (snapshot?.profile ?? "cafe") === "cafe";

  async function refresh() {
    try {
      const s = await api.posSummary(cameraId || undefined, demoMode);
      setSummary(s);
    } catch (err) {
      setMsg(err instanceof Error ? err.message : "POS verisi alınamadı.");
    }
  }

  useEffect(() => {
    refresh();
  }, [cameraId, demoMode]);

  async function ingestFile(targetFile: File) {
    setBusy(true);
    setMsg(null);
    try {
      const res = await api.uploadPosCsv(targetFile, cameraId || undefined);
      setMsg(
        `✓ ${res.filename} yüklendi: ${res.rows_ingested} satış satırı, ${fmtTry(res.total_revenue_try)} gerçek ciro SQLite veritabanına işlendi.`
      );
      setFile(null);
      await refresh();
    } catch (err) {
      setMsg(err instanceof Error ? err.message : "CSV yükleme hatası.");
    } finally {
      setBusy(false);
    }
  }

  async function handleUpload(e: Event) {
    e.preventDefault();
    if (!file) return;
    await ingestFile(file);
  }

  async function loadSampleCsv(kind: "cafe" | "market") {
    const content = kind === "cafe" ? SAMPLE_KAFE_CSV : SAMPLE_MARKET_CSV;
    const fname = kind === "cafe" ? "sample_pos_kafe.csv" : "sample_pos_market.csv";
    const sampleFile = new File([content], fname, { type: "text/csv" });
    await ingestFile(sampleFile);
  }

  function downloadSampleCsv(kind: "cafe" | "market") {
    const content = kind === "cafe" ? SAMPLE_KAFE_CSV : SAMPLE_MARKET_CSV;
    const fname = kind === "cafe" ? "sample_pos_kafe.csv" : "sample_pos_market.csv";
    const blob = new Blob([content], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = fname;
    a.click();
    URL.revokeObjectURL(url);
  }

  // Generate dynamic strategic merchandising & placement recommendations from POS + Camera data
  const topProd = summary?.top_products?.[0];
  const secondProd = summary?.top_products?.[1];
  const topCat = summary?.category_breakdown?.[0];
  const lowCat =
    summary && summary.category_breakdown.length > 1
      ? summary.category_breakdown[summary.category_breakdown.length - 1]
      : null;
  const peakHour =
    summary && summary.hourly_sales.length > 0
      ? [...summary.hourly_sales].sort((a, b) => b.revenue_try - a.revenue_try)[0]
      : null;
  const hottestZone =
    snapshot?.hottest_region && snapshot.hottest_region !== "—"
      ? snapshot.hottest_region
      : isCafe
      ? "Ana Oturma Alanı"
      : "Ana Koridor";

  const recommendations =
    summary && summary.total_orders > 0
      ? [
          {
            badge: "Yıldız Ürün & Konum",
            tone: "emerald" as const,
            title: topProd
              ? `${topProd.product} (${fmt2(topProd.units)} adet · ${fmtTry(topProd.revenue_try)})`
              : "En Çok Satan Ürün",
            detail: isCafe
              ? `En yüksek ciroyu getiren ürün ${topProd?.product || "—"}. Sipariş tezgahının göz hizasına ve "${hottestZone}" bölgesindeki masa üstü QR menü ekranının ilk sırasına sabitlenmeli; yanında ${secondProd?.product || "tatlı"} ile ikili menü sunulmalı.`
              : `En çok satan ürün ${topProd?.product || "—"}. Kamera yoğunluğunun en yüksek olduğu "${hottestZone}" koridorunda göz hizası (120–150 cm) rafına ve koridor başı (end-cap) standına yerleştirilerek sepet dönüşümü artırılmalı.`,
          },
          {
            badge: "Çapraz Satış & Dürtüsel Raf",
            tone: "indigo" as const,
            title: isCafe
              ? "Tezgah Önü & Kuyruk Bekleme Alanı Değerlendirmesi"
              : "Kasa Kuyruğu Dürtüsel Satış Yerleşimi",
            detail: isCafe
              ? `Müşteriler sipariş verirken ortalama bekleme süresinde tezgah önündeki yüksek marjlı atıştırmalıklara (Cookie, Kruvasan) yönlendirilebilir; "${topCat?.category || "Ana"}" kategorisi %${fmt2(topCat?.share_pct ?? 0)} pay ile lokomotif konumda.`
              : `Kasa bekleme koridoruna düşük fiyatlı yüksek marjlı ürünler (çikolata, sakız, enerji içeceği) yerleştirilerek kuyruk bekleme süresi ek ciroya dönüştürülmeli; ortalama sepet (${fmtTry(summary.avg_basket_try)}) %12–18 artırılabilir.`,
          },
          {
            badge: "Büyüme Fırsatı",
            tone: "amber" as const,
            title: lowCat
              ? `Düşük Paylı Kategori: ${lowCat.category} (%${fmt2(lowCat.share_pct)})`
              : "Kategori Dengeleme Fırsatı",
            detail: lowCat
              ? `"${lowCat.category}" kategorisi toplam cironun yalnızca %${fmt2(lowCat.share_pct)} kadarını oluşturuyor. Bu ürünleri düşük trafikli raflardan alıp "${hottestZone}" girişine yakın çapraz satış standına taşıyarak görünürlük artırılmalı.`
              : "Tüm kategoriler dengeli dağılıyor.",
          },
          {
            badge: "Vardiya & Kampanya Zamanı",
            tone: "indigo" as const,
            title: peakHour
              ? `Zirve Satış Saati: ${peakHour.hour} (${fmtTry(peakHour.revenue_try)})`
              : "Vardiya Planlama",
            detail: peakHour
              ? `En yüksek satış ${peakHour.hour} diliminde (${fmt2(peakHour.units)} ürün). Bu saatte en az ${fmt2(peakHour.recommended_staff)} personel görevlendirilmeli; sakin saatlerde ise "Mutlu Saat / İkili Menü" kampanyası ile masa/koridor doluluğu dengelenmeli.`
              : "Saatlik dağılım verisi bekleniyor.",
          },
        ]
      : [];

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "18px" }}>
      {/* 1. Clean POS CSV Upload & 1-Click Sample Loader Card */}
      <div class="surface-card" style={{ padding: "18px 20px", display: "flex", flexDirection: "column", gap: "14px" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "10px" }}>
          <div>
            <h3 style={{ fontSize: "15px", fontWeight: 700, color: "#111827" }}>
              POS Satış CSV Yükleme &amp; Hazır Sunum Veri Setleri
            </h3>
            <p style={{ fontSize: "12.5px", color: "var(--text-muted)", marginTop: "2px" }}>
              Kendi kasa <code>.csv</code> dosyanızı yükleyebilir veya sunum için hazırlanan gerçekçi <strong>Kafe / Market POS</strong> veri setlerini tek tıkla içeri aktarabilirsiniz.
            </p>
          </div>
          <span
            class={`status-pill ${
              summary?.source === "csv"
                ? "emerald"
                : summary?.source === "demo"
                ? "amber"
                : "indigo"
            }`}
          >
            Kaynak:{" "}
            {summary?.source === "csv"
              ? "Gerçek POS CSV (SQLite)"
              : summary?.source === "demo"
              ? "Örnek Projeksiyon"
              : "Yüklenmedi (Sıfır Sahte Veri)"}
          </span>
        </div>

        {/* Styled File Picker + Quick Sample Buttons */}
        <form onSubmit={handleUpload} style={{ display: "flex", gap: "10px", alignItems: "center", flexWrap: "wrap" }}>
          <input
            ref={csvInputRef}
            type="file"
            accept=".csv"
            onChange={(e) => setFile((e.target as HTMLInputElement).files?.[0] || null)}
            style={{ display: "none" }}
          />
          <button
            type="button"
            class="btn btn-sm btn-outline"
            onClick={() => csvInputRef.current?.click()}
          >
            📄 {file ? file.name : "Bilgisayardan CSV Seç"}
          </button>
          <button type="submit" class="btn btn-sm btn-primary" disabled={busy || !file}>
            {busy ? "İşleniyor..." : "Seçili CSV'yi Yükle"}
          </button>

          <div style={{ width: "1px", height: "22px", background: "var(--border-subtle)", margin: "0 2px" }} />

          <button
            type="button"
            class="btn btn-sm btn-outline"
            disabled={busy}
            onClick={() => loadSampleCsv(isCafe ? "cafe" : "market")}
          >
            ⚡ {isCafe ? "Örnek Kafe POS Yükle" : "Örnek Market POS Yükle"}
          </button>
          <button
            type="button"
            class="btn btn-sm btn-outline"
            onClick={() => downloadSampleCsv(isCafe ? "cafe" : "market")}
          >
            ↓ {isCafe ? "Kafe CSV İndir" : "Market CSV İndir"}
          </button>
        </form>

        {msg && (
          <div
            style={{
              fontSize: "12px",
              fontWeight: 600,
              color: "var(--emerald-text)",
              background: "var(--emerald-bg)",
              padding: "8px 12px",
              borderRadius: "8px",
            }}
          >
            {msg}
          </div>
        )}
      </div>

      {/* 2. KPI Summary Row */}
      {summary && (
        <>
          <div class="kpi-well">
            <div class="surface-card" style={{ padding: "14px 16px" }}>
              <div class="metric-label">Toplam Sipariş</div>
              <div class="tabular-nums" style={{ fontSize: "24px", fontWeight: 700, marginTop: "4px" }}>
                {fmt2(summary.total_orders)}
              </div>
            </div>
            <div class="surface-card" style={{ padding: "14px 16px" }}>
              <div class="metric-label">Satılan Ürün Adedi</div>
              <div class="tabular-nums" style={{ fontSize: "24px", fontWeight: 700, marginTop: "4px" }}>
                {fmt2(summary.total_units)}
              </div>
            </div>
            <div class="surface-card" style={{ padding: "14px 16px" }}>
              <div class="metric-label">Toplam Gerçek Ciro</div>
              <div class="tabular-nums" style={{ fontSize: "24px", fontWeight: 700, color: "var(--emerald-text)", marginTop: "4px" }}>
                {fmtTry(summary.total_revenue_try)}
              </div>
            </div>
            <div class="surface-card" style={{ padding: "14px 16px" }}>
              <div class="metric-label">Ortalama Sepet</div>
              <div class="tabular-nums" style={{ fontSize: "24px", fontWeight: 700, marginTop: "4px" }}>
                {fmtTry(summary.avg_basket_try)}
              </div>
            </div>
          </div>

          {/* 3. Strategic Product & Location Placement Advisor */}
          {recommendations.length > 0 && (
            <div class="surface-card" style={{ padding: "18px 20px", display: "flex", flexDirection: "column", gap: "12px" }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "8px" }}>
                <div>
                  <div style={{ fontWeight: 700, fontSize: "14.5px", color: "#111827" }}>
                    🎯 Stratejik Ürün, Raf &amp; Lokasyon Önerileri (Kamera + POS Füzyonu)
                  </div>
                  <div style={{ fontSize: "12px", color: "var(--text-muted)", marginTop: "2px" }}>
                    Aktif kamera ({snapshot?.camera_name || "—"}) yoğunluk bölgeleri ile POS satış dağılımı birleştirilerek üretilmiştir.
                  </div>
                </div>
                <span class="status-pill emerald">
                  En Yoğun Bölge: {hottestZone}
                </span>
              </div>

              <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))", gap: "12px" }}>
                {recommendations.map((rec, i) => (
                  <div
                    key={i}
                    style={{
                      padding: "13px 15px",
                      borderRadius: "10px",
                      background: "var(--bg-subtle)",
                      border: "1px solid var(--border-subtle)",
                      display: "flex",
                      flexDirection: "column",
                      gap: "6px",
                    }}
                  >
                    <span class={`status-pill ${rec.tone}`} style={{ alignSelf: "flex-start" }}>
                      {rec.badge}
                    </span>
                    <div style={{ fontWeight: 700, fontSize: "13px", color: "#111827" }}>
                      {rec.title}
                    </div>
                    <p style={{ fontSize: "12px", color: "var(--text-secondary)", lineHeight: 1.48 }}>
                      {rec.detail}
                    </p>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* 4. Top Products Ranking */}
          {summary.top_products.length > 0 && (
            <div class="surface-card" style={{ padding: "16px 18px", display: "flex", flexDirection: "column", gap: "10px" }}>
              <div style={{ fontWeight: 700, fontSize: "14px", color: "#111827" }}>
                En Çok Satan Ürünler &amp; Önerilen Konum
              </div>
              <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: "10px" }}>
                {summary.top_products.slice(0, 6).map((p, idx) => (
                  <div
                    key={p.product}
                    style={{
                      padding: "11px 13px",
                      borderRadius: "10px",
                      background: "var(--bg-subtle)",
                      border: "1px solid var(--border-subtle)",
                      display: "flex",
                      flexDirection: "column",
                      gap: "4px",
                    }}
                  >
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                      <span style={{ fontWeight: 700, fontSize: "12.5px" }}>
                        #{idx + 1} {p.product}
                      </span>
                      <span class="status-pill emerald">{fmtTry(p.revenue_try)}</span>
                    </div>
                    <div style={{ fontSize: "11.5px", color: "var(--text-muted)" }}>
                      {p.category} · <strong>{fmt2(p.units)} adet</strong>
                    </div>
                    <div style={{ fontSize: "11px", color: "var(--accent-indigo)", fontWeight: 600, marginTop: "2px" }}>
                      Öneri:{" "}
                      {idx < 2
                        ? `${hottestZone} / Göz Hizası`
                        : idx < 4
                        ? isCafe
                          ? "Tezgah Önü / QR Menü Öne Çıkar"
                          : "Kasa Kuyruğu / Koridor Başı"
                        : "Çapraz Satış İkili Menü"}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* 5. Category Breakdown Cards */}
          <div class="card-grid-3">
            {summary.category_breakdown.map((c) => (
              <DetailMetricCard
                key={c.category}
                icon="📊"
                title={c.category}
                subtitle="POS Kategori Dönüşümü"
                code={`PAY: %${fmt2(c.share_pct)}`}
                badgeText={`%${fmt2(c.share_pct)} Ciro Payı`}
                badgeTone="emerald"
                tags={[`${fmt2(c.orders)} Sipariş`, `${fmt2(c.units)} Adet`]}
                progressLabel="Ciro Payı"
                progressPct={c.share_pct}
                progressRight={`%${fmt2(c.share_pct)}`}
                metrics={[
                  { label: "Sipariş", value: fmt2(c.orders) },
                  { label: "Adet", value: fmt2(c.units) },
                  { label: "Ciro", value: fmtTry(c.revenue_try) },
                ]}
              />
            ))}
          </div>
        </>
      )}
    </div>
  );
}
