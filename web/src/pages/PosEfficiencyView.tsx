import { useEffect, useRef, useState } from "preact/hooks";
import { api, type PosSummaryReport, type SpatialSnapshot } from "../api/client";
import { fmt2, fmtTry } from "../utils/format";

interface PosEfficiencyViewProps {
  cameraId: string;
  snapshot: SpatialSnapshot | null;
}

const CHART_PALETTE = ["#4B5882", "#10B981", "#0EA5E9", "#F59E0B", "#8B5CF6", "#EC4899"];

/** Executive POS Revenue, Category Share Donut, Hourly Bar & Product Ratio Console. */
export function PosEfficiencyView({ cameraId, snapshot }: PosEfficiencyViewProps) {
  const [summary, setSummary] = useState<PosSummaryReport | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [msg, setMsg] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const csvInputRef = useRef<HTMLInputElement | null>(null);

  const isCafe = (snapshot?.profile ?? "cafe") === "cafe";

  async function refresh() {
    try {
      const s = await api.posSummary(cameraId || undefined, false);
      setSummary(s);
    } catch (err) {
      setMsg(err instanceof Error ? err.message : "POS verisi alınamadı.");
    }
  }

  useEffect(() => {
    refresh();
  }, [cameraId]);

  async function handleUpload(e: Event) {
    e.preventDefault();
    if (!file) return;
    setBusy(true);
    setMsg(null);
    try {
      const res = await api.uploadPosCsv(file, cameraId || undefined);
      setMsg(
        `✓ ${res.filename} yüklendi: ${res.rows_ingested} satış satırı, ${fmtTry(res.total_revenue_try)} ciro işlendi.`
      );
      setFile(null);
      await refresh();
    } catch (err) {
      setMsg(err instanceof Error ? err.message : "CSV yükleme hatası.");
    } finally {
      setBusy(false);
    }
  }

  const hasData = Boolean(summary && summary.total_orders > 0);
  const totalRev = Math.max(1, summary?.total_revenue_try ?? 0);
  const totalUnits = Math.max(1, summary?.total_units ?? 0);

  // Donut Chart arcs (SVG stroke-dasharray on r=52 circle, circumference = 326.73)
  const R = 52;
  const CIRC = 2 * Math.PI * R;
  let runningOffset = 0;
  const donutSegments = (summary?.category_breakdown || []).map((cat, idx) => {
    const pct = Math.max(0, Math.min(100, cat.share_pct));
    const dash = (pct / 100) * CIRC;
    const seg = {
      ...cat,
      color: CHART_PALETTE[idx % CHART_PALETTE.length],
      dash,
      offset: runningOffset,
    };
    runningOffset += dash;
    return seg;
  });

  // Hourly Bar Chart geometry
  const hourly = summary?.hourly_sales || [];
  const maxHourRev = Math.max(1, ...hourly.map((h) => h.revenue_try));
  const topProducts = summary?.top_products || [];
  const maxProdRev = Math.max(1, ...topProducts.map((p) => p.revenue_try));

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "18px" }}>
      {/* 1. Clean Top Upload & Context Strip */}
      <div
        class="surface-card"
        style={{
          padding: "16px 20px",
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          flexWrap: "wrap",
          gap: "12px",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: "10px", flexWrap: "wrap" }}>
          <span class="status-pill indigo">{isCafe ? "Kafe POS" : "Market POS"}</span>
          <span style={{ fontWeight: 700, fontSize: "14px", color: "#111827" }}>
            {snapshot?.camera_name || "Aktif Kamera"}
          </span>
          <span class={`status-pill ${summary?.source === "csv" ? "emerald" : "indigo"}`}>
            {summary?.source === "csv" ? "CSV Yüklü (SQLite)" : "Veri Bekleniyor"}
          </span>
        </div>

        <form onSubmit={handleUpload} style={{ display: "flex", gap: "8px", alignItems: "center", flexWrap: "wrap" }}>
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
            {file ? file.name : "POS CSV Dosyası Seç"}
          </button>
          <button type="submit" class="btn btn-sm btn-primary" disabled={busy || !file}>
            {busy ? "Yükleniyor..." : "CSV Yükle"}
          </button>
        </form>
      </div>

      {msg && (
        <div
          style={{
            padding: "9px 14px",
            borderRadius: "9px",
            background: "var(--emerald-bg)",
            color: "var(--emerald-text)",
            fontSize: "12px",
            fontWeight: 600,
          }}
        >
          {msg}
        </div>
      )}

      {/* 2. 4-Column Executive KPI Well */}
      {summary && (
        <div class="kpi-well">
          <div class="surface-card" style={{ padding: "14px 16px" }}>
            <div class="metric-label">Toplam Ciro</div>
            <div class="tabular-nums" style={{ fontSize: "23px", fontWeight: 700, color: "var(--emerald-text)", marginTop: "4px" }}>
              {fmtTry(summary.total_revenue_try)}
            </div>
            <div style={{ fontSize: "11px", color: "var(--text-muted)", marginTop: "2px" }}>
              {fmt2(summary.active_hours)} aktif saat dilimi
            </div>
          </div>
          <div class="surface-card" style={{ padding: "14px 16px" }}>
            <div class="metric-label">Toplam Sipariş</div>
            <div class="tabular-nums" style={{ fontSize: "23px", fontWeight: 700, marginTop: "4px" }}>
              {fmt2(summary.total_orders)}
            </div>
            <div style={{ fontSize: "11px", color: "var(--text-muted)", marginTop: "2px" }}>
              Fatura / fiş adedi
            </div>
          </div>
          <div class="surface-card" style={{ padding: "14px 16px" }}>
            <div class="metric-label">Satılan Ürün Adedi</div>
            <div class="tabular-nums" style={{ fontSize: "23px", fontWeight: 700, marginTop: "4px" }}>
              {fmt2(summary.total_units)}
            </div>
            <div style={{ fontSize: "11px", color: "var(--text-muted)", marginTop: "2px" }}>
              {fmt2(topProducts.length)} farklı ürün çeşidi
            </div>
          </div>
          <div class="surface-card" style={{ padding: "14px 16px" }}>
            <div class="metric-label">Ortalama Sepet</div>
            <div class="tabular-nums" style={{ fontSize: "23px", fontWeight: 700, color: "#4B5882", marginTop: "4px" }}>
              {fmtTry(summary.avg_basket_try)}
            </div>
            <div style={{ fontSize: "11px", color: "var(--text-muted)", marginTop: "2px" }}>
              Sipariş başı ortalama tutar
            </div>
          </div>
        </div>
      )}

      {!hasData ? (
        <div
          class="surface-card"
          style={{
            padding: "36px 24px",
            textAlign: "center",
            display: "flex",
            flexDirection: "column",
            alignItems: "center",
            gap: "10px",
          }}
        >
          <div style={{ fontWeight: 700, fontSize: "15px", color: "#111827" }}>
            Bu kamera için henüz POS CSV verisi yüklenmedi
          </div>
          <p style={{ fontSize: "12.5px", color: "var(--text-muted)", maxWidth: "520px" }}>
            Sağ üstteki <strong>POS CSV Dosyası Seç</strong> butonundan <code>pos_csvs/</code> klasöründeki Kafe veya Market CSV dosyalarını yüklediğinizde saatlik ciro, kategori payı ve ürün satış oranları otomatik grafikleştirilir.
          </p>
        </div>
      ) : (
        <>
          {/* 3. 7 / 5 Bento Charts: Hourly Revenue Bar Chart | Category Revenue Share Donut */}
          <div class="bento-split">
            {/* Left (7 cols): Hourly Revenue Distribution SVG Bar Chart */}
            <div class="surface-card" style={{ padding: "18px 20px", display: "flex", flexDirection: "column", gap: "12px" }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <div>
                  <div style={{ fontWeight: 700, fontSize: "14px", color: "#111827" }}>
                    Saatlik Ciro Dağılımı (₺)
                  </div>
                  <div style={{ fontSize: "11.5px", color: "var(--text-muted)", marginTop: "2px" }}>
                    Saat dilimlerine göre toplam satış tutarı ve adet dağılımı
                  </div>
                </div>
                <span class="tag-chip mono-code">Maks: {fmtTry(maxHourRev)}</span>
              </div>

              <div
                style={{
                  background: "#FAFBFD",
                  border: "1px solid var(--border-subtle)",
                  borderRadius: "10px",
                  padding: "14px 12px 10px",
                }}
              >
                <div
                  style={{
                    display: "flex",
                    alignItems: "flex-end",
                    gap: "8px",
                    height: "156px",
                    paddingBottom: "4px",
                  }}
                >
                  {hourly.map((h) => {
                    const pct = Math.max(6, (h.revenue_try / maxHourRev) * 100);
                    const isPeak = h.revenue_try === maxHourRev;
                    return (
                      <div
                        key={h.hour}
                        style={{
                          flex: 1,
                          display: "flex",
                          flexDirection: "column",
                          alignItems: "center",
                          gap: "5px",
                          height: "100%",
                          justifyContent: "flex-end",
                          minWidth: 0,
                        }}
                        title={`${h.hour}: ${fmtTry(h.revenue_try)} · ${fmt2(h.units)} adet`}
                      >
                        <span
                          class="mono-code"
                          style={{
                            fontSize: "9.5px",
                            fontWeight: 600,
                            color: isPeak ? "#4B5882" : "var(--text-faint)",
                            whiteSpace: "nowrap",
                          }}
                        >
                          {fmt2(h.revenue_try / 1000)}k
                        </span>
                        <div
                          style={{
                            width: "100%",
                            maxWidth: "34px",
                            height: `${pct}%`,
                            borderRadius: "6px 6px 2px 2px",
                            background: isPeak
                              ? "linear-gradient(180deg, #4B5882 0%, #6474A8 100%)"
                              : "linear-gradient(180deg, #CBD5E1 0%, #E2E8F0 100%)",
                            transition: "height 0.25s ease",
                          }}
                        />
                        <span
                          class="mono-code"
                          style={{
                            fontSize: "9.5px",
                            color: "var(--text-muted)",
                            whiteSpace: "nowrap",
                          }}
                        >
                          {h.hour.slice(0, 2)}
                        </span>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>

            {/* Right (5 cols): Category Revenue Share SVG Donut Chart */}
            <div class="surface-card" style={{ padding: "18px 20px", display: "flex", flexDirection: "column", gap: "12px" }}>
              <div>
                <div style={{ fontWeight: 700, fontSize: "14px", color: "#111827" }}>
                  Kategori Ciro Oranları
                </div>
                <div style={{ fontSize: "11.5px", color: "var(--text-muted)", marginTop: "2px" }}>
                  Toplam ciro içindeki kategori payı dağılımı
                </div>
              </div>

              <div style={{ display: "flex", alignItems: "center", gap: "18px", flexWrap: "wrap" }}>
                <div style={{ position: "relative", width: "136px", height: "136px", flexShrink: 0 }}>
                  <svg viewBox="0 0 136 136" style={{ width: "136px", height: "136px", transform: "rotate(-90deg)" }}>
                    <circle cx="68" cy="68" r={R} fill="none" stroke="#F1F5F9" stroke-width="18" />
                    {donutSegments.map((seg) => (
                      <circle
                        key={seg.category}
                        cx="68"
                        cy="68"
                        r={R}
                        fill="none"
                        stroke={seg.color}
                        stroke-width="18"
                        stroke-dasharray={`${seg.dash} ${CIRC - seg.dash}`}
                        stroke-dashoffset={-seg.offset}
                      />
                    ))}
                  </svg>
                  <div
                    style={{
                      position: "absolute",
                      inset: 0,
                      display: "flex",
                      flexDirection: "column",
                      alignItems: "center",
                      justifyContent: "center",
                      pointerEvents: "none",
                    }}
                  >
                    <span style={{ fontSize: "9.5px", color: "var(--text-muted)", fontWeight: 600 }}>TOPLAM</span>
                    <span class="tabular-nums" style={{ fontSize: "13px", fontWeight: 700, color: "#111827" }}>
                      {fmtTry(summary?.total_revenue_try)}
                    </span>
                  </div>
                </div>

                <div style={{ flex: 1, minWidth: "150px", display: "flex", flexDirection: "column", gap: "8px" }}>
                  {donutSegments.map((seg) => (
                    <div
                      key={seg.category}
                      style={{
                        display: "flex",
                        alignItems: "center",
                        justifyContent: "space-between",
                        gap: "8px",
                        fontSize: "12px",
                      }}
                    >
                      <div style={{ display: "flex", alignItems: "center", gap: "7px", minWidth: 0 }}>
                        <span
                          style={{
                            width: "9px",
                            height: "9px",
                            borderRadius: "3px",
                            background: seg.color,
                            flexShrink: 0,
                          }}
                        />
                        <span style={{ fontWeight: 600, color: "#111827", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                          {seg.category}
                        </span>
                      </div>
                      <span class="mono-code" style={{ fontWeight: 700, color: "var(--text-secondary)", flexShrink: 0 }}>
                        %{fmt2(seg.share_pct)}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>

          {/* 4. Product Sales & Revenue Ratio Horizontal Bar Breakdown */}
          <div class="surface-card" style={{ padding: "18px 20px", display: "flex", flexDirection: "column", gap: "12px" }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "8px" }}>
              <div>
                <div style={{ fontWeight: 700, fontSize: "14px", color: "#111827" }}>
                  Ürün Bazlı Satış &amp; Ciro Oranları
                </div>
                <div style={{ fontSize: "11.5px", color: "var(--text-muted)", marginTop: "2px" }}>
                  Her ürünün toplam ciro ve toplam satılan adet içindeki yüzdesel payı
                </div>
              </div>
              <span class="tag-chip">{topProducts.length} ürün</span>
            </div>

            <div style={{ display: "flex", flexDirection: "column", gap: "10px" }}>
              {topProducts.slice(0, 8).map((p, idx) => {
                const revShare = (p.revenue_try / totalRev) * 100;
                const unitShare = (p.units / totalUnits) * 100;
                const barWidth = Math.max(4, (p.revenue_try / maxProdRev) * 100);
                const color = CHART_PALETTE[idx % CHART_PALETTE.length];
                return (
                  <div key={p.product} style={{ display: "flex", flexDirection: "column", gap: "5px" }}>
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "10px", flexWrap: "wrap" }}>
                      <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
                        <span class="mono-code" style={{ fontSize: "11px", fontWeight: 700, color: "var(--text-faint)", width: "20px" }}>
                          #{idx + 1}
                        </span>
                        <span style={{ fontWeight: 700, fontSize: "13px", color: "#111827" }}>{p.product}</span>
                        <span class="tag-chip">{p.category}</span>
                      </div>
                      <div style={{ display: "flex", alignItems: "center", gap: "12px", fontSize: "12px" }}>
                        <span style={{ color: "var(--text-muted)" }}>
                          <strong>{fmt2(p.units)}</strong> adet (%{fmt2(unitShare)})
                        </span>
                        <span class="tabular-nums" style={{ fontWeight: 700, color: "#111827", minWidth: "74px", textAlign: "right" }}>
                          {fmtTry(p.revenue_try)}
                        </span>
                        <span class="status-pill indigo mono-code" style={{ minWidth: "56px", justifyContent: "center" }}>
                          %{fmt2(revShare)}
                        </span>
                      </div>
                    </div>
                    <div style={{ height: "7px", borderRadius: "999px", background: "#EEF0F5", overflow: "hidden" }}>
                      <div style={{ width: `${barWidth}%`, height: "100%", borderRadius: "999px", background: color }} />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </>
      )}
    </div>
  );
}
