"use client";

import React, { useEffect, useState } from "react";
import { FileSpreadsheet, Lightbulb, Upload } from "lucide-react";
import {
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
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import {
  fetchCombinedReport,
  fetchPosSummary,
  fetchPosUploads,
  uploadPosCsv,
  type CombinedReport,
  type PosSummary,
  type PosUploadItem,
} from "@/lib/api";

interface PosCsvPanelProps {
  cameraId: string;
  onPosUploaded?: () => void;
}

const COLORS = ["#10b981", "#38bdf8", "#8b5cf6", "#f59e0b", "#ec4899"];

export function PosCsvPanel({ cameraId, onPosUploaded }: PosCsvPanelProps) {
  const [uploads, setUploads] = useState<PosUploadItem[]>([]);
  const [summary, setSummary] = useState<PosSummary | null>(null);
  const [combined, setCombined] = useState<CombinedReport | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState(false);
  const [msg, setMsg] = useState<{ type: "ok" | "err"; text: string } | null>(null);

  async function refresh() {
    try {
      const [u, s, c] = await Promise.all([
        fetchPosUploads(),
        fetchPosSummary(cameraId),
        fetchCombinedReport(cameraId),
      ]);
      setUploads(u);
      setSummary(s);
      setCombined(c);
    } catch (err) {
      setMsg({ type: "err", text: err instanceof Error ? err.message : "POS verileri yuklenemedi." });
    }
  }

  useEffect(() => {
    refresh();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cameraId]);

  async function handleUpload(e: React.FormEvent) {
    e.preventDefault();
    if (!file) {
      setMsg({ type: "err", text: "Lutfen yuklemek icin bir .csv dosyasi secin." });
      return;
    }
    setUploading(true);
    setMsg(null);
    try {
      const res = await uploadPosCsv(file, cameraId);
      setMsg({
        type: "ok",
        text: `${res.filename} yuklendi: ${res.rows_ingested} satir, ₺${Number(
          res.total_revenue_try
        ).toLocaleString("tr-TR")} ciro veritabanina islendi.`,
      });
      setFile(null);
      await refresh();
      onPosUploaded?.();
    } catch (err) {
      setMsg({ type: "err", text: err instanceof Error ? err.message : "CSV yukleme hatasi." });
    } finally {
      setUploading(false);
    }
  }

  return (
    <div className="space-y-5" data-testid="pos-csv-panel">
      {/* Upload Form */}
      <Card>
        <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2">
          <div>
            <CardTitle className="flex items-center gap-2">
              <FileSpreadsheet className="w-4 h-4 text-emerald-400" />
              POS / Adisyon CSV Yukleme &amp; Kamera Fuzyonu
            </CardTitle>
            <CardDescription>
              Zorunlu sutunlar: <code>timestamp, product, category, quantity, unit_price_try</code> (opsiyonel:{" "}
              <code>total_try, zone_id, order_id</code>).
            </CardDescription>
          </div>
          {summary && (
            <Badge variant={summary.source === "csv" ? "emerald" : "amber"}>
              Aktif Kaynak: {summary.source === "csv" ? "Gercek POS CSV (SQLite)" : "Ornek Mock POS"}
            </Badge>
          )}
        </CardHeader>
        <CardContent>
          <form onSubmit={handleUpload} className="flex flex-wrap items-center gap-3">
            <input
              type="file"
              accept=".csv"
              data-testid="input-pos-csv"
              onChange={(e) => setFile(e.target.files?.[0] || null)}
              className="text-xs text-slate-300 file:mr-3 file:py-1.5 file:px-3 file:rounded-lg file:border-0 file:bg-emerald-500/20 file:text-emerald-300 hover:file:bg-emerald-500/30"
            />
            <Button type="submit" size="sm" data-testid="btn-upload-pos-csv" disabled={uploading}>
              <Upload className="w-3.5 h-3.5" />
              {uploading ? "Isleniyor..." : "POS CSV Yukle"}
            </Button>
          </form>
          {msg && (
            <div
              data-testid="pos-upload-msg"
              className={`mt-3 text-xs px-3 py-2 rounded-lg border ${
                msg.type === "ok"
                  ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-300"
                  : "bg-rose-500/10 border-rose-500/30 text-rose-300"
              }`}
            >
              {msg.text}
            </div>
          )}
        </CardContent>
      </Card>

      {/* KPIs */}
      {summary && (
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
          <Card>
            <CardContent className="p-4">
              <div className="text-xs text-slate-400">Toplam Siparis</div>
              <div className="text-2xl font-bold text-white mt-1">{summary.total_orders}</div>
            </CardContent>
          </Card>
          <Card>
            <CardContent className="p-4">
              <div className="text-xs text-slate-400">Satilan Urun Adedi</div>
              <div className="text-2xl font-bold text-cyan-300 mt-1">{summary.total_units}</div>
            </CardContent>
          </Card>
          <Card>
            <CardContent className="p-4">
              <div className="text-xs text-slate-400">Toplam Ciro</div>
              <div className="text-2xl font-bold text-emerald-400 mt-1">
                ₺{summary.total_revenue_try.toLocaleString("tr-TR")}
              </div>
            </CardContent>
          </Card>
          <Card>
            <CardContent className="p-4">
              <div className="text-xs text-slate-400">Ortalama Sepet</div>
              <div className="text-2xl font-bold text-violet-300 mt-1">
                ₺{summary.avg_basket_try.toLocaleString("tr-TR")}
              </div>
            </CardContent>
          </Card>
        </div>
      )}

      {/* Charts + Insights */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <Card className="lg:col-span-7">
          <CardHeader>
            <CardTitle>Kategori Bazli Ciro Dagilimi (TRY)</CardTitle>
          </CardHeader>
          <CardContent>
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={summary?.category_breakdown || []} layout="vertical">
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                  <XAxis type="number" stroke="#94a3b8" fontSize={11} />
                  <YAxis type="category" dataKey="category" stroke="#e2e8f0" fontSize={11} width={130} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0f172a",
                      borderColor: "#334155",
                      borderRadius: "10px",
                      fontSize: "12px",
                    }}
                  />
                  <Bar dataKey="revenue_try" name="Ciro (TRY)" radius={[0, 6, 6, 0]}>
                    {(summary?.category_breakdown || []).map((entry, idx) => (
                      <Cell key={entry.category} fill={COLORS[idx % COLORS.length]} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </CardContent>
        </Card>

        <Card className="lg:col-span-5">
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <Lightbulb className="w-4 h-4 text-amber-400" />
              Birlesik CV × POS Is Zekasi Onerileri
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-2.5 text-xs">
            {(combined?.insights || []).map((ins, i) => (
              <div key={i} className="p-3 rounded-xl bg-slate-950/75 border border-slate-800 text-slate-200">
                {ins}
              </div>
            ))}

            <div className="pt-2">
              <div className="text-slate-400 font-semibold mb-2">Yukleme Gecmisi ({uploads.length})</div>
              {uploads.length === 0 ? (
                <p className="text-slate-500">Henuz POS CSV dosyasi yuklenmedi.</p>
              ) : (
                <div className="space-y-1.5 max-h-40 overflow-y-auto">
                  {uploads.map((u) => (
                    <div
                      key={u.upload_id}
                      className="p-2 rounded-lg bg-slate-950/70 border border-slate-800 flex items-center justify-between"
                    >
                      <span className="text-slate-200 truncate">{u.filename}</span>
                      <span className="text-emerald-400 font-semibold shrink-0">
                        {u.rows_ingested} satir · ₺{u.total_revenue_try.toLocaleString("tr-TR")}
                      </span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </CardContent>
        </Card>
      </div>

      {combined && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
          <Card className="lg:col-span-6">
            <CardHeader>
              <CardTitle>Bolge Bazli Donusum Tablosu</CardTitle>
              <CardDescription>
                Kamera ziyaretci yogunlugu ile bolge satis adedi, ciro ve donusum orani
              </CardDescription>
            </CardHeader>
            <CardContent>
              {combined.zone_conversion.length === 0 ? (
                <p className="text-xs text-slate-400 py-4">Bolge donusum verisi bulunamadi.</p>
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full text-xs text-left border-collapse">
                    <thead>
                      <tr className="border-b border-slate-800 text-slate-400">
                        <th className="py-2 pr-3 font-medium">Bolge</th>
                        <th className="py-2 px-2 font-medium text-right">Ziyaretci</th>
                        <th className="py-2 px-2 font-medium text-right">Satilan Adet</th>
                        <th className="py-2 px-2 font-medium text-right">Ciro (₺)</th>
                        <th className="py-2 pl-2 font-medium text-right">Donusum</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/70">
                      {combined.zone_conversion.map((row) => {
                        const unitsSold = row.pos_units_sold ?? row.estimated_units_sold;
                        const revenueTry = row.pos_revenue_try ?? row.estimated_revenue_try;
                        return (
                          <tr key={row.zone_id} className="text-slate-200">
                            <td className="py-2.5 pr-3">
                              <div className="font-semibold text-white">{row.zone_name}</div>
                              <div className="text-[11px] text-slate-400">{row.category}</div>
                            </td>
                            <td className="py-2.5 px-2 text-right font-medium">{row.cv_visitors}</td>
                            <td className="py-2.5 px-2 text-right text-cyan-300 font-semibold">
                              {unitsSold}
                            </td>
                            <td className="py-2.5 px-2 text-right text-emerald-400 font-semibold">
                              ₺{revenueTry.toLocaleString("tr-TR")}
                            </td>
                            <td className="py-2.5 pl-2 text-right">
                              <Badge variant="secondary">%{row.conversion_rate_pct}</Badge>
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              )}
            </CardContent>
          </Card>

          <Card className="lg:col-span-6">
            <CardHeader>
              <CardTitle>Saatlik Ziyaretci × POS Siparis Fuzyonu</CardTitle>
              <CardDescription>
                Saat dilimine gore kamera trafigi, siparis adedi ve ciro ozeti
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              {combined.hourly_fusion.length === 0 ? (
                <p className="text-xs text-slate-400 py-4">Saatlik fuzyon verisi bulunamadi.</p>
              ) : (
                <>
                  <div className="h-48 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={combined.hourly_fusion}>
                        <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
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
                  <div className="max-h-44 overflow-y-auto overflow-x-auto">
                    <table className="w-full text-xs text-left border-collapse">
                      <thead>
                        <tr className="border-b border-slate-800 text-slate-400">
                          <th className="py-1.5 pr-2 font-medium">Saat</th>
                          <th className="py-1.5 px-2 font-medium text-right">Ziyaretci</th>
                          <th className="py-1.5 px-2 font-medium text-right">Siparis</th>
                          <th className="py-1.5 pl-2 font-medium text-right">Ciro (₺)</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/70">
                        {combined.hourly_fusion.map((slot) => (
                          <tr key={slot.hour} className="text-slate-200">
                            <td className="py-1.5 pr-2 font-medium text-white">{slot.hour}</td>
                            <td className="py-1.5 px-2 text-right">{slot.visitors}</td>
                            <td className="py-1.5 px-2 text-right text-cyan-300 font-semibold">
                              {slot.orders}
                            </td>
                            <td className="py-1.5 pl-2 text-right text-emerald-400 font-semibold">
                              ₺{slot.revenue_try.toLocaleString("tr-TR")}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </>
              )}
            </CardContent>
          </Card>
        </div>
      )}
    </div>
  );
}
