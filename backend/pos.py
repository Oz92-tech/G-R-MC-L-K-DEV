"""POS CSV parsing, objective sales aggregation, and EOD CSV export for Retail Vision AI v3."""

from __future__ import annotations

import csv
import io
import re
from collections import defaultdict
from typing import Any


def _extract_hour(ts: str) -> str:
    m = re.search(r"(\d{1,2}):\d{2}", ts or "")
    if m:
        hh = int(m.group(1)) % 24
        return f"{hh:02d}:00"
    return "12:00"


def _pick(row: dict[str, str], keys: tuple[str, ...], default: str = "") -> str:
    for k in keys:
        if k in row and str(row[k]).strip() != "":
            return str(row[k]).strip()
    return default


def parse_pos_csv(raw_bytes: bytes) -> list[dict[str, Any]]:
    text = raw_bytes.decode("utf-8-sig", errors="replace")
    sample = text[:2048]
    delim = ";" if sample.count(";") > sample.count(",") else ","
    reader = csv.DictReader(io.StringIO(text), delimiter=delim)
    out: list[dict[str, Any]] = []
    for raw_row in reader:
        row = {(k or "").strip().lower(): (v or "").strip() for k, v in raw_row.items() if k}
        product = _pick(row, ("product", "product_name", "urun", "urun_adi", "item", "name"))
        if not product:
            continue
        category = _pick(row, ("category", "kategori", "group", "bolum"), "Genel")
        ts = _pick(row, ("timestamp", "tx_timestamp", "date", "tarih", "saat", "time"), "12:00")
        qty_s = _pick(row, ("quantity", "qty", "adet", "miktar", "units"), "1").replace(",", ".")
        price_s = _pick(row, ("unit_price_try", "unit_price", "price", "birim_fiyat", "fiyat"), "0").replace(",", ".")
        total_s = _pick(row, ("total_try", "total", "tutar", "toplam", "revenue"), "").replace(",", ".")
        try:
            qty = max(1, int(round(float(qty_s))))
        except ValueError:
            qty = 1
        try:
            unit_price = max(0.0, float(price_s))
        except ValueError:
            unit_price = 0.0
        try:
            total = float(total_s) if total_s else round(qty * unit_price, 2)
        except ValueError:
            total = round(qty * unit_price, 2)
        if unit_price <= 0.0 and total > 0.0:
            unit_price = round(total / qty, 2)
        out.append(
            {
                "tx_timestamp": ts,
                "hour_label": _extract_hour(ts),
                "product_name": product,
                "category": category,
                "quantity": qty,
                "unit_price_try": round(unit_price, 2),
                "total_try": round(total, 2),
            }
        )
    if not out:
        raise ValueError("Gecerli POS satiri bulunamadi.")
    return out


def summarize_pos(
    txs: list[dict[str, Any]],
    unique_visitors: int = 0,
    demo_mode: bool = False,
) -> dict[str, Any]:
    if not txs:
        return {
            "source": "demo" if demo_mode else "none",
            "total_orders": 0,
            "total_units": 0,
            "total_revenue_try": 0.0,
            "avg_basket_try": 0.0,
            "active_hours": 0,
            "hourly_sales": [],
            "top_products": [],
            "category_breakdown": [],
        }

    total_orders = len(txs)
    total_units = sum(int(t["quantity"]) for t in txs)
    total_rev = round(sum(float(t["total_try"]) for t in txs), 2)
    avg_basket = round(total_rev / max(1, total_orders), 2)

    hourly: dict[str, dict[str, Any]] = defaultdict(lambda: {"orders": 0, "units": 0, "revenue_try": 0.0})
    products: dict[tuple[str, str], dict[str, Any]] = defaultdict(lambda: {"units": 0, "revenue_try": 0.0})
    cats: dict[str, dict[str, Any]] = defaultdict(lambda: {"orders": 0, "units": 0, "revenue_try": 0.0})

    for t in txs:
        hr = t["hour_label"]
        hourly[hr]["orders"] += 1
        hourly[hr]["units"] += int(t["quantity"])
        hourly[hr]["revenue_try"] += float(t["total_try"])

        pk = (t["product_name"], t["category"])
        products[pk]["units"] += int(t["quantity"])
        products[pk]["revenue_try"] += float(t["total_try"])

        c = t["category"]
        cats[c]["orders"] += 1
        cats[c]["units"] += int(t["quantity"])
        cats[c]["revenue_try"] += float(t["total_try"])

    active_hours = len(hourly)
    vis_per_hr = max(1, round(unique_visitors / max(1, active_hours))) if unique_visitors > 0 else 0

    hourly_sales = [
        {
            "hour": hr,
            "visitors": vis_per_hr,
            "orders": v["orders"],
            "units": v["units"],
            "revenue_try": round(v["revenue_try"], 2),
            "recommended_staff": max(1, (v["orders"] + 7) // 8),
        }
        for hr, v in sorted(hourly.items())
    ]

    top_products = sorted(
        [
            {
                "product": prod,
                "category": cat,
                "units": v["units"],
                "revenue_try": round(v["revenue_try"], 2),
            }
            for (prod, cat), v in products.items()
        ],
        key=lambda x: (-x["revenue_try"], -x["units"]),
    )[:12]

    category_breakdown = sorted(
        [
            {
                "category": cat,
                "orders": v["orders"],
                "units": v["units"],
                "revenue_try": round(v["revenue_try"], 2),
                "share_pct": round((v["revenue_try"] / total_rev * 100.0) if total_rev > 0 else 0.0, 2),
            }
            for cat, v in cats.items()
        ],
        key=lambda x: -x["revenue_try"],
    )

    return {
        "source": "csv",
        "total_orders": total_orders,
        "total_units": total_units,
        "total_revenue_try": total_rev,
        "avg_basket_try": avg_basket,
        "active_hours": active_hours,
        "hourly_sales": hourly_sales,
        "top_products": top_products,
        "category_breakdown": category_breakdown,
    }


def export_eod_csv(snap: dict[str, Any], pos: dict[str, Any]) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["Alan", "Deger"])
    w.writerow(["Kamera", snap.get("camera_name", "")])
    w.writerow(["Profil", snap.get("profile", "")])
    w.writerow(["Tekil Ziyaretci", snap.get("unique_visitors", 0)])
    w.writerow(["Zirve Doluluk", snap.get("peak_occupancy", 0)])
    w.writerow(["Ort. Kalma Suresi (sn)", snap.get("avg_dwell_sec", 0.0)])
    door = snap.get("door_counter") or {}
    w.writerow(["Kapi Giris", door.get("fused_entries", 0)])
    w.writerow(["Kapi Cikis", door.get("fused_exits", 0)])
    w.writerow(["POS Siparis", pos.get("total_orders", 0)])
    w.writerow(["POS Ciro (TRY)", pos.get("total_revenue_try", 0.0)])
    w.writerow([])
    w.writerow(["Bolge", "Tur", "Tekil Ziyaretci", "Zirve Doluluk", "Ort. Kalma (sn)"])
    for r in snap.get("regions", []):
        w.writerow([r["name"], r["kind"], r["unique_visitors"], r["peak_occupancy"], r["avg_dwell_sec"]])
    return buf.getvalue().encode("utf-8-sig")
