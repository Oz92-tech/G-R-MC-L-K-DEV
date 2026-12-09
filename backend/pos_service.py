"""POS CSV ingestion, validation, summary analytics, and combined CV+POS reporting."""

from __future__ import annotations

import csv
import io
import json
import math
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from backend import database
from backend.schemas import (
    CombinedReportResponse,
    PosDateRange,
    PosSummaryResponse,
    PosUploadItem,
    PosUploadResponse,
    PosUploadsListResponse,
    ensure_valid_camera_id,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MOCK_POS_PATH = PROJECT_ROOT / "data" / "mock_pos.json"

MAX_CSV_BYTES = 25 * 1024 * 1024  # 25 MB
MAX_POS_QUANTITY = 1_000_000.0
MAX_POS_UNIT_PRICE_TRY = 1_000_000_000.0
MAX_POS_TOTAL_TRY = 1_000_000_000_000.0
REQUIRED_COLUMNS = {"timestamp", "product", "category", "quantity", "unit_price_try"}
OPTIONAL_COLUMNS = {"total_try", "zone_id", "order_id"}
ALLOWED_COLUMNS = REQUIRED_COLUMNS | OPTIONAL_COLUMNS


def _resolve_mock_pos_path(mock_pos_path: Path | None = None) -> Path:
    return Path(mock_pos_path) if mock_pos_path is not None else Path(MOCK_POS_PATH)


def _parse_timestamp(raw: str) -> tuple[str, str]:
    val = raw.strip()
    if not val:
        raise ValueError("Bos timestamp degeri.")
    candidate = val[:-1] + "+00:00" if val.endswith("Z") else val
    dt: datetime | None = None
    try:
        dt = datetime.fromisoformat(candidate)
    except ValueError:
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
            try:
                dt = datetime.strptime(val, fmt)
                break
            except ValueError:
                continue
    if dt is None:
        raise ValueError(f"Gecersiz timestamp formati: {raw!r}")
    return dt.isoformat(), f"{dt.hour:02d}:00"


def _parse_finite_float(raw: Any, field_name: str) -> float:
    if raw is None:
        raise ValueError(f"{field_name} alani eksik.")
    text = str(raw).strip()
    if not text:
        raise ValueError(f"{field_name} alani bos olamaz.")
    val = float(text)
    if not math.isfinite(val):
        raise ValueError(f"{field_name} sonlu bir sayi olmalidir.")
    return val


def _round_units(qty: float) -> int:
    return max(1, round(qty)) if qty > 0 else 0


def ingest_pos_csv(
    filename: str,
    raw_bytes: bytes,
    camera_id: str | None = None,
    db_path: Path | None = None,
) -> PosUploadResponse:
    """Validate an uploaded POS CSV completely in memory, then atomically persist to SQLite."""
    safe_filename = Path(filename or "").name.strip()
    if not safe_filename or not safe_filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Yalnizca .csv uzantili dosyalar kabul edilir.")

    normalized_camera_id: str | None = None
    if camera_id is not None and camera_id != "":
        normalized_camera_id = ensure_valid_camera_id(camera_id)

    if len(raw_bytes) == 0:
        raise HTTPException(status_code=400, detail="Bos CSV dosyasi yuklenemez.")
    if len(raw_bytes) > MAX_CSV_BYTES:
        raise HTTPException(status_code=413, detail="CSV dosyasi maksimum 25 MB limitini asiyor.")
    if b"\x00" in raw_bytes:
        raise HTTPException(status_code=400, detail="CSV dosyasi ikili (null byte) veri iceriyor.")

    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=400, detail="CSV dosyasi gecerli UTF-8 formatinda degil."
        ) from exc

    stripped_lines = [ln for ln in text.splitlines() if ln.strip()]
    if not stripped_lines:
        raise HTTPException(status_code=400, detail="CSV dosyasi bos.")

    header_line = stripped_lines[0]
    delimiter = ";" if ("," not in header_line and ";" in header_line) else ","

    reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
    if not reader.fieldnames:
        raise HTTPException(status_code=422, detail="CSV baslik satiri okunamadi.")

    norm_headers = [h.strip().lower() for h in reader.fieldnames]
    if any(h == "" for h in norm_headers):
        raise HTTPException(status_code=422, detail="CSV basliginda bos sutun adi bulunamaz.")
    if len(set(norm_headers)) != len(norm_headers):
        raise HTTPException(status_code=422, detail="CSV basliginda tekrarlayan sutun adlari var.")

    missing_cols = sorted(REQUIRED_COLUMNS - set(norm_headers))
    if missing_cols:
        raise HTTPException(
            status_code=422,
            detail=f"Eksik zorunlu POS CSV sutunlari: {', '.join(missing_cols)}",
        )

    extra_cols = sorted(set(norm_headers) - ALLOWED_COLUMNS)
    if extra_cols:
        raise HTTPException(
            status_code=422,
            detail=f"Desteklenmeyen POS CSV sutunlari: {', '.join(extra_cols)}",
        )

    reader.fieldnames = norm_headers

    transactions: list[dict[str, Any]] = []
    total_revenue = 0.0
    total_units_float = 0.0
    min_ts: str | None = None
    max_ts: str | None = None

    for row_num, row in enumerate(reader, start=2):
        # Skip completely blank lines
        if None not in row and all(
            (v is None or str(v).strip() == "") for k, v in row.items() if k is not None
        ):
            continue

        if None in row:
            raise HTTPException(
                status_code=422,
                detail=f"Satir {row_num}: Baslik sayisindan fazla sutun degeri var.",
            )
        if any(row.get(col) is None for col in REQUIRED_COLUMNS):
            raise HTTPException(
                status_code=422,
                detail=f"Satir {row_num}: Eksik sutun hucresi bulundu.",
            )

        try:
            ts_iso, hour_bucket = _parse_timestamp(str(row["timestamp"]))
            product = str(row["product"]).strip()
            category = str(row["category"]).strip()
            if not product:
                raise ValueError("product bos olamaz.")
            if not category:
                raise ValueError("category bos olamaz.")

            quantity = _parse_finite_float(row["quantity"], "quantity")
            if quantity <= 0:
                raise ValueError("quantity 0'dan buyuk olmalidir.")
            if quantity > MAX_POS_QUANTITY:
                raise ValueError(
                    f"quantity maksimum siniri ({int(MAX_POS_QUANTITY)}) asiyor."
                )

            unit_price_try = _parse_finite_float(row["unit_price_try"], "unit_price_try")
            if unit_price_try < 0:
                raise ValueError("unit_price_try negatif olamaz.")
            if unit_price_try > MAX_POS_UNIT_PRICE_TRY:
                raise ValueError(
                    f"unit_price_try maksimum siniri ({int(MAX_POS_UNIT_PRICE_TRY)}) asiyor."
                )

            raw_total = row.get("total_try")
            if raw_total is None or str(raw_total).strip() == "":
                computed_total = quantity * unit_price_try
                if not math.isfinite(computed_total):
                    raise ValueError("quantity * unit_price_try sonlu bir sayi olmalidir.")
                total_try = round(computed_total, 2)
            else:
                total_try = _parse_finite_float(raw_total, "total_try")
                if total_try < 0:
                    raise ValueError("total_try negatif olamaz.")
                total_try = round(total_try, 2)

            if not math.isfinite(total_try) or total_try > MAX_POS_TOTAL_TRY:
                raise ValueError(
                    f"total_try maksimum siniri ({int(MAX_POS_TOTAL_TRY)}) asiyor."
                )
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail=f"Satir {row_num} gecersiz veri: {exc}",
            ) from exc

        zone_id_val = (row.get("zone_id") or "").strip() or None
        order_id_val = (row.get("order_id") or "").strip() or None

        transactions.append(
            {
                "camera_id": normalized_camera_id,
                "order_id": order_id_val,
                "ts": ts_iso,
                "hour_bucket": hour_bucket,
                "product": product,
                "category": category,
                "zone_id": zone_id_val,
                "quantity": quantity,
                "unit_price_try": round(unit_price_try, 2),
                "total_try": total_try,
            }
        )
        total_revenue += total_try
        total_units_float += quantity
        if not math.isfinite(total_revenue) or not math.isfinite(total_units_float):
            raise HTTPException(
                status_code=422,
                detail=f"Satir {row_num}: Toplam ciro veya adet sayisi sayisal siniri asti.",
            )
        if min_ts is None or ts_iso < min_ts:
            min_ts = ts_iso
        if max_ts is None or ts_iso > max_ts:
            max_ts = ts_iso

    if not transactions:
        raise HTTPException(
            status_code=422,
            detail="CSV dosyasi hicbir gecerli islem satiri icermiyor.",
        )

    assert min_ts is not None and max_ts is not None
    total_revenue_rounded = round(total_revenue, 2)
    if not math.isfinite(total_revenue_rounded):
        raise HTTPException(
            status_code=422,
            detail="Toplam ciro sayisal siniri asti.",
        )
    total_units_int = _round_units(total_units_float) if transactions else 0
    uploaded_at = datetime.now(UTC).isoformat()

    upload_id = database.insert_pos_upload_and_transactions(
        upload_meta={
            "filename": safe_filename,
            "camera_id": normalized_camera_id,
            "rows_ingested": len(transactions),
            "total_revenue_try": total_revenue_rounded,
            "total_units": total_units_int,
            "date_start": min_ts,
            "date_end": max_ts,
            "uploaded_at": uploaded_at,
        },
        transactions=transactions,
        db_path=db_path,
    )

    return PosUploadResponse(
        upload_id=upload_id,
        filename=safe_filename,
        camera_id=normalized_camera_id,
        rows_ingested=len(transactions),
        total_revenue_try=total_revenue_rounded,
        total_units=total_units_int,
        date_range=PosDateRange(start=min_ts, end=max_ts),
    )


def list_pos_uploads(db_path: Path | None = None) -> PosUploadsListResponse:
    rows = database.list_pos_uploads_db(db_path=db_path)
    return PosUploadsListResponse(uploads=[PosUploadItem(**r) for r in rows])


def _load_mock_pos(mock_pos_path: Path | None = None) -> dict[str, Any]:
    path = _resolve_mock_pos_path(mock_pos_path)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"hourly_weights": [], "zone_products": {}}


def _build_mock_pos_summary(
    camera_id: str | None = None,
    db_path: Path | None = None,
    mock_pos_path: Path | None = None,
) -> PosSummaryResponse:
    mock_data = _load_mock_pos(mock_pos_path)
    cam_data = (
        database.get_camera_run(camera_id, db_path=db_path)
        if camera_id is not None
        else None
    )

    hourly_sales: list[dict[str, Any]] = []
    if cam_data and cam_data.get("hourly_projection"):
        for h in cam_data["hourly_projection"]:
            orders = int(h.get("orders", 0))
            rev = float(h.get("revenue_try", 0.0))
            hourly_sales.append(
                {
                    "hour": h["hour"],
                    "orders": orders,
                    "units": max(orders, round(orders * 1.35)),
                    "revenue_try": round(rev, 2),
                }
            )
    else:
        for hw in mock_data.get("hourly_weights", []):
            factor = float(hw.get("factor", 1.0))
            basket = float(hw.get("avg_basket_try", 180.0))
            orders = max(1, round(factor * 12))
            units = max(orders, round(orders * 1.35))
            hourly_sales.append(
                {
                    "hour": hw["hour"],
                    "orders": orders,
                    "units": units,
                    "revenue_try": round(orders * basket, 2),
                }
            )

    total_orders = sum(int(h["orders"]) for h in hourly_sales)
    total_units = sum(int(h["units"]) for h in hourly_sales)
    total_revenue = round(sum(float(h["revenue_try"]) for h in hourly_sales), 2)
    avg_basket = round(total_revenue / total_orders, 2) if total_orders > 0 else 0.0

    top_products: list[dict[str, Any]] = []
    category_breakdown: list[dict[str, Any]] = []

    if cam_data and cam_data.get("consumption_ranking"):
        cat_map: dict[str, dict[str, Any]] = {}
        for row in cam_data["consumption_ranking"]:
            units = int(row.get("estimated_units_sold", 0))
            rev = float(row.get("estimated_revenue_try", 0.0))
            cat = str(row.get("category") or "Genel")
            items = row.get("top_products") or [cat]
            per_item_units = max(1, units // max(1, len(items)))
            per_item_rev = round(rev / max(1, len(items)), 2)
            for item_name in items:
                top_products.append(
                    {
                        "product": item_name,
                        "category": cat,
                        "units": per_item_units,
                        "revenue_try": per_item_rev,
                    }
                )
            entry = cat_map.setdefault(
                cat, {"category": cat, "units": 0, "orders": 0, "revenue_try": 0.0}
            )
            entry["units"] += units
            entry["orders"] += max(1, round(units * 0.75))
            entry["revenue_try"] = round(entry["revenue_try"] + rev, 2)
        category_breakdown = list(cat_map.values())
    else:
        zone_products = mock_data.get("zone_products", {})
        for zid, info in zone_products.items():
            if zid == "default_zone":
                continue
            items = info.get("top_items", [])
            avg_price = float(info.get("avg_price_try", 100.0))
            est_units = max(10, round(float(info.get("conversion_rate_base", 0.6)) * 40))
            est_rev = round(est_units * avg_price, 2)
            category_breakdown.append(
                {
                    "category": zid,
                    "units": est_units,
                    "orders": max(1, round(est_units * 0.75)),
                    "revenue_try": est_rev,
                }
            )
            if items:
                top_products.append(
                    {
                        "product": items[0],
                        "category": zid,
                        "units": max(5, est_units // 2),
                        "revenue_try": round((est_units // 2) * avg_price, 2),
                    }
                )

    total_cat_rev = sum(c["revenue_try"] for c in category_breakdown) or 1.0
    for c in category_breakdown:
        c["share_pct"] = round((c["revenue_try"] / total_cat_rev) * 100.0, 1)

    top_products.sort(key=lambda x: (x["revenue_try"], x["units"]), reverse=True)
    category_breakdown.sort(key=lambda x: x["revenue_try"], reverse=True)

    return PosSummaryResponse(
        source="mock",
        total_orders=total_orders,
        total_units=total_units,
        total_revenue_try=total_revenue,
        avg_basket_try=avg_basket,
        hourly_sales=hourly_sales,
        top_products=top_products[:10],
        category_breakdown=category_breakdown,
    )


def get_pos_summary(
    camera_id: str | None = None,
    db_path: Path | None = None,
    mock_pos_path: Path | None = None,
) -> PosSummaryResponse:
    if camera_id is not None and camera_id != "":
        camera_id = ensure_valid_camera_id(camera_id)
    else:
        camera_id = None

    txs = database.query_pos_transactions(camera_id=camera_id, db_path=db_path)
    if not txs:
        return _build_mock_pos_summary(
            camera_id=camera_id, db_path=db_path, mock_pos_path=mock_pos_path
        )

    order_keys: set[str] = set()
    total_units_f = 0.0
    total_rev = 0.0

    hourly_map: dict[str, dict[str, Any]] = {}
    hourly_orders: dict[str, set[str]] = defaultdict(set)

    product_map: dict[tuple[str, str], dict[str, Any]] = {}
    category_map: dict[str, dict[str, Any]] = {}
    category_orders: dict[str, set[str]] = defaultdict(set)

    for tx in txs:
        order_key = (
            str(tx["order_id"]).strip()
            if tx.get("order_id") and str(tx["order_id"]).strip()
            else f"row_{tx['id']}"
        )
        order_keys.add(order_key)
        qty = float(tx["quantity"])
        rev = float(tx["total_try"])
        total_units_f += qty
        total_rev += rev

        hb = tx["hour_bucket"]
        h_entry = hourly_map.setdefault(
            hb, {"hour": hb, "orders": 0, "units": 0, "revenue_try": 0.0}
        )
        hourly_orders[hb].add(order_key)
        h_entry["units"] += qty
        h_entry["revenue_try"] += rev

        pkey = (tx["product"], tx["category"])
        p_entry = product_map.setdefault(
            pkey,
            {
                "product": tx["product"],
                "category": tx["category"],
                "units": 0,
                "revenue_try": 0.0,
            },
        )
        p_entry["units"] += qty
        p_entry["revenue_try"] += rev

        cat = tx["category"]
        c_entry = category_map.setdefault(
            cat, {"category": cat, "units": 0, "orders": 0, "revenue_try": 0.0}
        )
        category_orders[cat].add(order_key)
        c_entry["units"] += qty
        c_entry["revenue_try"] += rev

    hourly_sales: list[dict[str, Any]] = []
    for hb in sorted(hourly_map.keys()):
        entry = hourly_map[hb]
        hourly_sales.append(
            {
                "hour": hb,
                "orders": len(hourly_orders[hb]),
                "units": _round_units(entry["units"]),
                "revenue_try": round(entry["revenue_try"], 2),
            }
        )

    top_products: list[dict[str, Any]] = []
    for entry in product_map.values():
        top_products.append(
            {
                "product": entry["product"],
                "category": entry["category"],
                "units": _round_units(entry["units"]),
                "revenue_try": round(entry["revenue_try"], 2),
            }
        )
    top_products.sort(key=lambda x: (x["revenue_try"], x["units"]), reverse=True)

    total_rev_rounded = round(total_rev, 2)
    denom = total_rev_rounded if total_rev_rounded > 0 else 1.0
    category_breakdown: list[dict[str, Any]] = []
    for cat, entry in category_map.items():
        rev_val = round(entry["revenue_try"], 2)
        category_breakdown.append(
            {
                "category": cat,
                "units": _round_units(entry["units"]),
                "orders": len(category_orders[cat]),
                "revenue_try": rev_val,
                "share_pct": round((rev_val / denom) * 100.0, 1),
            }
        )
    category_breakdown.sort(key=lambda x: x["revenue_try"], reverse=True)

    total_orders = len(order_keys)
    avg_basket = round(total_rev_rounded / total_orders, 2) if total_orders > 0 else 0.0

    return PosSummaryResponse(
        source="csv",
        total_orders=total_orders,
        total_units=_round_units(total_units_f),
        total_revenue_try=total_rev_rounded,
        avg_basket_try=avg_basket,
        hourly_sales=hourly_sales,
        top_products=top_products[:10],
        category_breakdown=category_breakdown,
    )


def get_combined_report(
    camera_id: str | None = None,
    db_path: Path | None = None,
    mock_pos_path: Path | None = None,
) -> CombinedReportResponse:
    if camera_id is not None and camera_id != "":
        resolved_cam_id = ensure_valid_camera_id(camera_id)
        cam_data = database.get_camera_run(resolved_cam_id, db_path=db_path)
        if not cam_data:
            raise HTTPException(
                status_code=404, detail=f"Kamera verisi bulunamadi: {resolved_cam_id}"
            )
    else:
        runs = database.list_camera_runs(db_path=db_path)
        if not runs:
            raise HTTPException(status_code=404, detail="Henuz analiz edilmis kamera bulunamadi.")
        resolved_cam_id = runs[0]["camera_id"]
        cam_data = database.get_camera_run(resolved_cam_id, db_path=db_path)
        if not cam_data:
            raise HTTPException(
                status_code=404, detail=f"Kamera verisi bulunamadi: {resolved_cam_id}"
            )

    pos_summary = get_pos_summary(
        camera_id=resolved_cam_id, db_path=db_path, mock_pos_path=mock_pos_path
    )

    kpis = dict(cam_data.get("kpis") or {})
    kpis.update(
        {
            "pos_total_orders": pos_summary.total_orders,
            "pos_total_units": pos_summary.total_units,
            "pos_total_revenue_try": pos_summary.total_revenue_try,
            "pos_avg_basket_try": pos_summary.avg_basket_try,
        }
    )

    cv_hourly = {h["hour"]: dict(h) for h in (cam_data.get("hourly_projection") or [])}
    pos_hourly = {h["hour"]: h for h in pos_summary.hourly_sales}
    all_hours = sorted(set(cv_hourly.keys()) | set(pos_hourly.keys()))

    hourly_fusion: list[dict[str, Any]] = []
    for hr in all_hours:
        cv_row = cv_hourly.get(hr, {})
        pos_row = pos_hourly.get(hr, {})
        visitors = int(cv_row.get("visitors", 0))
        if pos_summary.source == "csv":
            orders = int(pos_row.get("orders", 0))
            revenue = float(pos_row.get("revenue_try", 0.0))
            units = int(pos_row.get("units", 0))
        else:
            orders = int(cv_row.get("orders", pos_row.get("orders", 0)))
            revenue = float(cv_row.get("revenue_try", pos_row.get("revenue_try", 0.0)))
            units = int(pos_row.get("units", orders))
        hourly_fusion.append(
            {
                "hour": hr,
                "visitors": visitors,
                "orders": orders,
                "units": units,
                "avg_dwell_sec": float(cv_row.get("avg_dwell_sec", 0.0)),
                "revenue_try": round(revenue, 2),
            }
        )

    zone_conversion: list[dict[str, Any]] = []
    raw_txs = (
        database.query_pos_transactions(camera_id=resolved_cam_id, db_path=db_path)
        if pos_summary.source == "csv"
        else []
    )
    by_zone: dict[str, dict[str, float]] = defaultdict(lambda: {"units": 0.0, "rev": 0.0})
    by_cat: dict[str, dict[str, float]] = defaultdict(lambda: {"units": 0.0, "rev": 0.0})
    for tx in raw_txs:
        if tx.get("zone_id"):
            by_zone[str(tx["zone_id"])]["units"] += float(tx["quantity"])
            by_zone[str(tx["zone_id"])]["rev"] += float(tx["total_try"])
        by_cat[str(tx["category"]).lower()]["units"] += float(tx["quantity"])
        by_cat[str(tx["category"]).lower()]["rev"] += float(tx["total_try"])

    for row in cam_data.get("consumption_ranking") or []:
        item = dict(row)
        if pos_summary.source == "csv":
            zid = str(item.get("zone_id") or "")
            cat = str(item.get("category") or "").lower()
            matched = by_zone.get(zid) or by_cat.get(cat)
            if matched:
                item["pos_units_sold"] = _round_units(matched["units"])
                item["pos_revenue_try"] = round(matched["rev"], 2)
        zone_conversion.append(item)

    funnel = dict(cam_data.get("funnel") or {})
    if pos_summary.source == "csv":
        funnel["pos_orders"] = pos_summary.total_orders
        store_entry = int(funnel.get("store_entry") or 0)
        if store_entry > 0:
            funnel["pos_conversion_rate_pct"] = round(
                min(100.0, (pos_summary.total_orders / store_entry) * 100.0), 1
            )

    insights: list[str] = []
    hottest = kpis.get("hottest_zone")
    peak_hr = kpis.get("peak_hour")
    if hottest:
        insights.append(f"En yuksek ziyaretci yogunlugu '{hottest}' bolgesinde olculdu.")
    if peak_hr:
        insights.append(f"Gun ici en yogun saat dilimi {peak_hr} olarak tespit edildi.")
    if pos_summary.source == "csv":
        top_prod = pos_summary.top_products[0]["product"] if pos_summary.top_products else "-"
        insights.append(
            f"Gercek POS CSV verisi aktif: {pos_summary.total_orders} siparis, "
            f"{pos_summary.total_revenue_try:.2f} TRY ciro (en cok satan: {top_prod})."
        )
    else:
        insights.append(
            "POS CSV henuz yuklenmedigi icin varsayilan ornek POS profili (mock) kullaniliyor."
        )

    return CombinedReportResponse(
        camera_id=resolved_cam_id,
        pos_source=pos_summary.source,
        kpis=kpis,
        hourly_fusion=hourly_fusion,
        zone_conversion=zone_conversion,
        funnel=funnel,
        insights=insights,
        cafe_analytics=cam_data.get("cafe_analytics"),
    )
