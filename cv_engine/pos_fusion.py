"""Configurable CV + POS fusion and hourly projection engine (zero backend dependency)."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cv_engine.cafe_mode import normalize_zone_type

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class PosFusionConfig:
    """Tunable parameters for hourly projection & POS fusion."""

    visitors_per_staff: float = 18.0
    operating_hours_multiplier: int = 14
    min_daily_visitors_floor: int = 140
    zone_engaged_ratio: float = 0.78
    checkout_reached_ratio: float = 0.61
    default_peak_hour: str = "13:00"


DEFAULT_FUSION_CONFIG = PosFusionConfig()


def _recommended_staff_for_visitors(
    visitors: int, cfg: PosFusionConfig = DEFAULT_FUSION_CONFIG
) -> int:
    return max(1, round(visitors / cfg.visitors_per_staff))


def load_pos_profile(pos_path: Path | None = None) -> dict[str, Any]:
    """Load optional fallback POS profile JSON (returns empty profile if missing)."""
    resolved = pos_path if pos_path is not None else (PROJECT_ROOT / "data" / "mock_pos.json")
    if resolved.exists():
        return json.loads(resolved.read_text(encoding="utf-8"))
    return {"hourly_weights": [], "zone_products": {}}


def build_pos_fusion_and_hourly(
    zone_stats: list[dict[str, Any]],
    unique_visitors: int,
    avg_dwell_sec: float,
    pos_profile: dict[str, Any],
    pos_transactions: list[dict[str, Any]] | None = None,
    door_entries: int = 0,
    config: PosFusionConfig = DEFAULT_FUSION_CONFIG,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], str]:
    """Combine CV zone engagement with real POS CSV records or optional mock fallback."""
    zone_products = pos_profile.get("zone_products", {})
    hourly_weights = pos_profile.get("hourly_weights", [])
    active_zones = [
        z for z in zone_stats if normalize_zone_type(z.get("zone_type")) != "exclusion"
    ]
    base_count = door_entries if door_entries > 0 else unique_visitors
    daily_base_visitors = max(
        config.min_daily_visitors_floor, base_count * config.operating_hours_multiplier
    )

    if pos_transactions:
        hourly_series, consumption_ranking, peak_hour_label, peak_hour_visitors = (
            _build_csv_fusion(
                active_zones,
                daily_base_visitors,
                avg_dwell_sec,
                zone_products,
                hourly_weights,
                pos_transactions,
                config=config,
            )
        )
        pos_source = "csv"
    else:
        hourly_series, consumption_ranking, peak_hour_label, peak_hour_visitors = (
            _build_mock_fusion(
                active_zones,
                daily_base_visitors,
                avg_dwell_sec,
                zone_products,
                hourly_weights,
                config=config,
            )
        )
        pos_source = "mock"

    consumption_ranking.sort(key=lambda x: x["estimated_units_sold"], reverse=True)
    total_orders = sum(h["orders"] for h in hourly_series)
    total_daily_visitors = sum(h["visitors"] for h in hourly_series) or 1
    funnel = {
        "store_entry": total_daily_visitors,
        "zone_engaged": round(total_daily_visitors * config.zone_engaged_ratio),
        "checkout_reached": round(total_daily_visitors * config.checkout_reached_ratio),
        "purchased": total_orders,
        "conversion_rate_pct": round(
            min(100.0, (total_orders / total_daily_visitors) * 100), 1
        ),
        "peak_hour": peak_hour_label,
        "peak_hour_visitors": max(0, peak_hour_visitors),
    }
    return hourly_series, consumption_ranking, funnel, pos_source


def _build_csv_fusion(
    zone_stats: list[dict[str, Any]],
    daily_base_visitors: int,
    avg_dwell_sec: float,
    zone_products: dict[str, Any],
    hourly_weights: list[dict[str, Any]],
    pos_transactions: list[dict[str, Any]],
    config: PosFusionConfig = DEFAULT_FUSION_CONFIG,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str, int]:
    hr_orders: dict[str, set[str]] = defaultdict(set)
    hr_rev: dict[str, float] = defaultdict(float)
    zone_units: dict[str, float] = defaultdict(float)
    zone_rev: dict[str, float] = defaultdict(float)
    zone_prods: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    cat_units: dict[str, float] = defaultdict(float)
    cat_rev: dict[str, float] = defaultdict(float)
    cat_prods: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))

    for tx in pos_transactions:
        hb = str(tx["hour_bucket"])
        hr_orders[hb].add(str(tx.get("order_id") or f"row_{tx['id']}"))
        qty, rev = float(tx["quantity"]), float(tx["total_try"])
        hr_rev[hb] += rev
        zid = str(tx.get("zone_id") or "").strip()
        cat_key = str(tx.get("category") or "").strip().lower()
        prod = str(tx.get("product") or "Urun")
        if zid:
            zone_units[zid] += qty
            zone_rev[zid] += rev
            zone_prods[zid][prod] += qty
        if cat_key:
            cat_units[cat_key] += qty
            cat_rev[cat_key] += rev
            cat_prods[cat_key][prod] += qty

    weight_map = {w["hour"]: float(w["factor"]) for w in hourly_weights}
    all_hours = sorted(set(weight_map.keys()) | set(hr_orders.keys()))
    total_w = sum(weight_map.get(h, 0.8) for h in all_hours) or 1.0

    hourly_series: list[dict[str, Any]] = []
    peak_label, peak_vis = config.default_peak_hour, -1
    for hr in all_hours:
        factor = weight_map.get(hr, 0.8)
        orders_real = len(hr_orders.get(hr, set()))
        visitors_est = max(orders_real, round(daily_base_visitors * (factor / total_w)))
        if visitors_est > peak_vis:
            peak_vis, peak_label = visitors_est, hr
        hourly_series.append(
            {
                "hour": hr,
                "visitors": visitors_est,
                "orders": orders_real,
                "avg_dwell_sec": round(max(6.0, avg_dwell_sec * (0.85 + 0.25 * factor)), 1),
                "revenue_try": round(hr_rev.get(hr, 0.0), 2),
                "recommended_staff": _recommended_staff_for_visitors(visitors_est, config),
            }
        )

    ranking: list[dict[str, Any]] = []
    total_zone_visits = sum(max(1, z["unique_visitors"]) for z in zone_stats) or 1
    for z in zone_stats:
        zid = z["id"]
        cat_key = str(z["category"]).strip().lower()
        daily_z_vis = max(
            12,
            round(daily_base_visitors * (max(1, z["unique_visitors"]) / total_zone_visits)),
        )
        if zid in zone_units:
            units_sold = max(1, round(zone_units[zid]))
            rev_try = round(zone_rev[zid], 2)
            top_items = [
                p
                for p, _ in sorted(zone_prods[zid].items(), key=lambda kv: kv[1], reverse=True)[:3]
            ]
        elif cat_key in cat_units:
            units_sold = max(1, round(cat_units[cat_key]))
            rev_try = round(cat_rev[cat_key], 2)
            top_items = [
                p
                for p, _ in sorted(cat_prods[cat_key].items(), key=lambda kv: kv[1], reverse=True)[
                    :3
                ]
            ]
        else:
            pinfo = zone_products.get(zid, zone_products.get("default_zone", {}))
            top_items = pinfo.get("top_items", [])
            units_sold, rev_try = 0, 0.0

        ranking.append(
            {
                "zone_id": zid,
                "zone_name": z["name"],
                "category": z["category"],
                "cv_visitors": z["unique_visitors"],
                "cv_avg_dwell_sec": z["avg_dwell_sec"],
                "daily_projected_visitors": daily_z_vis,
                "estimated_units_sold": units_sold,
                "conversion_rate_pct": round(
                    min(100.0, (units_sold / max(1, daily_z_vis)) * 100.0), 1
                ),
                "estimated_revenue_try": rev_try,
                "top_products": top_items,
            }
        )
    return hourly_series, ranking, peak_label, peak_vis


def _build_mock_fusion(
    zone_stats: list[dict[str, Any]],
    daily_base_visitors: int,
    avg_dwell_sec: float,
    zone_products: dict[str, Any],
    hourly_weights: list[dict[str, Any]],
    config: PosFusionConfig = DEFAULT_FUSION_CONFIG,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str, int]:
    total_w = sum(item["factor"] for item in hourly_weights) or 1.0
    hourly_series: list[dict[str, Any]] = []
    peak_label, peak_vis = config.default_peak_hour, -1
    for row in hourly_weights:
        visitors_est = max(4, round(daily_base_visitors * (row["factor"] / total_w)))
        conversion = min(0.78, max(0.32, 0.48 + 0.08 * row["factor"]))
        orders_est = max(1, round(visitors_est * conversion))
        if visitors_est > peak_vis:
            peak_vis, peak_label = visitors_est, row["hour"]
        hourly_series.append(
            {
                "hour": row["hour"],
                "visitors": visitors_est,
                "orders": orders_est,
                "avg_dwell_sec": round(
                    max(6.0, avg_dwell_sec * (0.85 + 0.25 * row["factor"])), 1
                ),
                "revenue_try": round(orders_est * row["avg_basket_try"]),
                "recommended_staff": _recommended_staff_for_visitors(visitors_est, config),
            }
        )

    ranking: list[dict[str, Any]] = []
    total_zone_visits = sum(max(1, z["unique_visitors"]) for z in zone_stats) or 1
    for z in zone_stats:
        pinfo = zone_products.get(z["id"], zone_products.get("default_zone", {}))
        eff_cvr = round(
            min(
                0.89,
                pinfo.get("conversion_rate_base", 0.55) + min(0.18, z["avg_dwell_sec"] / 120.0),
            ),
            2,
        )
        daily_z_vis = max(
            12,
            round(daily_base_visitors * (max(1, z["unique_visitors"]) / total_zone_visits)),
        )
        est_units = max(4, round(daily_z_vis * eff_cvr))
        ranking.append(
            {
                "zone_id": z["id"],
                "zone_name": z["name"],
                "category": z["category"],
                "cv_visitors": z["unique_visitors"],
                "cv_avg_dwell_sec": z["avg_dwell_sec"],
                "daily_projected_visitors": daily_z_vis,
                "estimated_units_sold": est_units,
                "conversion_rate_pct": round(eff_cvr * 100, 1),
                "estimated_revenue_try": est_units * pinfo.get("avg_price_try", 100),
                "top_products": pinfo.get("top_items", ["Urun A", "Urun B"]),
            }
        )
    return hourly_series, ranking, peak_label, peak_vis
