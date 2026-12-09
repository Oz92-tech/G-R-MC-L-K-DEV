"""Pydantic v2 schemas and strict validation helpers for Retail Vision V1 API."""

from __future__ import annotations

import math
import re
from typing import Any, Literal

from fastapi import HTTPException
from pydantic import BaseModel, Field, field_validator, model_validator

CAMERA_ID_PATTERN = r"^[a-zA-Z0-9_-]{1,64}$"
CAMERA_ID_REGEX = re.compile(CAMERA_ID_PATTERN)
HEX_COLOR_PATTERN = r"^#[0-9a-fA-F]{6}$"

ModeType = Literal["market", "cafe"]
ZoneType = Literal["table", "exclusion", "market"]
DoorDirection = Literal["left", "right"]
RfDetrVariant = Literal["nano", "small", "medium"]
HudMode = Literal["clean", "debug"]
TrackingAnchor = Literal["head", "body"]

_ANALYTICS_NUMERIC_FIELDS = (
    "conf_threshold",
    "service_wait_alert_sec",
    "min_session_for_clean_sec",
    "occupy_debounce_sec",
    "vacate_debounce_sec",
    "queue_wait_alert_sec",
    "queue_abandon_min_sec",
    "browse_min_sec",
    "browse_max_speed_norm",
    "queue_distance_norm",
    "expected_table_dwell_sec",
)

_LEGACY_ZONE_TYPE_ALIASES = {
    "staff": "exclusion",
    "checkout": "market",
    "entrance": "market",
}


def validate_camera_id(camera_id: str) -> str:
    """Validate camera_id against path-traversal and unsafe characters."""
    if not isinstance(camera_id, str) or not CAMERA_ID_REGEX.fullmatch(camera_id):
        raise ValueError(
            "Gecersiz camera_id. Yalnizca 1-64 karakter [a-zA-Z0-9_-] kullanilabilir."
        )
    return camera_id


def ensure_valid_camera_id(camera_id: str) -> str:
    """FastAPI route guard raising HTTP 400 on invalid camera_id."""
    try:
        return validate_camera_id(camera_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _validate_norm_point(pt: Any, label: str) -> list[float]:
    if not isinstance(pt, (list, tuple)) or len(pt) != 2:
        raise ValueError(f"{label} [x, y] formatinda 2 deger icermelidir.")
    if isinstance(pt[0], bool) or isinstance(pt[1], bool):
        raise ValueError(f"{label} koordinatlari boolean olamaz, sayisal deger olmalidir.")  # noqa: TRY004
    x, y = float(pt[0]), float(pt[1])
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError(f"{label} koordinatlari sonlu sayi olmalidir.")
    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        raise ValueError(f"{label} koordinatlari [0.0, 1.0] araliginda olmalidir.")
    return [round(x, 6), round(y, 6)]


class DoorLineConfig(BaseModel):
    enabled: bool = True
    name: str = Field(default="Giris Kapisi", min_length=1, max_length=80)
    start: list[float] = Field(..., min_length=2, max_length=2)
    end: list[float] = Field(..., min_length=2, max_length=2)
    in_direction: DoorDirection = Field(default="left")
    color_hex: str = Field(default="#f59e0b", pattern=HEX_COLOR_PATTERN)

    @field_validator("name")
    @classmethod
    def _strip_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Kapi cizgisi adi bos birakilamaz.")
        return cleaned

    @field_validator("start", "end", mode="before")
    @classmethod
    def _validate_endpoints(cls, value: Any) -> list[float]:
        return _validate_norm_point(value, "Kapi cizgisi noktasi")

    @model_validator(mode="after")
    def _check_min_length(self) -> DoorLineConfig:
        dist = math.hypot(self.end[0] - self.start[0], self.end[1] - self.start[1])
        if dist < 0.02:
            raise ValueError("Kapi cizgisi cok kisa (baslangic ve bitis en az %2 ayrik olmali).")
        return self


class ZoneConfig(BaseModel):
    id: str = Field(..., min_length=1, max_length=64, pattern=CAMERA_ID_PATTERN)
    name: str = Field(..., min_length=1, max_length=120)
    category: str = Field(..., min_length=1, max_length=120)
    zone_type: ZoneType = Field(default="market")
    color_hex: str = Field(..., pattern=HEX_COLOR_PATTERN)
    capacity_alert: int = Field(default=4, ge=0, le=1000)
    polygon: list[list[float]] = Field(..., min_length=3)

    @field_validator("zone_type", mode="before")
    @classmethod
    def _normalize_legacy_zone_type(cls, value: Any) -> Any:
        if isinstance(value, str):
            low = value.strip().lower()
            return _LEGACY_ZONE_TYPE_ALIASES.get(low, low)
        return value

    @field_validator("name", "category")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Alan bos birakilamaz.")
        return cleaned

    @field_validator("polygon", mode="before")
    @classmethod
    def _reject_bool_polygon_coords(cls, value: Any) -> Any:
        if isinstance(value, (list, tuple)):
            for pt in value:
                if isinstance(pt, (list, tuple)):
                    for coord in pt:
                        if isinstance(coord, bool):
                            raise ValueError(  # noqa: TRY004
                                "Poligon koordinatlari boolean olamaz, sayisal deger olmalidir."
                            )
        return value

    @field_validator("polygon")
    @classmethod
    def _validate_polygon(cls, value: list[list[float]]) -> list[list[float]]:
        if len(value) < 3:
            raise ValueError("Poligon en az 3 noktadan olusmalidir.")
        normalized = [_validate_norm_point(pt, "Poligon noktasi") for pt in value]

        n = len(normalized)
        eps = 1e-9
        for i in range(n):
            for j in range(i + 1, n):
                if (
                    abs(normalized[i][0] - normalized[j][0]) <= eps
                    and abs(normalized[i][1] - normalized[j][1]) <= eps
                ):
                    raise ValueError("Poligon tekrarlayan kose noktalari iceremez.")

        def _cross(p: list[float], q: list[float], r: list[float]) -> float:
            return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

        def _on_segment(p: list[float], q: list[float], r: list[float]) -> bool:
            seg_len = math.hypot(q[0] - p[0], q[1] - p[1])
            if abs(_cross(p, q, r)) > eps * max(1.0, seg_len):
                return False
            return (
                min(p[0], q[0]) - eps <= r[0] <= max(p[0], q[0]) + eps
                and min(p[1], q[1]) - eps <= r[1] <= max(p[1], q[1]) + eps
            )

        def _segments_intersect(
            a: list[float], b: list[float], c: list[float], d: list[float]
        ) -> bool:
            if (
                max(a[0], b[0]) + eps < min(c[0], d[0])
                or max(c[0], d[0]) + eps < min(a[0], b[0])
                or max(a[1], b[1]) + eps < min(c[1], d[1])
                or max(c[1], d[1]) + eps < min(a[1], b[1])
            ):
                return False
            o1 = _cross(a, b, c)
            o2 = _cross(a, b, d)
            o3 = _cross(c, d, a)
            o4 = _cross(c, d, b)
            if ((o1 > eps and o2 < -eps) or (o1 < -eps and o2 > eps)) and (
                (o3 > eps and o4 < -eps) or (o3 < -eps and o4 > eps)
            ):
                return True
            return bool(
                _on_segment(a, b, c)
                or _on_segment(a, b, d)
                or _on_segment(c, d, a)
                or _on_segment(c, d, b)
            )

        for i in range(n):
            a = normalized[i]
            b = normalized[(i + 1) % n]
            for j in range(i + 1, n):
                c = normalized[j]
                d = normalized[(j + 1) % n]
                adjacent = (j == i + 1) or (i == 0 and j == n - 1)
                if adjacent:
                    v, p, q = (b, a, d) if j == i + 1 else (a, b, c)
                    vp_x, vp_y = p[0] - v[0], p[1] - v[1]
                    vq_x, vq_y = q[0] - v[0], q[1] - v[1]
                    cross_adj = vp_x * vq_y - vp_y * vq_x
                    dot_adj = vp_x * vq_x + vp_y * vq_y
                    scale = max(1.0, math.hypot(vp_x, vp_y) * math.hypot(vq_x, vq_y))
                    if abs(cross_adj) <= eps * scale and dot_adj > eps:
                        raise ValueError("Komsuluk kenarlari kendi uzerine katlanamaz.")
                elif _segments_intersect(a, b, c, d):
                    raise ValueError("Poligon kenarlari kendisiyle kesisemez.")

        area = 0.0
        for i in range(n):
            x1, y1 = normalized[i]
            x2, y2 = normalized[(i + 1) % n]
            area += x1 * y2 - x2 * y1
        if abs(area) * 0.5 <= 1e-6:
            raise ValueError("Poligon alani cok kucuk veya dejenere (alan > 1e-6 olmali).")
        return normalized


class UpdateZonesRequest(BaseModel):
    zones: list[ZoneConfig] = Field(..., min_length=1)
    mode: ModeType | None = None
    door_line: DoorLineConfig | None = None

    @model_validator(mode="after")
    def _unique_zone_ids(self) -> UpdateZonesRequest:
        seen: set[str] = set()
        for zone in self.zones:
            if zone.id in seen:
                raise ValueError(f"Tekrarlayan bolge kimligi: {zone.id}")
            seen.add(zone.id)
        return self


class CameraZonesResponse(BaseModel):
    camera_id: str
    name: str
    mode: ModeType
    zones: list[ZoneConfig]
    door_line: DoorLineConfig | None = None


class ReanalyzeRequest(BaseModel):
    mode: ModeType | None = None


class HealthResponse(BaseModel):
    status: str
    service: str
    cameras_ready: int
    db_status: str
    pos_records: int


class CameraSummary(BaseModel):
    camera_id: str
    name: str
    mode: str
    unique_visitors: int
    peak_occupancy: int
    avg_dwell_sec: float
    updated_at: str


class CameraListResponse(BaseModel):
    cameras: list[CameraSummary]


class PosDateRange(BaseModel):
    start: str
    end: str


class PosUploadResponse(BaseModel):
    upload_id: int
    filename: str
    camera_id: str | None = None
    rows_ingested: int
    total_revenue_try: float
    total_units: int
    date_range: PosDateRange


class PosUploadItem(BaseModel):
    upload_id: int
    filename: str
    camera_id: str | None = None
    rows_ingested: int
    total_revenue_try: float
    total_units: int
    date_start: str
    date_end: str
    uploaded_at: str


class PosUploadsListResponse(BaseModel):
    uploads: list[PosUploadItem]


class PosSummaryResponse(BaseModel):
    source: Literal["csv", "mock"]
    total_orders: int
    total_units: int
    total_revenue_try: float
    avg_basket_try: float
    hourly_sales: list[dict[str, Any]]
    top_products: list[dict[str, Any]]
    category_breakdown: list[dict[str, Any]]


class CombinedReportResponse(BaseModel):
    camera_id: str
    pos_source: Literal["csv", "mock"]
    kpis: dict[str, Any]
    hourly_fusion: list[dict[str, Any]]
    zone_conversion: list[dict[str, Any]]
    funnel: dict[str, Any]
    insights: list[str]
    cafe_analytics: dict[str, Any] | None = None


class LiveStartRequest(BaseModel):
    source: str = Field(..., min_length=1, max_length=512)
    camera_id: str = Field(
        default="live_cam_1", min_length=1, max_length=64, pattern=CAMERA_ID_PATTERN
    )
    camera_name: str = Field(default="Canli Kamera Akisi", min_length=1, max_length=120)
    mode: ModeType = Field(default="cafe")
    sample_fps: float = Field(default=4.0, ge=1.0, le=15.0)
    speed: float = Field(default=1.0, ge=0.25, le=10.0)

    @field_validator("source", "camera_name")
    @classmethod
    def _strip_required_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Alan bos birakilamaz.")
        return cleaned

    @field_validator("sample_fps", "speed", mode="before")
    @classmethod
    def _reject_bool_numbers(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Sayisal alan boolean olamaz.")  # noqa: TRY004
        return value


class AnalyticsSettings(BaseModel):
    rfdetr_variant: RfDetrVariant = "small"
    conf_threshold: float = Field(default=0.35, ge=0.15, le=0.90)
    service_wait_alert_sec: float = Field(default=300.0, ge=3.0, le=3600.0)
    min_session_for_clean_sec: float = Field(default=60.0, ge=2.0, le=1800.0)
    occupy_debounce_sec: float = Field(default=2.0, ge=0.5, le=60.0)
    vacate_debounce_sec: float = Field(default=3.0, ge=0.5, le=120.0)
    queue_wait_alert_sec: float = Field(default=120.0, ge=3.0, le=3600.0)
    queue_abandon_min_sec: float = Field(default=20.0, ge=2.0, le=1800.0)
    browse_min_sec: float = Field(default=4.0, ge=1.0, le=300.0)
    browse_max_speed_norm: float = Field(default=0.08, ge=0.01, le=0.50)
    hud_mode: HudMode = "clean"
    tracking_anchor: TrackingAnchor = "head"
    dynamic_queue_enabled: bool = True
    queue_distance_norm: float = Field(default=0.90, ge=0.35, le=2.50)
    checkout_anchor: list[float] | None = None
    expected_table_dwell_sec: float = Field(default=1800.0, ge=15.0, le=14400.0)
    telegram_enabled: bool = False
    telegram_bot_token: str = Field(default="", max_length=160)
    telegram_chat_id: str = Field(default="", max_length=64)

    @field_validator(*_ANALYTICS_NUMERIC_FIELDS, mode="before")
    @classmethod
    def _reject_bool_numbers(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Sayisal alan boolean olamaz.")  # noqa: TRY004
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("Sayisal alan sonlu sayi olmalidir.")
        return value

    @field_validator("checkout_anchor", mode="before")
    @classmethod
    def _validate_checkout_anchor(cls, value: Any) -> list[float] | None:
        if value is None:
            return None
        return _validate_norm_point(value, "Kasa cipasi noktasi")


class AutoDiscoverRequest(BaseModel):
    mode: ModeType | None = None


class AutoDiscoverResponse(BaseModel):
    camera_id: str
    mode: ModeType
    zones: list[ZoneConfig]
    door_line: DoorLineConfig | None = None
    checkout_anchor: list[float] | None = None
    stats: dict[str, int]
    summary: str


class CameraSettingsResponse(BaseModel):
    camera_id: str
    settings: AnalyticsSettings


class TableCleanResponse(BaseModel):
    camera_id: str
    table_id: str
    status: Literal["empty"] = "empty"
    live_updated: bool = False
