"""F3 — POS CSV Upload, Validation & Summary E2E tests (Tier 1 & Tier 2)."""

from __future__ import annotations

import httpx
import pytest

from tests.e2e.fixtures.csv_gen import (
    make_bad_timestamp_csv,
    make_empty_csv,
    make_full_turkish_pos_csv,
    make_header_only_csv,
    make_invalid_quantity_row2_csv,
    make_minimal_pos_csv,
    make_missing_column_csv,
    make_negative_price_row2_csv,
    make_non_utf8_binary_csv,
)

pytestmark = [pytest.mark.f3]


# ---------------------------------------------------------------------------
# Tier 1 — Happy Path (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_f3_t1_01_pos_upload_minimal_csv_computes_totals(fresh_api_client: httpx.Client) -> None:
    csv_bytes = make_minimal_pos_csv()
    resp = fresh_api_client.post(
        "/api/v1/pos/upload",
        files={"file": ("minimal_pos.csv", csv_bytes, "text/csv")},
    )
    assert resp.status_code == 201, resp.text
    data = resp.json()
    assert isinstance(data["upload_id"], int)
    assert data["filename"] == "minimal_pos.csv"
    assert data["camera_id"] is None
    assert data["rows_ingested"] == 3
    assert data["total_units"] == 6
    # 2*110 + 1*95 + 3*140 = 220 + 95 + 420 = 735.0
    assert abs(data["total_revenue_try"] - 735.0) < 0.01
    assert "start" in data["date_range"] and "end" in data["date_range"]


@pytest.mark.tier1
def test_f3_t1_02_pos_upload_full_turkish_bom_mixed_case_and_camera_scope(
    fresh_api_client: httpx.Client,
) -> None:
    csv_bytes = make_full_turkish_pos_csv(bom=True, mixed_case_headers=True)
    resp = fresh_api_client.post(
        "/api/v1/pos/upload",
        files={"file": ("cafe_satis.csv", csv_bytes, "text/csv")},
        data={"camera_id": "store_aisle"},
    )
    assert resp.status_code == 201, resp.text
    data = resp.json()
    assert data["camera_id"] == "store_aisle"
    assert data["rows_ingested"] == 4
    assert data["total_units"] == 10
    # 180 + 165.5 + 390 + 500 = 1235.5
    assert abs(data["total_revenue_try"] - 1235.5) < 0.01


@pytest.mark.tier1
def test_f3_t1_03_pos_uploads_lists_ingested_batches(fresh_api_client: httpx.Client) -> None:
    csv_bytes = make_minimal_pos_csv()
    up = fresh_api_client.post(
        "/api/v1/pos/upload",
        files={"file": ("batch_a.csv", csv_bytes, "text/csv")},
    )
    assert up.status_code == 201

    resp = fresh_api_client.get("/api/v1/pos/uploads")
    assert resp.status_code == 200
    uploads = resp.json()["uploads"]
    assert isinstance(uploads, list) and len(uploads) == 1
    assert uploads[0]["filename"] == "batch_a.csv"
    assert uploads[0]["rows_ingested"] == 3


@pytest.mark.tier1
def test_f3_t1_04_pos_summary_switches_to_csv_and_aggregates_accurately(
    fresh_api_client: httpx.Client,
) -> None:
    # Before upload -> mock
    pre = fresh_api_client.get("/api/v1/pos/summary")
    assert pre.status_code == 200
    assert pre.json()["source"] == "mock"

    csv_bytes = make_full_turkish_pos_csv(bom=False, mixed_case_headers=False)
    assert (
        fresh_api_client.post(
            "/api/v1/pos/upload",
            files={"file": ("cafe_full.csv", csv_bytes, "text/csv")},
            data={"camera_id": "store_aisle"},
        ).status_code
        == 201
    )

    summary = fresh_api_client.get("/api/v1/pos/summary", params={"camera_id": "store_aisle"})
    assert summary.status_code == 200
    data = summary.json()
    assert data["source"] == "csv"
    assert data["total_orders"] == 4
    assert data["total_units"] == 10
    assert abs(data["total_revenue_try"] - 1235.5) < 0.01
    assert data["avg_basket_try"] > 0
    assert isinstance(data["hourly_sales"], list) and len(data["hourly_sales"]) >= 1
    assert isinstance(data["top_products"], list) and len(data["top_products"]) >= 1
    assert isinstance(data["category_breakdown"], list) and len(data["category_breakdown"]) >= 1


@pytest.mark.tier1
def test_f3_t1_05_pos_multiple_uploads_accumulate_summary(fresh_api_client: httpx.Client) -> None:
    r1 = fresh_api_client.post(
        "/api/v1/pos/upload",
        files={"file": ("day1.csv", make_minimal_pos_csv(), "text/csv")},
    )
    r2 = fresh_api_client.post(
        "/api/v1/pos/upload",
        files={"file": ("day2.csv", make_minimal_pos_csv(), "text/csv")},
    )
    assert r1.status_code == 201 and r2.status_code == 201

    summary = fresh_api_client.get("/api/v1/pos/summary").json()
    assert summary["source"] == "csv"
    assert summary["total_units"] == 12
    assert abs(summary["total_revenue_try"] - 1470.0) < 0.01


# ---------------------------------------------------------------------------
# Tier 2 — Negative, Boundary & Edge Cases (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_f3_t2_01_pos_upload_rejects_non_csv_extension(fresh_api_client: httpx.Client) -> None:
    resp = fresh_api_client.post(
        "/api/v1/pos/upload",
        files={"file": ("sales.json", b'{"a": 1}', "application/json")},
    )
    assert resp.status_code in (400, 422)


@pytest.mark.tier2
def test_f3_t2_02_pos_upload_rejects_empty_and_header_only_csv(fresh_api_client: httpx.Client) -> None:
    r_empty = fresh_api_client.post(
        "/api/v1/pos/upload",
        files={"file": ("empty.csv", make_empty_csv(), "text/csv")},
    )
    assert r_empty.status_code in (400, 422)

    r_hdr = fresh_api_client.post(
        "/api/v1/pos/upload",
        files={"file": ("headers_only.csv", make_header_only_csv(), "text/csv")},
    )
    assert r_hdr.status_code in (400, 422)


@pytest.mark.tier2
def test_f3_t2_03_pos_upload_rejects_missing_required_column(fresh_api_client: httpx.Client) -> None:
    resp = fresh_api_client.post(
        "/api/v1/pos/upload",
        files={"file": ("missing_col.csv", make_missing_column_csv(), "text/csv")},
    )
    assert resp.status_code in (400, 422)


@pytest.mark.tier2
def test_f3_t2_04_pos_upload_atomic_rollback_on_row2_error(fresh_api_client: httpx.Client) -> None:
    # Seed 1 valid upload first so we can verify existing DB state is untouched
    seed = fresh_api_client.post(
        "/api/v1/pos/upload",
        files={"file": ("seed.csv", make_minimal_pos_csv(), "text/csv")},
    )
    assert seed.status_code == 201
    before_uploads = fresh_api_client.get("/api/v1/pos/uploads").json()["uploads"]
    before_summary = fresh_api_client.get("/api/v1/pos/summary").json()

    # Row 1 valid, row 2 quantity=0 -> must fail atomically without committing row 1
    bad_qty = fresh_api_client.post(
        "/api/v1/pos/upload",
        files={"file": ("bad_qty.csv", make_invalid_quantity_row2_csv(), "text/csv")},
    )
    assert bad_qty.status_code in (400, 422)

    # Row 1 valid, row 2 negative price -> must fail atomically without committing row 1
    bad_price = fresh_api_client.post(
        "/api/v1/pos/upload",
        files={"file": ("bad_price.csv", make_negative_price_row2_csv(), "text/csv")},
    )
    assert bad_price.status_code in (400, 422)

    # Bad timestamp -> must fail atomically
    bad_ts = fresh_api_client.post(
        "/api/v1/pos/upload",
        files={"file": ("bad_ts.csv", make_bad_timestamp_csv(), "text/csv")},
    )
    assert bad_ts.status_code in (400, 422)

    after_uploads = fresh_api_client.get("/api/v1/pos/uploads").json()["uploads"]
    after_summary = fresh_api_client.get("/api/v1/pos/summary").json()
    assert len(after_uploads) == len(before_uploads)
    assert abs(after_summary["total_revenue_try"] - before_summary["total_revenue_try"]) < 0.01
    assert after_summary["total_units"] == before_summary["total_units"]


@pytest.mark.tier2
def test_f3_t2_05_pos_upload_rejects_non_utf8_binary_without_500(fresh_api_client: httpx.Client) -> None:
    resp = fresh_api_client.post(
        "/api/v1/pos/upload",
        files={"file": ("corrupt.csv", make_non_utf8_binary_csv(), "text/csv")},
    )
    assert resp.status_code in (400, 422)
    assert fresh_api_client.get("/api/v1/health").status_code == 200
