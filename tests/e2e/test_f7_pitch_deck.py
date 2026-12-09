"""F7 — Turkish Entrepreneurship Pitch Deck (.pptx) E2E tests (Tier 1 & Tier 2)."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict

import pytest

pytestmark = [pytest.mark.f7]


def _inspect(run_pptx_inspector: Callable[[Path, bool], Dict], path: Path, render: bool = False) -> Dict:
    assert path.exists(), f"Pitch deck .pptx missing at {path}"
    return run_pptx_inspector(path, render)


# ---------------------------------------------------------------------------
# Tier 1 — Happy Path (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_f7_t1_01_pptx_exists_valid_zip_and_opens_cleanly(
    deliverable_pptx_path: Path,
    run_pptx_inspector: Callable[[Path, bool], Dict],
) -> None:
    info = _inspect(run_pptx_inspector, deliverable_pptx_path)
    assert info["file_exists"] is True
    assert info["file_size_bytes"] > 10_000
    assert info["is_valid_zip"] is True
    assert info["slide_count"] >= 6


@pytest.mark.tier1
def test_f7_t1_02_pptx_turkish_content_and_non_empty_slides(
    deliverable_pptx_path: Path,
    run_pptx_inspector: Callable[[Path, bool], Dict],
) -> None:
    info = _inspect(run_pptx_inspector, deliverable_pptx_path)
    assert len(info["turkish_chars_found"]) >= 4, (
        f"Expected Turkish diacritics in deck, found: {info['turkish_chars_found']}"
    )
    text_lower = info["all_text_combined"].lower()
    for kw in ("mağaza", "kafe", "kvkk"):
        assert kw in text_lower, f"Expected Turkish term '{kw}' in pitch deck"

    for slide in info["slides"]:
        assert slide["title"].strip(), f"Slide {slide['index']} is missing a title"
        assert len(slide["all_text"].strip()) >= 15, f"Slide {slide['index']} has insufficient text"


@pytest.mark.tier1
def test_f7_t1_03_pptx_covers_zero_hardware_saas_business_model(
    deliverable_pptx_path: Path,
    run_pptx_inspector: Callable[[Path, bool], Dict],
) -> None:
    info = _inspect(run_pptx_inspector, deliverable_pptx_path)
    text = info["all_text_combined"].lower()
    assert any(tok in text for tok in ("₺0", "0 tl", "$0", "sıfır donanım", "ek donanım")), (
        "Business model must state $0 / ₺0 extra hardware cost"
    )
    assert any(tok in text for tok in ("cctv", "nvr", "mevcut kamera"))
    assert "saas" in text or "abonelik" in text or "aylık" in text


@pytest.mark.tier1
def test_f7_t1_04_pptx_covers_vcount_competitor_comparison(
    deliverable_pptx_path: Path,
    run_pptx_inspector: Callable[[Path, bool], Dict],
) -> None:
    info = _inspect(run_pptx_inspector, deliverable_pptx_path)
    text = info["all_text_combined"].lower()
    assert "v-count" in text or "vcount" in text, "Pitch deck must compare against V-Count"
    assert any(tok in text for tok in ("retailnext", "dor", "rakip", "karşılaştırma"))


@pytest.mark.tier1
def test_f7_t1_05_pptx_covers_kvkk_6698_four_pillars(
    deliverable_pptx_path: Path,
    run_pptx_inspector: Callable[[Path, bool], Dict],
) -> None:
    info = _inspect(run_pptx_inspector, deliverable_pptx_path)
    text = info["all_text_combined"].lower()
    assert "kvkk" in text and "6698" in text
    # 1. No biometrics / face recognition
    assert any(tok in text for tok in ("biyometrik", "yüz tanıma yok", "kimlik"))
    # 2. Edge-first / JSON metadata
    assert any(tok in text for tok in ("edge", "yerel", "anonim", "json"))
    # 3. Real-time Gaussian face blur
    assert any(tok in text for tok in ("bulanık", "gaussian", "blur"))
    # 4. Signage / instant frame disposal
    assert any(tok in text for tok in ("aydınlatma", "imha", "kare", "saklanmaz"))


# ---------------------------------------------------------------------------
# Tier 2 — Negative, Boundary & Edge Cases (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_f7_t2_01_pptx_zero_placeholder_tokens(
    deliverable_pptx_path: Path,
    run_pptx_inspector: Callable[[Path, bool], Dict],
) -> None:
    info = _inspect(run_pptx_inspector, deliverable_pptx_path)
    assert not info["placeholders_found"], f"Placeholder leakage found: {info['placeholders_found']}"


@pytest.mark.tier2
def test_f7_t2_02_pptx_zero_exposed_secrets_or_api_keys(
    deliverable_pptx_path: Path,
    run_pptx_inspector: Callable[[Path, bool], Dict],
) -> None:
    info = _inspect(run_pptx_inspector, deliverable_pptx_path)
    assert not info["secrets_found"], f"Potential secrets found in deck: {info['secrets_found']}"


@pytest.mark.tier2
def test_f7_t2_03_pptx_all_text_shapes_within_slide_bounds(
    deliverable_pptx_path: Path,
    run_pptx_inspector: Callable[[Path, bool], Dict],
) -> None:
    info = _inspect(run_pptx_inspector, deliverable_pptx_path)
    assert not info["out_of_bounds_shapes"], f"Out-of-bounds shapes detected: {info['out_of_bounds_shapes']}"


@pytest.mark.tier2
def test_f7_t2_04_pptx_no_duplicate_slide_titles(
    deliverable_pptx_path: Path,
    run_pptx_inspector: Callable[[Path, bool], Dict],
) -> None:
    info = _inspect(run_pptx_inspector, deliverable_pptx_path)
    assert not info["duplicate_titles"], f"Duplicate slide titles found: {info['duplicate_titles']}"


@pytest.mark.tier2
def test_f7_t2_05_pptx_visual_render_non_blank_slides(
    deliverable_pptx_path: Path,
    run_pptx_inspector: Callable[[Path, bool], Dict],
) -> None:
    info = _inspect(run_pptx_inspector, deliverable_pptx_path, render=True)
    rc = info.get("render_check") or {}
    if rc.get("render_available"):
        assert rc["rendered_slides"] == info["slide_count"]
        assert not rc["blank_slides"], f"Blank slides detected: {rc['blank_slides']}"
        assert rc["extracted_text_pages"] >= 6
    else:
        # Even if PowerPoint COM is headless-blocked, verify every slide has multiple shapes and readable text
        assert all(len(s["shapes"]) >= 2 and len(s["all_text"]) >= 20 for s in info["slides"])
