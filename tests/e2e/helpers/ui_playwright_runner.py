"""Standalone Playwright runner (executed under E2E_PLAYWRIGHT_PYTHON) emitting JSON results."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List


def _collect_listeners(page: Any, record: Dict[str, Any]) -> None:
    def on_console(msg: Any) -> None:
        if msg.type == "error":
            record["console_errors"].append(msg.text)

    def on_pageerror(err: Any) -> None:
        record["page_errors"].append(str(err))

    def on_response(resp: Any) -> None:
        if resp.status >= 400:
            record["http_errors"].append({"url": resp.url, "status": resp.status})

    page.on("console", on_console)
    page.on("pageerror", on_pageerror)
    page.on("response", on_response)


def _run_legacy_index(page: Any, api_url: str, record: Dict[str, Any]) -> None:
    page.goto(f"{api_url}/", wait_until="domcontentloaded", timeout=30000)
    page.wait_for_selector("#cameraSelect option", state="attached", timeout=15000)
    page.wait_for_function(
        "() => { const el = document.querySelector('#kpiVisitors'); return el && el.textContent.trim() !== '—' && el.textContent.trim() !== ''; }",
        timeout=15000,
    )

    options_count = page.locator("#cameraSelect option").count()
    kpi_visitors = page.locator("#kpiVisitors").inner_text().strip()
    cam_title = page.locator("#camTitle").inner_text().strip()

    # Toggle heatmap view and back to video
    if page.locator("#btnViewHeatmap").count() > 0:
        page.locator("#btnViewHeatmap").click()
        page.wait_for_timeout(300)
        heatmap_src = page.locator("#demoHeatmap").get_attribute("src") or ""
    else:
        heatmap_src = ""

    if page.locator("#btnViewVideo").count() > 0:
        page.locator("#btnViewVideo").click()
        page.wait_for_timeout(300)

    # Switch camera if more than 1 option
    switched_title = cam_title
    if options_count >= 2:
        second_val = page.locator("#cameraSelect option").nth(1).get_attribute("value")
        if second_val:
            page.select_option("#cameraSelect", second_val)
            page.wait_for_timeout(800)
            switched_title = page.locator("#camTitle").inner_text().strip()

    chart_boxes: Dict[str, Any] = {}
    for cid in ("#timelineChart", "#hourlyChart", "#consumptionChart"):
        loc = page.locator(cid)
        box = loc.bounding_box() if loc.count() > 0 else None
        chart_boxes[cid] = box

    record["data"] = {
        "options_count": options_count,
        "kpi_visitors": kpi_visitors,
        "cam_title": cam_title,
        "switched_title": switched_title,
        "heatmap_src": heatmap_src,
        "chart_boxes": chart_boxes,
    }


def _run_saas_dashboard_and_recharts(page: Any, ui_url: str, record: Dict[str, Any]) -> None:
    page.goto(ui_url, wait_until="domcontentloaded", timeout=30000)
    # Wait for Recharts SVG or primary dashboard text to render
    page.wait_for_selector("svg.recharts-surface", timeout=25000)
    page.wait_for_timeout(1000)

    surfaces = page.locator("svg.recharts-surface")
    surface_count = surfaces.count()
    surface_details: List[Dict[str, Any]] = []
    for i in range(surface_count):
        s = surfaces.nth(i)
        box = s.bounding_box()
        shapes_count = s.locator("path, rect, circle, line").count()
        surface_details.append({"index": i, "box": box, "shapes_count": shapes_count})

    body_text = page.locator("body").inner_text()
    record["data"] = {
        "surface_count": surface_count,
        "surfaces": surface_details,
        "body_length": len(body_text.strip()),
        "body_snippet": body_text[:1000],
    }


def _click_first_matching(page: Any, patterns: List[str]) -> bool:
    for pat in patterns:
        loc = page.get_by_role("button", name=re.compile(pat, re.IGNORECASE))
        if loc.count() > 0 and loc.first.is_visible():
            loc.first.click()
            return True
        loc_tab = page.get_by_role("tab", name=re.compile(pat, re.IGNORECASE))
        if loc_tab.count() > 0 and loc_tab.first.is_visible():
            loc_tab.first.click()
            return True
        loc_link = page.get_by_role("link", name=re.compile(pat, re.IGNORECASE))
        if loc_link.count() > 0 and loc_link.first.is_visible():
            loc_link.first.click()
            return True
    return False


def _switch_to_cafe_camera_or_mode(page: Any) -> bool:
    # Try select elements containing store_aisle / cafe option
    selects = page.locator("select")
    for i in range(selects.count()):
        sel = selects.nth(i)
        opts = sel.locator("option")
        for j in range(opts.count()):
            val = (opts.nth(j).get_attribute("value") or "").lower()
            txt = opts.nth(j).inner_text().lower()
            if "store_aisle" in val or "cafe" in val or "kafe" in txt or "cafe" in txt:
                if val:
                    sel.select_option(val)
                    return True
    # Otherwise try button/tab for Cafe/Kafe or store_aisle
    return _click_first_matching(page, [r"kafe|cafe", r"store_aisle", r"Kamera 2"])


def _run_saas_mode_switch_and_pos_upload(
    page: Any,
    ui_url: str,
    csv_path: str,
    record: Dict[str, Any],
) -> None:
    page.goto(ui_url, wait_until="domcontentloaded", timeout=30000)
    page.wait_for_selector("svg.recharts-surface", timeout=25000)
    page.wait_for_timeout(800)

    switched = _switch_to_cafe_camera_or_mode(page)
    page.wait_for_timeout(1200)
    cafe_body = page.locator("body").inner_text()

    # Navigate to POS / CSV Upload tab or section if present
    _click_first_matching(page, [r"POS.*Yükle|POS.*Upload|CSV", r"POS", r"Yükle|Upload"])
    page.wait_for_timeout(500)

    uploaded = False
    upload_status = None
    file_inputs = page.locator('input[type="file"]')
    target_input = None
    for i in range(file_inputs.count()):
        accept = (file_inputs.nth(i).get_attribute("accept") or "").lower()
        if ".csv" in accept or "csv" in accept or file_inputs.count() == 1:
            target_input = file_inputs.nth(i)
            break
    if target_input is None and file_inputs.count() > 0:
        target_input = file_inputs.first

    if target_input is not None:
        with page.expect_response(
            lambda r: "/api/v1/pos/upload" in r.url and r.request.method == "POST",
            timeout=15000,
        ) as resp_info:
            target_input.set_input_files(csv_path)
            # Click an explicit upload submit button if uploading didn't auto-submit
            _click_first_matching(page, [r"CSV.*Yükle|POS.*Yükle|Yükle|Upload|Gönder|Submit"])
        resp = resp_info.value
        upload_status = resp.status
        uploaded = resp.status in (200, 201)
        page.wait_for_timeout(1000)

    after_upload_body = page.locator("body").inner_text()
    record["data"] = {
        "switched_to_cafe": switched,
        "cafe_body_snippet": cafe_body[:1500],
        "csv_uploaded": uploaded,
        "upload_status": upload_status,
        "after_upload_snippet": after_upload_body[:1500],
    }


def _find_polygon_canvas_or_svg(page: Any) -> Any:
    canvases = page.locator("canvas")
    for i in range(canvases.count()):
        c = canvases.nth(i)
        box = c.bounding_box()
        if box and box["width"] >= 150 and box["height"] >= 100:
            return c, box
    svgs = page.locator("svg:not(.recharts-surface)")
    for i in range(svgs.count()):
        s = svgs.nth(i)
        box = s.bounding_box()
        if box and box["width"] >= 150 and box["height"] >= 100:
            return s, box
    return None, None


def _run_saas_polygon_draw_save_reload(
    page: Any,
    ui_url: str,
    zone_name: str,
    record: Dict[str, Any],
) -> None:
    page.goto(ui_url, wait_until="domcontentloaded", timeout=30000)
    page.wait_for_timeout(1000)

    # Open polygon editor tab/section if not already visible
    _click_first_matching(page, [r"Poligon|Polygon|Bölge.*Çiz|Bölgeler|Zone.*Editor|Zones"])
    page.wait_for_timeout(1000)

    surface, box = _find_polygon_canvas_or_svg(page)
    if surface is None or box is None:
        record["data"] = {"found_surface": False, "saved": False, "persisted_after_reload": False}
        return

    # Optional: enter zone name if there is a visible text input for zone name
    name_inputs = page.locator('input[type="text"], input:not([type])')
    for i in range(name_inputs.count()):
        inp = name_inputs.nth(i)
        if not inp.is_visible():
            continue
        ph = (inp.get_attribute("placeholder") or "").lower()
        aria = (inp.get_attribute("aria-label") or "").lower()
        if any(k in ph or k in aria for k in ("bölge", "bolge", "zone", "reyon", "masa", "ad", "name")):
            inp.fill(zone_name)
            break

    # Start drawing mode if there is an explicit Draw/New Zone button
    _click_first_matching(page, [r"Yeni.*Bölge|Yeni.*Poligon|Çizim.*Başlat|Draw|Add.*Zone|New.*Zone"])
    page.wait_for_timeout(300)

    # Click 4 points inside canvas bounding box
    pts = [
        (box["x"] + box["width"] * 0.25, box["y"] + box["height"] * 0.25),
        (box["x"] + box["width"] * 0.55, box["y"] + box["height"] * 0.25),
        (box["x"] + box["width"] * 0.55, box["y"] + box["height"] * 0.65),
        (box["x"] + box["width"] * 0.25, box["y"] + box["height"] * 0.65),
    ]
    for px, py in pts:
        page.mouse.click(px, py)
        page.wait_for_timeout(150)

    # Complete polygon if there is a Finish/Add button
    _click_first_matching(page, [r"Poligonu.*Tamamla|Bölgeyi.*Ekle|Tamamla|Finish|Complete|Add"])
    page.wait_for_timeout(300)

    # Save zones to backend (PUT /api/v1/cameras/*/zones)
    save_status = None
    saved = False
    try:
        with page.expect_response(
            lambda r: "/zones" in r.url and r.request.method == "PUT",
            timeout=15000,
        ) as resp_info:
            clicked = _click_first_matching(page, [r"Bölgeleri.*Kaydet|Poligon.*Kaydet|Kaydet|Save"])
            if not clicked:
                raise RuntimeError("No Save button found")
        resp = resp_info.value
        save_status = resp.status
        saved = resp.status == 200
    except Exception as exc:
        record["data"] = {
            "found_surface": True,
            "saved": False,
            "save_error": str(exc),
            "persisted_after_reload": False,
        }
        return

    page.wait_for_timeout(500)
    page.reload(wait_until="domcontentloaded", timeout=30000)
    page.wait_for_timeout(1200)
    _click_first_matching(page, [r"Poligon|Polygon|Bölge.*Çiz|Bölgeler|Zone.*Editor|Zones"])
    page.wait_for_timeout(800)

    body_after_reload = page.locator("body").inner_text()
    persisted = zone_name.lower() in body_after_reload.lower()

    record["data"] = {
        "found_surface": True,
        "canvas_box": box,
        "saved": saved,
        "save_status": save_status,
        "persisted_after_reload": persisted,
        "body_snippet": body_after_reload[:1500],
    }


def _run_saas_zone_reset(page: Any, ui_url: str, record: Dict[str, Any]) -> None:
    page.goto(ui_url, wait_until="domcontentloaded", timeout=30000)
    page.wait_for_timeout(1000)
    _click_first_matching(page, [r"Poligon|Polygon|Bölge.*Çiz|Bölgeler|Zone.*Editor|Zones"])
    page.wait_for_timeout(800)

    reset_ok = False
    reset_status = None
    try:
        with page.expect_response(
            lambda r: "/zones/reset" in r.url and r.request.method == "POST",
            timeout=15000,
        ) as resp_info:
            clicked = _click_first_matching(page, [r"Varsayılan|Sıfırla|Reset"])
            if not clicked:
                raise RuntimeError("No Reset button found")
        resp = resp_info.value
        reset_status = resp.status
        reset_ok = resp.status == 200
    except Exception as exc:
        record["data"] = {"reset_ok": False, "reset_error": str(exc)}
        return

    page.wait_for_timeout(500)
    page.reload(wait_until="domcontentloaded", timeout=30000)
    page.wait_for_timeout(1000)
    record["data"] = {
        "reset_ok": reset_ok,
        "reset_status": reset_status,
        "body_snippet": page.locator("body").inner_text()[:1200],
    }


def _run_saas_negative_and_responsive(
    page: Any,
    ui_url: str,
    bad_file_path: str,
    record: Dict[str, Any],
) -> None:
    # 1. Invalid <3 point polygon attempt
    page.goto(ui_url, wait_until="domcontentloaded", timeout=30000)
    page.wait_for_timeout(1000)
    _click_first_matching(page, [r"Poligon|Polygon|Bölge.*Çiz|Bölgeler|Zone.*Editor|Zones"])
    page.wait_for_timeout(800)

    put_sent_for_2_pts = False
    surface, box = _find_polygon_canvas_or_svg(page)
    if surface is not None and box is not None:
        _click_first_matching(page, [r"Yeni.*Bölge|Yeni.*Poligon|Çizim.*Başlat|Draw|Add.*Zone|New.*Zone"])
        page.wait_for_timeout(200)
        page.mouse.click(box["x"] + box["width"] * 0.2, box["y"] + box["height"] * 0.2)
        page.mouse.click(box["x"] + box["width"] * 0.4, box["y"] + box["height"] * 0.4)
        page.wait_for_timeout(200)
        put_before = len([e for e in record["http_errors"] if "/zones" in e["url"]])
        _click_first_matching(page, [r"Poligonu.*Tamamla|Bölgeyi.*Ekle|Tamamla|Finish|Complete|Bölgeleri.*Kaydet|Kaydet|Save"])
        page.wait_for_timeout(600)
        put_after = len([e for e in record["http_errors"] if "/zones" in e["url"]])
        put_sent_for_2_pts = put_after > put_before

    poly_warning_text = page.locator("body").inner_text()

    # 2. Invalid non-CSV upload in UI
    _click_first_matching(page, [r"POS.*Yükle|POS.*Upload|CSV", r"POS", r"Yükle|Upload"])
    page.wait_for_timeout(400)
    bad_upload_handled = False
    file_inputs = page.locator('input[type="file"]')
    if file_inputs.count() > 0:
        file_inputs.first.set_input_files(bad_file_path)
        _click_first_matching(page, [r"CSV.*Yükle|POS.*Yükle|Yükle|Upload|Gönder|Submit"])
        page.wait_for_timeout(1200)
        bad_upload_handled = len(page.locator("body").inner_text().strip()) > 20

    # 3. Responsive viewport checks (desktop 1440x900 + mobile 390x844)
    page.set_viewport_size({"width": 1440, "height": 900})
    page.goto(ui_url, wait_until="domcontentloaded", timeout=30000)
    page.wait_for_timeout(800)
    desktop_metrics = page.evaluate(
        "() => ({ scrollWidth: document.documentElement.scrollWidth, innerWidth: window.innerWidth, textLen: document.body.innerText.trim().length })"
    )

    page.set_viewport_size({"width": 390, "height": 844})
    page.wait_for_timeout(600)
    mobile_metrics = page.evaluate(
        "() => ({ scrollWidth: document.documentElement.scrollWidth, innerWidth: window.innerWidth, textLen: document.body.innerText.trim().length })"
    )

    record["data"] = {
        "put_4xx_for_2_pts": put_sent_for_2_pts,
        "poly_body_snippet": poly_warning_text[:1000],
        "bad_upload_handled": bad_upload_handled,
        "desktop_metrics": desktop_metrics,
        "mobile_metrics": mobile_metrics,
    }


def _run_saas_error_boundary(page: Any, ui_url: str, record: Dict[str, Any]) -> None:
    page.goto(ui_url, wait_until="domcontentloaded", timeout=30000)
    page.wait_for_timeout(1200)
    body_text = page.locator("body").inner_text().strip()
    record["data"] = {
        "body_length": len(body_text),
        "body_snippet": body_text[:800],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run opaque-box Playwright UI scenarios and emit JSON.")
    parser.add_argument(
        "--scenario",
        required=True,
        choices=[
            "legacy_index",
            "saas_dashboard_and_recharts",
            "saas_mode_switch_and_pos_upload",
            "saas_polygon_draw_save_reload",
            "saas_zone_reset",
            "saas_negative_and_responsive",
            "saas_error_boundary",
        ],
    )
    parser.add_argument("--ui-url", default="http://127.0.0.1:3000")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument("--csv-path", default="")
    parser.add_argument("--bad-file-path", default="")
    parser.add_argument("--zone-name", default="Test Reyon")
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args()

    from playwright.sync_api import sync_playwright

    record: Dict[str, Any] = {
        "scenario": args.scenario,
        "console_errors": [],
        "page_errors": [],
        "http_errors": [],
        "data": {},
    }

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, args=["--disable-gpu"])
        context = browser.new_context(viewport={"width": 1440, "height": 900})
        page = context.new_page()
        _collect_listeners(page, record)
        try:
            if args.scenario == "legacy_index":
                _run_legacy_index(page, args.api_url.rstrip("/"), record)
            elif args.scenario == "saas_dashboard_and_recharts":
                _run_saas_dashboard_and_recharts(page, args.ui_url.rstrip("/"), record)
            elif args.scenario == "saas_mode_switch_and_pos_upload":
                _run_saas_mode_switch_and_pos_upload(page, args.ui_url.rstrip("/"), args.csv_path, record)
            elif args.scenario == "saas_polygon_draw_save_reload":
                _run_saas_polygon_draw_save_reload(page, args.ui_url.rstrip("/"), args.zone_name, record)
            elif args.scenario == "saas_zone_reset":
                _run_saas_zone_reset(page, args.ui_url.rstrip("/"), record)
            elif args.scenario == "saas_negative_and_responsive":
                _run_saas_negative_and_responsive(page, args.ui_url.rstrip("/"), args.bad_file_path, record)
            elif args.scenario == "saas_error_boundary":
                _run_saas_error_boundary(page, args.ui_url, record)
        finally:
            context.close()
            browser.close()

    payload = json.dumps(record, ensure_ascii=False, indent=2)
    if args.out_json:
        Path(args.out_json).write_text(payload, encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
