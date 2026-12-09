"""Standalone CLI script (executed under E2E_PPTX_PYTHON) to inspect a .pptx deck and emit JSON."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Dict, List

PLACEHOLDER_PATTERNS = [
    r"\bTODO\b",
    r"\bTBD\b",
    r"\bFIXME\b",
    r"\bPLACEHOLDER\b",
    r"lorem\s+ipsum",
    r"\[insert\b",
]

SECRET_PATTERNS = [
    r"nvapi-[A-Za-z0-9_-]{10,}",
    r"gsk_[A-Za-z0-9_-]{10,}",
    r"sk-[A-Za-z0-9_-]{16,}",
    r"ghp_[A-Za-z0-9_-]{16,}",
    r"AIza[0-9A-Za-z_-]{20,}",
    r"OPENAI_API_KEY\s*=",
    r"GROQ_API_KEY\s*=",
    r"NVIDIA_API_KEY\s*=",
]

TURKISH_CHARS = set("çğıöşüÇĞİÖŞÜ")


def _extract_shape_text(shape: Any) -> str:
    parts: List[str] = []
    if getattr(shape, "has_text_frame", False) and shape.text_frame is not None:
        txt = shape.text_frame.text.strip()
        if txt:
            parts.append(txt)
    if getattr(shape, "has_table", False) and shape.table is not None:
        for row in shape.table.rows:
            for cell in row.cells:
                ct = cell.text.strip()
                if ct:
                    parts.append(ct)
    # Recurse into group shapes if present
    if getattr(shape, "shapes", None) is not None:
        for child in shape.shapes:
            sub = _extract_shape_text(child)
            if sub:
                parts.append(sub)
    return "\n".join(parts)


def _run_render_check(pptx_path: Path, expected_slides: int) -> Dict[str, Any]:
    """Optional PowerPoint COM -> PDF -> PyMuPDF/Pillow non-blank slide render check."""
    result: Dict[str, Any] = {
        "render_attempted": True,
        "render_available": False,
        "rendered_slides": 0,
        "blank_slides": [],
        "extracted_text_pages": 0,
        "render_error": None,
    }
    try:
        import numpy as np
        import pymupdf
        import win32com.client  # pywin32
        from PIL import Image
    except Exception as exc:
        result["render_error"] = f"Missing render dependency: {exc}"
        return result

    tmp_dir = Path(tempfile.mkdtemp(prefix="rv_pptx_render_"))
    pdf_path = tmp_dir / "deck.pdf"
    ppt_app = None
    presentation = None
    try:
        ppt_app = win32com.client.DispatchEx("PowerPoint.Application")
        # Keep headless/minimized where allowed
        try:
            ppt_app.Visible = 1
        except Exception:
            pass
        presentation = ppt_app.Presentations.Open(str(pptx_path.resolve()), ReadOnly=True, Untitled=False, WithWindow=False)
        presentation.SaveAs(str(pdf_path.resolve()), 32)  # 32 = ppSaveAsPDF
    except Exception as exc:
        result["render_error"] = f"PowerPoint COM export failed: {exc}"
        return result
    finally:
        try:
            if presentation is not None:
                presentation.Close()
        except Exception:
            pass
        try:
            if ppt_app is not None:
                ppt_app.Quit()
        except Exception:
            pass

    try:
        if not pdf_path.exists():
            result["render_error"] = "Exported PDF missing"
            return result
        doc = pymupdf.open(str(pdf_path))
        result["render_available"] = True
        result["rendered_slides"] = len(doc)
        for i, page in enumerate(doc):
            if page.get_text("text").strip():
                result["extracted_text_pages"] += 1
            pix = page.get_pixmap(dpi=72)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            arr = np.asarray(img)
            # Check non-blank variance
            std_val = float(arr.std())
            if std_val < 1.0:
                result["blank_slides"].append(i + 1)
        doc.close()
    except Exception as exc:
        result["render_error"] = f"PyMuPDF inspection failed: {exc}"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return result


def inspect_pptx(pptx_path: Path, render_check: bool = False) -> Dict[str, Any]:
    report: Dict[str, Any] = {
        "path": str(pptx_path),
        "file_exists": pptx_path.exists(),
        "file_size_bytes": pptx_path.stat().st_size if pptx_path.exists() else 0,
        "is_valid_zip": False,
        "slide_count": 0,
        "slide_width_emu": 0,
        "slide_height_emu": 0,
        "slides": [],
        "all_text_combined": "",
        "turkish_chars_found": [],
        "placeholders_found": [],
        "secrets_found": [],
        "duplicate_titles": [],
        "out_of_bounds_shapes": [],
        "render_check": None,
    }

    if not pptx_path.exists() or report["file_size_bytes"] == 0:
        return report

    report["is_valid_zip"] = zipfile.is_zipfile(pptx_path)
    if not report["is_valid_zip"]:
        return report

    from pptx import Presentation

    prs = Presentation(str(pptx_path))
    slide_w = int(prs.slide_width)
    slide_h = int(prs.slide_height)
    report["slide_width_emu"] = slide_w
    report["slide_height_emu"] = slide_h
    report["slide_count"] = len(prs.slides)

    # Small tolerance (~0.15 inch = 137160 EMU) for decorative bleed shapes
    tol = 180000
    all_texts: List[str] = []
    seen_titles: Dict[str, List[int]] = {}

    for idx, slide in enumerate(prs.slides, start=1):
        title = ""
        if slide.shapes.title is not None and slide.shapes.title.has_text_frame:
            title = slide.shapes.title.text_frame.text.strip()

        slide_texts: List[str] = []
        shapes_meta: List[Dict[str, Any]] = []

        for shape in slide.shapes:
            txt = _extract_shape_text(shape)
            if txt:
                slide_texts.append(txt)
                if not title and shape.top < slide_h * 0.25:
                    title = txt.splitlines()[0].strip()

            left = int(getattr(shape, "left", 0) or 0)
            top = int(getattr(shape, "top", 0) or 0)
            width = int(getattr(shape, "width", 0) or 0)
            height = int(getattr(shape, "height", 0) or 0)
            right = left + width
            bottom = top + height

            oob = False
            if txt:
                if width <= 0 or height <= 0:
                    oob = True
                elif left < -tol or top < -tol or right > slide_w + tol or bottom > slide_h + tol:
                    oob = True

            if oob:
                report["out_of_bounds_shapes"].append(
                    {
                        "slide": idx,
                        "name": getattr(shape, "name", ""),
                        "left": left,
                        "top": top,
                        "width": width,
                        "height": height,
                        "slide_width": slide_w,
                        "slide_height": slide_h,
                    }
                )

            shapes_meta.append(
                {
                    "name": getattr(shape, "name", ""),
                    "left": left,
                    "top": top,
                    "width": width,
                    "height": height,
                    "has_text": bool(txt),
                    "text": txt,
                    "out_of_bounds": oob,
                }
            )

        notes_text = ""
        try:
            if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
                notes_text = slide.notes_slide.notes_text_frame.text.strip()
        except Exception:
            notes_text = ""

        combined_slide_text = "\n".join(slide_texts + ([notes_text] if notes_text else []))
        all_texts.append(combined_slide_text)

        norm_title = re.sub(r"\s+", " ", title.strip().lower())
        if norm_title:
            seen_titles.setdefault(norm_title, []).append(idx)

        report["slides"].append(
            {
                "index": idx,
                "title": title,
                "texts": slide_texts,
                "all_text": "\n".join(slide_texts),
                "notes": notes_text,
                "shapes": shapes_meta,
            }
        )

    combined_all = "\n".join(all_texts)
    report["all_text_combined"] = combined_all
    report["turkish_chars_found"] = sorted({ch for ch in combined_all if ch in TURKISH_CHARS})

    for pat in PLACEHOLDER_PATTERNS:
        matches = re.findall(pat, combined_all, flags=re.IGNORECASE)
        if matches:
            report["placeholders_found"].extend(matches)

    for pat in SECRET_PATTERNS:
        matches = re.findall(pat, combined_all)
        if matches:
            report["secrets_found"].append(pat)

    report["duplicate_titles"] = [
        {"title": t, "slides": slides} for t, slides in seen_titles.items() if len(slides) > 1
    ]

    if render_check:
        report["render_check"] = _run_render_check(pptx_path, report["slide_count"])

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect a .pptx pitch deck and emit JSON diagnostics.")
    parser.add_argument("--pptx", required=True, help="Path to the .pptx file to inspect.")
    parser.add_argument("--out-json", default=None, help="Optional path to write JSON output.")
    parser.add_argument("--render-check", action="store_true", help="Attempt PowerPoint COM + PyMuPDF visual check.")
    args = parser.parse_args()

    result = inspect_pptx(Path(args.pptx), render_check=args.render_check)
    payload = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out_json:
        Path(args.out_json).write_text(payload, encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
