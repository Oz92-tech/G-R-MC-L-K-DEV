"""Build the Turkish Entrepreneurship Pitch Deck for Retail Vision AI.

Generates a 9-slide 16:9 widescreen presentation (13.333" x 7.5") at:
    deliverables/Retail_Vision_AI_Pitch_Deck.pptx

Charts and architecture diagrams are rendered at 300 DPI via matplotlib into an
OS temporary directory (tempfile.TemporaryDirectory) and embedded at exact
aspect ratios so no stray PNG artifacts remain in the repository.

Run with global Python 3.12:
    python scripts/build_pitch_deck.py
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

# ---------------------------------------------------------------------------
# Typography & Palette (Dark Navy / Slate Executive SaaS Theme)
# ---------------------------------------------------------------------------
FONT_MAIN = "Segoe UI"
FONT_MONO = "Consolas"

BG_NAVY = RGBColor(0x0B, 0x11, 0x20)        # #0B1120
CARD_DARK = RGBColor(0x11, 0x18, 0x27)      # #111827
CARD_ELEVATED = RGBColor(0x1E, 0x29, 0x3B)  # #1E293B
CARD_EMERALD = RGBColor(0x0D, 0x28, 0x22)   # #0D2822
CARD_CYAN = RGBColor(0x0B, 0x25, 0x33)      # #0B2533
CARD_AMBER = RGBColor(0x2A, 0x1E, 0x0B)     # #2A1E0B
CARD_RED = RGBColor(0x2B, 0x14, 0x18)       # #2B1418

BORDER_SLATE = RGBColor(0x33, 0x41, 0x55)   # #334155
ACCENT_EMERALD = RGBColor(0x10, 0xB9, 0x81) # #10B981
ACCENT_CYAN = RGBColor(0x06, 0xB6, 0xD4)    # #06B6D4
ACCENT_AMBER = RGBColor(0xF5, 0x9E, 0x0B)   # #F59E0B
ACCENT_RED = RGBColor(0xEF, 0x44, 0x44)     # #EF4444

TEXT_WHITE = RGBColor(0xF8, 0xFA, 0xFC)     # #F8FAFC
TEXT_BODY = RGBColor(0xE2, 0xE8, 0xF0)      # #E2E8F0
TEXT_MUTED = RGBColor(0x94, 0xA3, 0xB8)     # #94A3B8
TEXT_DIM = RGBColor(0x64, 0x74, 0x8B)       # #64748B
TEXT_EMERALD_LT = RGBColor(0x6E, 0xE7, 0xB7)# #6EE7B7
TEXT_CYAN_LT = RGBColor(0x67, 0xE8, 0xF9)   # #67E8F9
TEXT_AMBER_LT = RGBColor(0xFC, 0xD3, 0x4D)  # #FCD34D
TEXT_RED_LT = RGBColor(0xFC, 0xA5, 0xA5)    # #FCA5A5

# Matplotlib hex equivalents
HEX_BG = "#0B1120"
HEX_CARD = "#111827"
HEX_ELEVATED = "#1E293B"
HEX_BORDER = "#334155"
HEX_EMERALD = "#10B981"
HEX_CYAN = "#06B6D4"
HEX_AMBER = "#F59E0B"
HEX_RED = "#EF4444"
HEX_WHITE = "#F8FAFC"
HEX_BODY = "#E2E8F0"
HEX_MUTED = "#94A3B8"

TOTAL_SLIDES = 9

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Segoe UI", "Calibri", "Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# ---------------------------------------------------------------------------
# Project Paths & Data Loading
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
ANALYTICS_JSON_PATH = REPO_ROOT / "data" / "processed" / "grocery_main_analytics.json"
HEATMAP_IMG_PATH = REPO_ROOT / "data" / "processed" / "heatmap_grocery_main.png"
OUTPUT_PPTX_PATH = REPO_ROOT / "deliverables" / "Retail_Vision_AI_Pitch_Deck.pptx"


def load_analytics_data() -> dict:
    with ANALYTICS_JSON_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def tr_decimal(val: float, decimals: int = 1) -> str:
    return f"{val:.{decimals}f}".replace(".", ",")


# ---------------------------------------------------------------------------
# Matplotlib High-DPI Chart & Diagram Generators (300 DPI)
# ---------------------------------------------------------------------------
def build_architecture_diagram(out_path: Path, width_in: float, height_in: float) -> None:
    fig, ax = plt.subplots(figsize=(width_in, height_in), dpi=300)
    fig.patch.set_facecolor(HEX_BG)
    ax.set_facecolor(HEX_BG)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 22)
    ax.axis("off")

    nodes = [
        {
            "x": 0.8,
            "w": 17.0,
            "title": "1. VERİ KAYNAĞI",
            "body": "Mevcut CCTV / NVR\n& MP4 Video Akışı\n(₺0 Ek Donanım)",
            "edge": "#64748B",
            "fill": "#111827",
            "title_c": "#94A3B8",
        },
        {
            "x": 21.1,
            "w": 18.2,
            "title": "2. EDGE CV MOTORU",
            "body": "YOLO11n + YOLO-World\nByteTrack & PolygonZone\n(60+ FPS / RTX 5060)",
            "edge": HEX_CYAN,
            "fill": "#0B2533",
            "title_c": "#67E8F9",
        },
        {
            "x": 42.6,
            "w": 17.5,
            "title": "3. KVKK GİZLİLİK",
            "body": "Privacy-by-Design\nÜst %28 Gaussian Blur\n(RAM'de Anlık İmha)",
            "edge": HEX_EMERALD,
            "fill": "#0D2822",
            "title_c": "#6EE7B7",
        },
        {
            "x": 63.4,
            "w": 17.5,
            "title": "4. BACKEND & POS",
            "body": "FastAPI + SQLite WAL\nPOS CSV Yükleme\n& CV-POS Füzyonu",
            "edge": HEX_AMBER,
            "fill": "#2A1E0B",
            "title_c": "#FCD34D",
        },
        {
            "x": 84.2,
            "w": 15.0,
            "title": "5. SAAS ARAYÜZ",
            "body": "Next.js + Recharts\nPoligon Editörü\n& Kafe/Market Paneli",
            "edge": HEX_EMERALD,
            "fill": "#111827",
            "title_c": "#6EE7B7",
        },
    ]

    for idx, n in enumerate(nodes):
        box = FancyBboxPatch(
            (n["x"], 2.0),
            n["w"],
            18.0,
            boxstyle="round,pad=0.35,rounding_size=1.1",
            facecolor=n["fill"],
            edgecolor=n["edge"],
            linewidth=1.8,
        )
        ax.add_patch(box)

        cx = n["x"] + n["w"] / 2.0
        # Top pill header inside box
        ax.text(
            cx,
            16.6,
            n["title"],
            ha="center",
            va="center",
            fontsize=8.8,
            fontweight="bold",
            color=n["title_c"],
        )
        # Subtle divider line
        ax.plot(
            [n["x"] + 1.2, n["x"] + n["w"] - 1.2],
            [14.2, 14.2],
            color=n["edge"],
            alpha=0.45,
            linewidth=1.0,
        )
        ax.text(
            cx,
            8.2,
            n["body"],
            ha="center",
            va="center",
            fontsize=8.3,
            color=HEX_WHITE,
            linespacing=1.45,
        )

        if idx < len(nodes) - 1:
            x_start = n["x"] + n["w"] + 0.55
            x_end = nodes[idx + 1]["x"] - 0.55
            ax.annotate(
                "",
                xy=(x_end, 11.0),
                xytext=(x_start, 11.0),
                arrowprops=dict(
                    arrowstyle="-|>,head_width=0.45,head_length=0.55",
                    color=HEX_CYAN,
                    lw=2.0,
                ),
            )

    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.05, facecolor=HEX_BG)
    plt.close(fig)


def build_funnel_chart(
    out_path: Path, funnel: dict, width_in: float, height_in: float
) -> None:
    fig, ax = plt.subplots(figsize=(width_in, height_in), dpi=300)
    fig.patch.set_facecolor(HEX_CARD)
    ax.set_facecolor(HEX_CARD)

    stages = [
        "Mağaza Girişi",
        "Bölge / Reyon İlgisi",
        "Kasa Erişimi",
        "Satın Alma (POS)",
    ]
    values = [
        int(funnel["store_entry"]),
        int(funnel["zone_engaged"]),
        int(funnel["checkout_reached"]),
        int(funnel["purchased"]),
    ]
    base = max(values[0], 1)
    colors = [HEX_CYAN, "#3B82F6", HEX_AMBER, HEX_EMERALD]

    y_pos = [3, 2, 1, 0]
    bars = ax.barh(y_pos, values, height=0.56, color=colors, edgecolor="none", zorder=3)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(stages, fontsize=9.5, fontweight="bold", color=HEX_BODY)
    ax.set_xlim(0, base * 1.34)
    ax.xaxis.grid(True, linestyle="--", alpha=0.2, color=HEX_MUTED, zorder=0)
    ax.set_axisbelow(True)

    for spine in ["top", "right", "bottom"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color(HEX_BORDER)
    ax.tick_params(axis="x", colors=HEX_MUTED, labelsize=8.5)
    ax.tick_params(axis="y", length=0, pad=6)

    for bar, val in zip(bars, values):
        pct = (val / base) * 100.0
        label = f"{val}  (%{tr_decimal(pct, 1)})"
        ax.text(
            val + base * 0.025,
            bar.get_y() + bar.get_height() / 2.0,
            label,
            va="center",
            ha="left",
            fontsize=9.2,
            fontweight="bold",
            color=HEX_WHITE,
        )

    peak_hr = funnel.get("peak_hour", "18:00")
    ax.set_title(
        f"POS Füzyon Dönüşüm Hunisi (Zirve Saat: {peak_hr})",
        fontsize=10.5,
        fontweight="bold",
        color=HEX_WHITE,
        loc="left",
        pad=10,
    )

    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.10, facecolor=HEX_CARD)
    plt.close(fig)


def build_mrr_projection_chart(out_path: Path, width_in: float, height_in: float) -> None:
    fig, ax1 = plt.subplots(figsize=(width_in, height_in), dpi=300)
    fig.patch.set_facecolor(HEX_CARD)
    ax1.set_facecolor(HEX_CARD)

    months = ["Ay 3", "Ay 6", "Ay 9", "Ay 12", "Ay 18", "Ay 24"]
    customers = [10, 25, 48, 80, 155, 250]
    arpu_try = 2350
    mrr_k = [c * arpu_try / 1000.0 for c in customers]  # in Bin TL

    x = list(range(len(months)))
    bars = ax1.bar(x, mrr_k, width=0.48, color=HEX_EMERALD, alpha=0.88, label="Aylık MRR (Bin ₺)", zorder=3)

    ax1.set_xticks(x)
    ax1.set_xticklabels(months, fontsize=9.5, fontweight="bold", color=HEX_BODY)
    ax1.set_ylabel("Aylık Düzenli Gelir — MRR (Bin ₺)", fontsize=9.5, fontweight="bold", color=HEX_EMERALD)
    # Keep bars in lower ~68% so dual-axis line & labels float cleanly above without collision
    ax1.set_ylim(0, 860)
    ax1.yaxis.grid(True, linestyle="--", alpha=0.22, color=HEX_MUTED, zorder=0)
    ax1.tick_params(axis="y", colors=HEX_MUTED, labelsize=8.8)

    for spine in ["top", "right"]:
        ax1.spines[spine].set_visible(False)
    ax1.spines["left"].set_color(HEX_BORDER)
    ax1.spines["bottom"].set_color(HEX_BORDER)

    for bar, val in zip(bars, mrr_k):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 14,
            f"₺{tr_decimal(val, 0)}B" if val >= 100 else f"₺{tr_decimal(val, 1)}B",
            ha="center",
            va="bottom",
            fontsize=8.4,
            fontweight="bold",
            color="#6EE7B7",
        )

    ax2 = ax1.twinx()
    ax2.plot(
        x,
        customers,
        color=HEX_CYAN,
        marker="o",
        linewidth=2.4,
        markersize=6.5,
        label="Aktif İşletme Sayısı",
        zorder=5,
    )
    ax2.set_ylabel("Aktif İşletme (Abone)", fontsize=9.5, fontweight="bold", color=HEX_CYAN)
    # Offset y2 lower bound so the line remains cleanly above every bar top
    ax2.set_ylim(-65, 295)
    ax2.set_yticks([0, 50, 100, 150, 200, 250])
    ax2.tick_params(axis="y", colors=HEX_CYAN, labelsize=8.8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["right"].set_color(HEX_BORDER)

    for xi, cust in zip(x, customers):
        ax2.annotate(
            f"{cust} şube",
            (xi, cust),
            textcoords="offset points",
            xytext=(0, 9),
            ha="center",
            fontsize=8.2,
            fontweight="bold",
            color="#67E8F9",
        )

    ax1.set_title(
        "24 Aylık MRR ve Abone Büyüme Projeksiyonu (Hedef Senaryo*)",
        fontsize=10.6,
        fontweight="bold",
        color=HEX_WHITE,
        loc="left",
        pad=14,
    )

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(
        h1 + h2,
        l1 + l2,
        loc="upper left",
        frameon=True,
        facecolor=HEX_ELEVATED,
        edgecolor=HEX_BORDER,
        fontsize=8.5,
        labelcolor=HEX_WHITE,
    )

    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.10, facecolor=HEX_CARD)
    plt.close(fig)


def build_tco_comparison_chart(out_path: Path, width_in: float, height_in: float) -> None:
    fig, ax = plt.subplots(figsize=(width_in, height_in), dpi=300)
    fig.patch.set_facecolor(HEX_CARD)
    ax.set_facecolor(HEX_CARD)

    # 1st Year TCO for a 2-camera / 2-entry SME (1 USD = 35 TL)
    vendors = [
        "Dor\n(2×$300 + 24×$150)",
        "V-Count\n(2×$450 + 24×$29)",
        "Retail Vision AI\n(₺0 Donanım + Başlangıç)",
    ]
    hardware_tl = [21000, 31500, 0]
    saas_tl = [126000, 24360, 17880]
    totals = [h + s for h, s in zip(hardware_tl, saas_tl)]
    mults = ["(8,2x)", "(3,1x)", "(Baz Maliyet)"]

    y_pos = [0, 1, 2]
    ax.barh(y_pos, hardware_tl, height=0.52, color=HEX_RED, alpha=0.88, label="Ek Donanım Maliyeti", zorder=3)
    ax.barh(
        y_pos,
        saas_tl,
        left=hardware_tl,
        height=0.52,
        color=[HEX_AMBER, HEX_CYAN, HEX_EMERALD],
        alpha=0.92,
        label="12 Aylık SaaS Aboneliği",
        zorder=3,
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(vendors, fontsize=8.8, fontweight="bold", color=HEX_BODY)
    ax.set_xlim(0, 205000)
    ax.xaxis.grid(True, linestyle="--", alpha=0.2, color=HEX_MUTED, zorder=0)
    ax.tick_params(axis="x", colors=HEX_MUTED, labelsize=8.3)
    ax.tick_params(axis="y", length=0, pad=6)

    for spine in ["top", "right", "bottom"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color(HEX_BORDER)

    for y, tot, mult in zip(y_pos, totals, mults):
        col = "#6EE7B7" if y == 2 else HEX_WHITE
        ax.text(
            tot + 3200,
            y,
            f"₺{tot:,.0f}".replace(",", ".") + f"  {mult}",
            va="center",
            ha="left",
            fontsize=9.0,
            fontweight="bold",
            color=col,
        )

    ax.set_title(
        "1. Yıl Toplam Sahip Olma Maliyeti — TCO (2 Kameralı KOBİ, TL)",
        fontsize=10.2,
        fontweight="bold",
        color=HEX_WHITE,
        loc="left",
        pad=10,
    )
    ax.legend(
        loc="upper right",
        frameon=True,
        facecolor=HEX_ELEVATED,
        edgecolor=HEX_BORDER,
        fontsize=8.2,
        labelcolor=HEX_WHITE,
    )

    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.08, facecolor=HEX_CARD)
    plt.close(fig)


def build_tam_sam_som_chart(out_path: Path, width_in: float, height_in: float) -> None:
    fig, ax = plt.subplots(figsize=(width_in, height_in), dpi=300)
    fig.patch.set_facecolor(HEX_CARD)
    ax.set_facecolor(HEX_CARD)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.text(
        2.0,
        95.0,
        "Türkiye Pazar Büyüklüğü (TAM / SAM / SOM)",
        fontsize=11.0,
        fontweight="bold",
        color=HEX_WHITE,
        va="top",
    )

    tiers = [
        {
            "y": 63.0,
            "h": 24.5,
            "w": 95.0,
            "edge": HEX_CYAN,
            "fill": "#0B2533",
            "tag": "TAM",
            "metric": "4,5 – 4,7M Aktif Girişim (%99,6 KOBİ)",
            "desc": "TÜİK / TOBB Türkiye geneli ticaret & hizmet KOBİ evreni",
            "tag_c": "#67E8F9",
        },
        {
            "y": 33.5,
            "h": 24.5,
            "w": 90.0,
            "edge": "#3B82F6",
            "fill": "#13223D",
            "tag": "SAM",
            "metric": "~290.000 Yeme-İçme + Market Perakende",
            "desc": "NACE 56 (~71B kafe, ~196,4B restoran) & NACE 47",
            "tag_c": "#93C5FD",
        },
        {
            "y": 4.0,
            "h": 24.5,
            "w": 84.0,
            "edge": HEX_EMERALD,
            "fill": "#0D2822",
            "tag": "SOM",
            "metric": "250 – 700 İşletme (24 Ay Hedef)",
            "desc": "Büyükşehirlerdeki CCTV'li kafe/market (%0,1–0,25 pay)",
            "tag_c": "#6EE7B7",
        },
    ]

    for t in tiers:
        box = FancyBboxPatch(
            (2.5, t["y"]),
            t["w"],
            t["h"],
            boxstyle="round,pad=0.35,rounding_size=1.8",
            facecolor=t["fill"],
            edgecolor=t["edge"],
            linewidth=1.8,
        )
        ax.add_patch(box)

        # Left pill for TAM/SAM/SOM
        pill = FancyBboxPatch(
            (4.5, t["y"] + 5.2),
            11.5,
            14.0,
            boxstyle="round,pad=0.25,rounding_size=1.2",
            facecolor=t["edge"],
            edgecolor="none",
            alpha=0.22,
        )
        ax.add_patch(pill)
        ax.text(
            10.25,
            t["y"] + 12.2,
            t["tag"],
            ha="center",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            color=t["tag_c"],
        )

        ax.text(
            18.5,
            t["y"] + 16.0,
            t["metric"],
            ha="left",
            va="center",
            fontsize=9.3,
            fontweight="bold",
            color=HEX_WHITE,
        )
        ax.text(
            18.5,
            t["y"] + 7.4,
            t["desc"],
            ha="left",
            va="center",
            fontsize=8.0,
            color=HEX_BODY,
        )

    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor=HEX_CARD)
    plt.close(fig)


# ---------------------------------------------------------------------------
# python-pptx Low-Level Helpers (Explicit Fonts, Padding, Zero Clipping)
# ---------------------------------------------------------------------------
def set_slide_bg(slide, color: RGBColor = BG_NAVY) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    fill_color: RGBColor,
    border_color: RGBColor | None = None,
    border_pt: float = 1.0,
    rounded: bool = False,
):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        shape.adjustments[0] = 0.04
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    if border_color is not None:
        shape.line.color.rgb = border_color
        shape.line.width = Pt(border_pt)
    else:
        shape.line.fill.background()
    return shape


def add_textbox(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str = "",
    font_size: float = 12,
    bold: bool = False,
    color: RGBColor = TEXT_WHITE,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
    font_name: str = FONT_MAIN,
    margin_lr: float = 0.0,
    margin_tb: float = 0.0,
):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(margin_lr)
    tf.margin_right = Inches(margin_lr)
    tf.margin_top = Inches(margin_tb)
    tf.margin_bottom = Inches(margin_tb)

    if text:
        p = tf.paragraphs[0]
        p.alignment = align
        run = p.add_run()
        run.text = text
        run.font.name = font_name
        run.font.size = Pt(font_size)
        run.font.bold = bold
        run.font.color.rgb = color
    return tb


def add_rich_bullets(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    items: list[tuple[str, str]],
    bullet_char: str = "• ",
    lead_color: RGBColor = TEXT_WHITE,
    body_color: RGBColor = TEXT_BODY,
    font_size: float = 11.5,
    space_after_pt: float = 7.0,
    line_spacing: float = 1.15,
):
    """Add bullets with bold lead-in + regular explanation text."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = Inches(0)
    tf.margin_right = Inches(0)
    tf.margin_top = Inches(0)
    tf.margin_bottom = Inches(0)

    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.space_after = Pt(space_after_pt)
        p.line_spacing = line_spacing

        r_lead = p.add_run()
        r_lead.text = f"{bullet_char}{lead} "
        r_lead.font.name = FONT_MAIN
        r_lead.font.size = Pt(font_size)
        r_lead.font.bold = True
        r_lead.font.color.rgb = lead_color

        if body:
            r_body = p.add_run()
            r_body.text = body
            r_body.font.name = FONT_MAIN
            r_body.font.size = Pt(font_size)
            r_body.font.bold = False
            r_body.font.color.rgb = body_color
    return tb


def add_header_and_footer(
    slide,
    slide_num: int,
    kicker: str,
    title: str,
    subtitle: str,
    kicker_color: RGBColor = ACCENT_EMERALD,
) -> None:
    set_slide_bg(slide, BG_NAVY)

    # Top sleek accent bar
    add_rect(slide, 0.0, 0.0, 4.2, 0.05, ACCENT_EMERALD)
    add_rect(slide, 4.2, 0.0, 9.133, 0.05, ACCENT_CYAN)

    # Header text
    add_textbox(slide, 0.60, 0.24, 10.0, 0.24, kicker, font_size=10, bold=True, color=kicker_color)
    add_textbox(slide, 0.60, 0.46, 12.133, 0.44, title, font_size=23, bold=True, color=TEXT_WHITE)
    add_textbox(slide, 0.60, 0.91, 12.133, 0.30, subtitle, font_size=12, bold=False, color=TEXT_MUTED)

    # Divider line
    add_rect(slide, 0.60, 1.26, 12.133, 0.015, BORDER_SLATE)

    # Footer
    add_rect(slide, 0.60, 6.98, 12.133, 0.01, CARD_ELEVATED)
    add_textbox(
        slide,
        0.60,
        7.05,
        9.0,
        0.28,
        "Retail Vision AI  •  Fiziksel Mağazaların Google Analytics'i",
        font_size=9.5,
        color=TEXT_DIM,
    )
    add_textbox(
        slide,
        10.733,
        7.05,
        2.0,
        0.28,
        f"{slide_num} / {TOTAL_SLIDES}",
        font_size=9.5,
        bold=True,
        color=TEXT_MUTED,
        align=PP_ALIGN.RIGHT,
    )


def add_kpi_card(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    value: str,
    label: str,
    accent: RGBColor,
    bg_color: RGBColor = CARD_DARK,
    val_size: float = 22,
    lbl_size: float = 10,
) -> None:
    add_rect(slide, x, y, w, h, bg_color, border_color=BORDER_SLATE, border_pt=1.0, rounded=True)
    add_rect(slide, x + 0.01, y + 0.01, w - 0.02, 0.05, accent)
    add_textbox(
        slide,
        x + 0.10,
        y + 0.14,
        w - 0.20,
        h * 0.45,
        value,
        font_size=val_size,
        bold=True,
        color=accent,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )
    add_textbox(
        slide,
        x + 0.10,
        y + h * 0.54,
        w - 0.20,
        h * 0.40,
        label,
        font_size=lbl_size,
        bold=False,
        color=TEXT_BODY,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.TOP,
    )


# ---------------------------------------------------------------------------
# Slide Builders (1 through 9)
# ---------------------------------------------------------------------------
def build_slide_1_cover(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, BG_NAVY)

    # Top accent bar
    add_rect(slide, 0.0, 0.0, 4.5, 0.06, ACCENT_EMERALD)
    add_rect(slide, 4.5, 0.0, 8.833, 0.06, ACCENT_CYAN)

    # Left hero zone
    pill = add_rect(slide, 0.65, 0.72, 4.65, 0.36, CARD_EMERALD, border_color=ACCENT_EMERALD, border_pt=1.0, rounded=True)
    add_textbox(
        slide,
        0.75,
        0.74,
        4.45,
        0.32,
        "GİRİŞİMCİLİK YATIRIMCI & JÜRİ SUNUMU",
        font_size=10,
        bold=True,
        color=TEXT_EMERALD_LT,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )

    add_textbox(slide, 0.65, 1.32, 8.1, 0.90, "Retail Vision AI", font_size=44, bold=True, color=TEXT_WHITE)
    add_textbox(
        slide,
        0.65,
        2.26,
        8.1,
        0.52,
        "“Fiziksel Mağazaların Google Analytics'i”",
        font_size=22,
        bold=True,
        color=ACCENT_EMERALD,
    )
    add_textbox(
        slide,
        0.65,
        2.92,
        8.0,
        1.25,
        "Mevcut güvenlik kameralarını (CCTV) sıfır ek donanımla, %100 KVKK 6698 uyumlu akıllı müşteri, reyon ısı haritası ve kafe operasyon analitiğine dönüştüren KOBİ SaaS platformu.",
        font_size=14.5,
        color=TEXT_BODY,
    )

    # Right summary stack card
    add_rect(slide, 9.10, 0.72, 3.63, 3.62, CARD_DARK, border_color=BORDER_SLATE, border_pt=1.2, rounded=True)
    add_rect(slide, 9.11, 0.73, 3.61, 0.06, ACCENT_CYAN)
    add_textbox(
        slide,
        9.30,
        0.92,
        3.23,
        0.30,
        "AŞAMA 2 MVP ÖZETİ",
        font_size=10.5,
        bold=True,
        color=TEXT_CYAN_LT,
    )

    hero_stats = [
        ("₺0", "Ek Donanım & Kablolama", ACCENT_EMERALD),
        ("60+ FPS", "YOLO11 + YOLO-World Motoru", ACCENT_CYAN),
        ("%100", "KVKK 6698 Edge & Yüz Blur", ACCENT_AMBER),
    ]
    for i, (num, desc, col) in enumerate(hero_stats):
        sy = 1.34 + i * 0.95
        add_rect(slide, 9.30, sy, 3.23, 0.80, CARD_ELEVATED, border_color=BORDER_SLATE, border_pt=0.8, rounded=True)
        add_textbox(slide, 9.45, sy + 0.06, 1.35, 0.68, num, font_size=22, bold=True, color=col, valign=MSO_ANCHOR.MIDDLE)
        add_textbox(slide, 10.82, sy + 0.08, 1.60, 0.64, desc, font_size=10.5, bold=False, color=TEXT_BODY, valign=MSO_ANCHOR.MIDDLE)

    # Bottom 4 Value Cards
    cards = [
        ("₺0 Ek Donanım", "Tavandaki mevcut CCTV / NVR kameraları kullanır; tavan sensörü ve kablolama maliyeti yoktur.", ACCENT_EMERALD),
        ("%100 KVKK 6698", "Kenar işleme (Edge-First) + her karede üst %28 otomatik Gaussian yüz bulanıklaştırma.", ACCENT_CYAN),
        ("Market & Kafe Hibrit", "Reyon ısı haritası, masa doluluğu, toplanmamış masa alarmı ve POS CSV dönüşüm hunisi.", ACCENT_AMBER),
        ("5 Dakikada Kurulum", "Tarayıcıdan fareyle poligon bölge çizimi ve anlık Recharts karar destek paneli.", ACCENT_EMERALD),
    ]
    cw = 2.86
    gap = 0.23
    for i, (ctitle, cbody, accent) in enumerate(cards):
        cx = 0.65 + i * (cw + gap)
        cy = 4.78
        ch = 1.82
        add_rect(slide, cx, cy, cw, ch, CARD_DARK, border_color=BORDER_SLATE, border_pt=1.0, rounded=True)
        add_rect(slide, cx + 0.01, cy + 0.01, cw - 0.02, 0.06, accent)
        add_textbox(slide, cx + 0.16, cy + 0.20, cw - 0.32, 0.34, ctitle, font_size=14, bold=True, color=TEXT_WHITE)
        add_textbox(slide, cx + 0.16, cy + 0.62, cw - 0.32, 1.05, cbody, font_size=11.2, color=TEXT_BODY)

    # Footer
    add_rect(slide, 0.65, 6.96, 12.083, 0.01, CARD_ELEVATED)
    add_textbox(
        slide,
        0.65,
        7.04,
        8.5,
        0.28,
        "Retail Vision AI  •  Türkçe Girişimcilik Pitch Deck  •  Aşama 2 Tam SaaS MVP",
        font_size=9.5,
        color=TEXT_DIM,
    )
    add_textbox(slide, 10.733, 7.04, 2.0, 0.28, f"1 / {TOTAL_SLIDES}", font_size=9.5, bold=True, color=TEXT_MUTED, align=PP_ALIGN.RIGHT)


def build_slide_2_problem_solution(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide,
        2,
        "01 • PROBLEM VE ÇÖZÜM",
        "Fiziksel Mağazalarda Veri Körlüğüne ₺0 Donanımlı Çözüm",
        "E-ticaret her tıklamayı ölçerken KOBİ kafe ve marketler mağaza içi davranışları hâlâ tahminlerle yönetiyor.",
        ACCENT_AMBER,
    )

    # Left Column: PROBLEM
    lx, ly, lw, lh = 0.60, 1.44, 5.88, 5.36
    add_rect(slide, lx, ly, lw, lh, CARD_DARK, border_color=BORDER_SLATE, border_pt=1.0, rounded=True)
    add_rect(slide, lx + 0.01, ly + 0.01, lw - 0.02, 0.07, ACCENT_RED)
    add_textbox(slide, lx + 0.22, ly + 0.18, lw - 0.44, 0.34, "PROBLEM: FİZİKSEL MEKÂNDA VERİ KÖRLÜĞÜ", font_size=13.5, bold=True, color=TEXT_RED_LT)

    p_kpis = [
        ("~290 Bin", "Yeme-İçme İşletmesi\n(TÜİK NACE 56)", ACCENT_AMBER),
        ("$300–$2K", "Rakip Özel Sensör\nDonanım Bariyeri", ACCENT_RED),
        ("0 Veri", "Klasik CCTV Kaydının\nOperasyonel Çıktısı", ACCENT_RED),
    ]
    kw = (lw - 0.44 - 0.30) / 3.0
    for i, (v, l, c) in enumerate(p_kpis):
        add_kpi_card(slide, lx + 0.22 + i * (kw + 0.15), ly + 0.62, kw, 1.16, v, l, c, bg_color=CARD_ELEVATED, val_size=19, lbl_size=9.2)

    problem_items = [
        ("Görünmez Müşteri Yolculuğu:", "Hangi reyon veya vitrin ilgi çekiyor, ziyaretçi nerede vazgeçip çıkıyor ölçülememektedir."),
        ("Operasyonel Ciro Kayıpları:", "Kasa kuyruğu bekleme süresi ve kafelerde boşalıp toplanmamış masalar fark edilemez."),
        ("POS – Trafik Kopukluğu:", "Adisyon raporu sadece satılanı gösterir; satın almadan çıkan müşteri fırsatını göremez."),
        ("Erişilemez Rakip Maliyetleri:", "Dolar bazlı özel tavan sensörleri, kablolama ve kurumsal SaaS KOBİ bütçesini aşar."),
    ]
    add_rich_bullets(
        slide,
        lx + 0.22,
        ly + 1.98,
        lw - 0.44,
        3.20,
        problem_items,
        bullet_char="✕  ",
        lead_color=TEXT_RED_LT,
        body_color=TEXT_BODY,
        font_size=11.5,
        space_after_pt=10.0,
    )

    # Right Column: SOLUTION
    rx, ry, rw, rh = 6.85, 1.44, 5.88, 5.36
    add_rect(slide, rx, ry, rw, rh, CARD_DARK, border_color=ACCENT_EMERALD, border_pt=1.0, rounded=True)
    add_rect(slide, rx + 0.01, ry + 0.01, rw - 0.02, 0.07, ACCENT_EMERALD)
    add_textbox(slide, rx + 0.22, ry + 0.18, rw - 0.44, 0.34, "ÇÖZÜM: RETAIL VISION AI PLATFORMU", font_size=13.5, bold=True, color=TEXT_EMERALD_LT)

    s_kpis = [
        ("₺0", "Ek Kamera veya\nÖzel Tavan Sensörü", ACCENT_EMERALD),
        ("5 dk", "Tarayıcıda Poligon\nBölge Kurulumu", ACCENT_CYAN),
        ("4 Adım", "Kamera + POS CSV\nDönüşüm Hunisi", ACCENT_EMERALD),
    ]
    for i, (v, l, c) in enumerate(s_kpis):
        add_kpi_card(slide, rx + 0.22 + i * (kw + 0.15), ry + 0.62, kw, 1.16, v, l, c, bg_color=CARD_EMERALD, val_size=19, lbl_size=9.2)

    solution_items = [
        ("Mevcut CCTV'yi Akıllandırır:", "Tavandaki kamerayı veya MP4/RTSP akışını ek donanım olmadan akıllı sensöre çevirir."),
        ("Tarayıcı İçi Poligon Editörü:", "Next.js arayüzünde reyon, kasa, masa ve personel bölgeleri fareyle dakikalar içinde çizilir."),
        ("Market & Kafe Çift Modu:", "Isı haritası ve bekleme süresine ek olarak masa doluluğu, personel ayrımı ve toplanmamış masa alarmı."),
        ("POS CSV + CV Füzyonu:", "Kasa satış CSV'sini kamera trafiğiyle birleştirip gerçek reyon dönüşüm oranını hesaplar."),
    ]
    add_rich_bullets(
        slide,
        rx + 0.22,
        ry + 1.98,
        rw - 0.44,
        3.20,
        solution_items,
        bullet_char="✓  ",
        lead_color=TEXT_EMERALD_LT,
        body_color=TEXT_BODY,
        font_size=11.5,
        space_after_pt=10.0,
    )


def build_slide_3_architecture(prs: Presentation, arch_img: Path) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide,
        3,
        "02 • ÜRÜN VE 3 KATMANLI TEKNİK MİMARİ",
        "3 Katmanlı Hibrit Bilgisayarlı Görü ve SaaS Mimarisi",
        "Mevcut CCTV akışından KVKK maskeleme, YOLO-World nesne tespiti ve POS füzyonuna uzanan uçtan uca akış.",
        ACCENT_CYAN,
    )

    # Top Diagram
    slide.shapes.add_picture(str(arch_img), Inches(0.60), Inches(1.42), width=Inches(12.133))

    # Bottom 3 Layer Cards
    layers = [
        (
            "KATMAN 1 • UZAMSAL BÖLGE & TAKİP",
            "sv.PolygonZone + ByteTrack",
            ACCENT_CYAN,
            CARD_CYAN,
            [
                ("Ayak Noktası Tespiti:", "BOTTOM_CENTER referans noktasıyla perspektif kayması olmadan doğru bölge girişi."),
                ("Kimlik Korumalı Takip:", "ByteTrack algoritması ile aynı müşteriyi çift saymadan tekil ziyaretçi ölçümü."),
                ("Isı Haritası & Dwell:", "Saniye bazlı reyon bekleme süresi ve yüksek kontrastlı COLORMAP_JET ısı haritası."),
            ],
        ),
        (
            "KATMAN 2 • KAFE MODU & YOLO-WORLD",
            "Sıfır Eğitimle Nesne & Masa Analitiği",
            ACCENT_EMERALD,
            CARD_EMERALD,
            [
                ("Personel / Müşteri Ayrımı:", "staff_zone yörünge izolasyonu ile çalışanları müşteri yoğunluğundan ayırır."),
                ("Toplanmamış Masa Alarmı:", "Masada kişi=0 iken fincan/tabak kalırsa otomatik temizlik uyarısı üretir."),
                ("YOLO-World Metin Tespiti:", "Yeni model eğitmeden 'iced coffee', 'pastry', 'laptop' gibi ürünleri tanır."),
            ],
        ),
        (
            "KATMAN 3 • POS CSV & SAAS ARAYÜZÜ",
            "FastAPI + SQLite WAL + Next.js",
            ACCENT_AMBER,
            CARD_AMBER,
            [
                ("Atomik POS CSV Füzyonu:", "Kasa CSV yüklemesi (/api/v1/pos/upload) ile ziyaret-satış dönüşüm hunisi kurar."),
                ("Tarayıcı Poligon Editörü:", "Next.js + Tailwind + shadcn/ui üzerinde fareyle bölge çizme, sıfırlama ve kaydetme."),
                ("Güvenli & Kararlı Altyapı:", "Threadpool çıkarımı, Pydantic doğrulama ve Recharts canlı yönetim grafikleri."),
            ],
        ),
    ]

    cw = 3.88
    gap = 0.246
    cy = 4.02
    ch = 2.82
    for i, (title, sub, accent, badge_bg, bullets) in enumerate(layers):
        cx = 0.60 + i * (cw + gap)
        add_rect(slide, cx, cy, cw, ch, CARD_DARK, border_color=BORDER_SLATE, border_pt=1.0, rounded=True)
        add_rect(slide, cx + 0.01, cy + 0.01, cw - 0.02, 0.06, accent)

        add_textbox(slide, cx + 0.16, cy + 0.14, cw - 0.32, 0.26, title, font_size=11.5, bold=True, color=accent)
        add_rect(slide, cx + 0.16, cy + 0.44, cw - 0.32, 0.28, badge_bg, rounded=True)
        add_textbox(slide, cx + 0.22, cy + 0.46, cw - 0.44, 0.24, sub, font_size=9.5, bold=True, color=TEXT_WHITE, valign=MSO_ANCHOR.MIDDLE)

        add_rich_bullets(
            slide,
            cx + 0.16,
            cy + 0.84,
            cw - 0.32,
            1.88,
            bullets,
            bullet_char="• ",
            lead_color=TEXT_WHITE,
            body_color=TEXT_BODY,
            font_size=10.5,
            space_after_pt=6.0,
            line_spacing=1.12,
        )


def build_slide_4_mvp_proof(prs: Presentation, analytics: dict, funnel_img: Path) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    vmeta = analytics["video_meta"]
    kpis = analytics["kpis"]
    bev = next((z for z in analytics["zones"] if z["id"] == "beverages_snacks"), analytics["zones"][0])

    add_header_and_footer(
        slide,
        4,
        "03 • ÇALIŞAN MVP KANITI",
        "Gerçek Market Videosunda Doğrulanmış Analitik & KVKK Çıktısı",
        f"Kaynak: {analytics['source_video']} ({vmeta['width']}×{vmeta['height']} @ {vmeta['fps']} FPS, {vmeta['processed_frames']} kare, {vmeta['model']})",
        ACCENT_EMERALD,
    )

    # Left Column: Embedded Heatmap Frame + 2 Callouts
    lx, ly, lw, lh = 0.60, 1.42, 6.32, 5.40
    add_rect(slide, lx, ly, lw, lh, CARD_DARK, border_color=BORDER_SLATE, border_pt=1.0, rounded=True)
    add_textbox(
        slide,
        lx + 0.16,
        ly + 0.12,
        lw - 0.32,
        0.28,
        "GERÇEK İŞLENMİŞ ÇIKTI: data/processed/heatmap_grocery_main.png",
        font_size=10,
        bold=True,
        color=TEXT_CYAN_LT,
    )

    # Embed exact 16:9 image (6.00" x 3.375")
    slide.shapes.add_picture(str(HEATMAP_IMG_PATH), Inches(lx + 0.16), Inches(ly + 0.44), width=Inches(6.00))

    # 2 Callout boxes below image
    callouts = [
        ("Otomatik KVKK Yüz Bulanıklaştırma", "Arka plandaki müşterinin baş/yüz bölgesi (üst %28) poligon ve ısı çiziminden önce maskelenmiştir.", ACCENT_EMERALD, CARD_EMERALD),
        ("Ayak Noktası Termal Isı Haritası", "Yüksek kontrastlı COLORMAP_JET katmanı en yoğun duraklama koridorunu anında görünür kılar.", ACCENT_CYAN, CARD_CYAN),
    ]
    bw = 2.92
    for i, (ct, cb, acc, bgc) in enumerate(callouts):
        bx = lx + 0.16 + i * (bw + 0.16)
        by = ly + 3.96
        bh = 1.28
        add_rect(slide, bx, by, bw, bh, bgc, border_color=acc, border_pt=1.0, rounded=True)
        add_textbox(slide, bx + 0.12, by + 0.10, bw - 0.24, 0.28, ct, font_size=10.5, bold=True, color=TEXT_WHITE)
        add_textbox(slide, bx + 0.12, by + 0.40, bw - 0.24, 0.80, cb, font_size=9.5, color=TEXT_BODY)

    # Right Column: 3 KPI Cards + Funnel Chart + Stage 2 Capabilities
    rx, ry, rw = 7.15, 1.42, 5.583
    kw = (rw - 0.30) / 3.0
    add_kpi_card(
        slide,
        rx,
        ry,
        kw,
        1.14,
        f"{tr_decimal(kpis['avg_dwell_sec'], 1)} sn",
        f"Ort. Bekleme\n({kpis['unique_visitors']} Tekil Ziyaretçi)",
        ACCENT_CYAN,
        val_size=20,
        lbl_size=9.2,
    )
    add_kpi_card(
        slide,
        rx + kw + 0.15,
        ry,
        kw,
        1.14,
        f"{tr_decimal(bev['avg_dwell_sec'], 1)} sn",
        "İçecek Reyonu Ort.\n(Maks: 6,7 sn)",
        ACCENT_EMERALD,
        val_size=20,
        lbl_size=9.2,
    )
    add_kpi_card(
        slide,
        rx + 2 * (kw + 0.15),
        ry,
        kw,
        1.14,
        f"%{tr_decimal(kpis['conversion_rate_pct'], 1)}",
        "Genel POS Füzyon\nDönüşüm Oranı",
        ACCENT_AMBER,
        val_size=20,
        lbl_size=9.2,
    )

    # Funnel chart card
    add_rect(slide, rx, ry + 1.28, rw, 2.66, CARD_DARK, border_color=BORDER_SLATE, border_pt=1.0, rounded=True)
    slide.shapes.add_picture(str(funnel_img), Inches(rx + 0.10), Inches(ry + 1.36), width=Inches(rw - 0.20))

    # Bottom Stage 2 SaaS Proof Card
    add_rect(slide, rx, ry + 4.08, rw, 1.32, CARD_DARK, border_color=ACCENT_EMERALD, border_pt=1.0, rounded=True)
    add_textbox(slide, rx + 0.16, ry + 4.16, rw - 0.32, 0.26, "AŞAMA 2 TAM SAAS MVP EKRANLARI & YETENEKLERİ", font_size=10.5, bold=True, color=TEXT_EMERALD_LT)
    add_rich_bullets(
        slide,
        rx + 0.16,
        ry + 4.46,
        rw - 0.32,
        0.88,
        [
            ("Next.js + Recharts Paneli:", "Saatlik ciro/yoğunluk ve kategori tüketim sıralaması."),
            ("Tarayıcı Poligon Editörü:", "Fareyle bölge çizme, düzenleme, sıfırlama ve SQLite kayıt."),
            ("Kafe Modu Alarmları:", "Masa doluluğu, personel ayrımı & Toplanmamış Masa uyarısı."),
        ],
        font_size=9.8,
        space_after_pt=3.0,
        line_spacing=1.10,
    )


def build_slide_5_business_model(prs: Presentation, mrr_img: Path) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide,
        5,
        "04 • İŞ MODELİ VE FİYATLANDIRMA",
        "₺0 Donanım Bariyeriyle Ölçeklenebilir KOBİ SaaS Modeli",
        "Mevcut CCTV kameralar üzerinden aylık abonelik; kenar işleme mimarisiyle >%80 brüt kâr marjı hedefi.",
        ACCENT_EMERALD,
    )

    # Left Column: 3 SaaS Tiers + Unit Economics strip
    lx, lw = 0.60, 5.55
    tiers = [
        (
            "BAŞLANGIÇ",
            "₺1.490 / ay",
            "Küçük Kafe & Butik Market",
            "2 Kamera  •  Reyon Isı Haritası & Yoğun Saat\nKasa Kuyruğu Uyarısı  •  KVKK Yüz Bulanıklaştırma",
            ACCENT_CYAN,
            CARD_DARK,
        ),
        (
            "BÜYÜME  ★ ÖNERİLEN",
            "₺2.990 / ay",
            "Aktif Kafe, Restoran & Süpermarket",
            "5 Kamera  •  Kafe Modu (Masa Doluluğu, Personel Ayrımı)\nToplanmamış Masa Alarmı  •  YOLO-World  •  POS CSV Füzyonu",
            ACCENT_EMERALD,
            CARD_EMERALD,
        ),
        (
            "KURUMSAL / ZİNCİR",
            "Özel Teklif",
            "Çok Şubeli Markalar (10+ Kamera)",
            "Sınırsız Şube Kıyaslama  •  POS/ERP API Entegrasyonu\nÖncelikli Destek, SLA & Özel Model İnce Ayarı",
            ACCENT_AMBER,
            CARD_DARK,
        ),
    ]

    for i, (tname, price, target, feats, acc, bg) in enumerate(tiers):
        ty = 1.44 + i * 1.56
        th = 1.42
        add_rect(slide, lx, ty, lw, th, bg, border_color=acc if i == 1 else BORDER_SLATE, border_pt=1.5 if i == 1 else 1.0, rounded=True)
        add_rect(slide, lx + 0.01, ty + 0.04, 0.08, th - 0.08, acc)

        add_textbox(slide, lx + 0.20, ty + 0.10, 3.10, 0.26, tname, font_size=11.5, bold=True, color=acc)
        add_textbox(slide, lx + 3.25, ty + 0.08, 2.12, 0.34, price, font_size=16, bold=True, color=TEXT_WHITE, align=PP_ALIGN.RIGHT)
        add_textbox(slide, lx + 0.20, ty + 0.38, 5.15, 0.24, target, font_size=9.5, bold=True, color=TEXT_MUTED)
        add_textbox(slide, lx + 0.20, ty + 0.68, 5.15, 0.64, feats, font_size=10.3, color=TEXT_BODY)

    # Bottom Unit Economics Strip
    add_rect(slide, lx, 6.14, lw, 0.68, CARD_ELEVATED, border_color=BORDER_SLATE, border_pt=1.0, rounded=True)
    add_textbox(
        slide,
        lx + 0.16,
        6.22,
        lw - 0.32,
        0.52,
        "Birim Ekonomi: Ek Donanım ₺0  |  Hedef Ort. ARPU ~₺2.350/ay  |  Edge İşleme Brüt Kâr Marjı >%80",
        font_size=10.5,
        bold=True,
        color=TEXT_EMERALD_LT,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )

    # Right Column: MRR Projection Chart + Transparent Footnote
    rx, ry, rw, rh = 6.38, 1.44, 6.353, 5.38
    add_rect(slide, rx, ry, rw, rh, CARD_DARK, border_color=BORDER_SLATE, border_pt=1.0, rounded=True)
    slide.shapes.add_picture(str(mrr_img), Inches(rx + 0.12), Inches(ry + 0.14), width=Inches(rw - 0.24))

    add_textbox(
        slide,
        rx + 0.18,
        ry + 4.74,
        rw - 0.36,
        0.54,
        "*Projeksiyon Notu: Örnek hedef büyüme senaryosudur. Varsayım: Ort. ARPU ₺2.350/ay, 24. ayda 250 işletme (~₺588B MRR / ~₺7,05M ARR). Kenar işleme sayesinde sunucu/GPU bulut maliyeti minimaldir.",
        font_size=9.2,
        color=TEXT_MUTED,
    )


def build_slide_6_competition(prs: Presentation, tco_img: Path) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide,
        6,
        "05 • REKABET ANALİZİ VE TCO KARŞILAŞTIRMASI",
        "Rakiplere Karşı 3,1x – 8,2x Daha Düşük 1. Yıl Maliyeti",
        "Özel tavan sensörü ve dolar bazlı abonelik satan küresel oyunculara karşı sıfır donanım avantajı.",
        ACCENT_CYAN,
    )

    # Top Comparison Table (6 rows x 5 cols)
    rows, cols = 6, 5
    tx, ty, tw, th = 0.60, 1.40, 12.133, 2.70
    table_shape = slide.shapes.add_table(rows, cols, Inches(tx), Inches(ty), Inches(tw), Inches(th))
    table = table_shape.table
    table.first_row = True
    table.horz_banding = False

    col_widths = [2.133, 2.75, 2.50, 2.35, 2.40]
    for idx, cw in enumerate(col_widths):
        table.columns[idx].width = Inches(cw)

    row_heights = [0.46, 0.44, 0.44, 0.44, 0.46, 0.46]
    for idx, rh in enumerate(row_heights):
        table.rows[idx].height = Inches(rh)

    data = [
        ["Karşılaştırma Kriteri", "Retail Vision AI", "V-Count (TR / Global)", "Dor", "RetailNext (Aurora)"],
        ["Ek Donanım Maliyeti", "₺0 (Mevcut CCTV)", "$299 – $599 / sensör", "$300 / sensör", "Özel PoE sensör (Teklif)"],
        ["Aylık SaaS Ücreti", "₺1.490 – ₺2.990 / işletme", "$9 – $49 / sensör / ay", "$150 / sensör / ay", "Kurumsal Özel Teklif"],
        ["Kurulum & Kablolama", "5 dk Web (Sıfır kablo)", "Tavan montaj + kablolama", "Kapı üstü DIY (5 dk)", "2–4 saat uzman montaj"],
        ["Kafe Masa & Ürün Analizi", "Var (YOLO-World + Masa)", "Kısıtlı / Yok", "Yok (Sadece kapı girişi)", "Büyük zincir odaklı"],
        ["KVKK Yerel Yüz Blur", "Var (Edge + Üst %28 Blur)", "Edge metaveri", "Termal sayım", "Kurumsal yapılandırma"],
    ]

    for r in range(rows):
        for c in range(cols):
            cell = table.cell(r, c)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.11)
            cell.margin_right = Inches(0.11)
            cell.margin_top = Inches(0.06)
            cell.margin_bottom = Inches(0.06)

            cell.fill.solid()
            if r == 0:
                cell.fill.fore_color.rgb = CARD_EMERALD if c == 1 else CARD_ELEVATED
            elif c == 1:
                cell.fill.fore_color.rgb = RGBColor(0x0F, 0x24, 0x20) if r % 2 == 1 else CARD_EMERALD
            else:
                cell.fill.fore_color.rgb = CARD_DARK if r % 2 == 1 else RGBColor(0x16, 0x20, 0x32)

            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
            cell.text_frame.word_wrap = True
            run = p.add_run()
            run.text = data[r][c]
            run.font.name = FONT_MAIN
            if r == 0:
                run.font.size = Pt(11)
                run.font.bold = True
                run.font.color.rgb = TEXT_EMERALD_LT if c == 1 else TEXT_WHITE
            elif c == 0:
                run.font.size = Pt(10.5)
                run.font.bold = True
                run.font.color.rgb = TEXT_BODY
            elif c == 1:
                run.font.size = Pt(10.5)
                run.font.bold = True
                run.font.color.rgb = TEXT_EMERALD_LT
            else:
                run.font.size = Pt(10.2)
                run.font.bold = False
                run.font.color.rgb = TEXT_BODY

    # Bottom Left: TCO Chart
    add_rect(slide, 0.60, 4.28, 7.15, 2.54, CARD_DARK, border_color=BORDER_SLATE, border_pt=1.0, rounded=True)
    slide.shapes.add_picture(str(tco_img), Inches(0.72), Inches(4.36), width=Inches(6.90))

    # Bottom Right: Key Takeaways + Transparent Footnote
    rx, ry, rw, rh = 7.98, 4.28, 4.753, 2.54
    add_rect(slide, rx, ry, rw, rh, CARD_DARK, border_color=ACCENT_EMERALD, border_pt=1.0, rounded=True)
    add_textbox(slide, rx + 0.18, ry + 0.14, rw - 0.36, 0.28, "REKABET AVANTAJI ÖZETİ", font_size=11.5, bold=True, color=TEXT_EMERALD_LT)
    add_rich_bullets(
        slide,
        rx + 0.18,
        ry + 0.48,
        rw - 0.36,
        1.45,
        [
            ("İlk Yıl Nakit Avantajı:", "V-Count'tan ₺37.980+, Dor'dan ₺129.120+ daha düşük toplam maliyet."),
            ("Kilitlenme Riski Yok:", "Sensör satın alma, kablolama ve kurulum ekibi bekleme yükü sıfırdır."),
            ("Derin KOBİ Analitiği:", "Yalnızca kapı saymaz; masa, personel ve POS dönüşümünü birleştirir."),
        ],
        font_size=10.2,
        space_after_pt=5.0,
        line_spacing=1.12,
    )
    add_textbox(
        slide,
        rx + 0.18,
        ry + 1.98,
        rw - 0.36,
        0.48,
        "*Hesaplama: 1 USD ≈ 35 TL; 2 kameralı/girişli KOBİ; V-Count orta paket ($450 donanım + $29/ay BoostBI, kablolama/montaj hariç).",
        font_size=8.8,
        color=TEXT_MUTED,
    )


def build_slide_7_kvkk(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide,
        7,
        "06 • KVKK 6698 VE VERİ GÜVENLİĞİ",
        "Tasarımdan İtibaren Gizlilik: 4 Sütunlu KVKK 6698 Savunması",
        "“Müşterileri kamerayla takip etmek KVKK'ya aykırı değil mi?” sorusuna mimari ve kod düzeyinde yanıt.",
        ACCENT_EMERALD,
    )

    # Top Principle Banner
    add_rect(slide, 0.60, 1.42, 12.133, 0.54, CARD_EMERALD, border_color=ACCENT_EMERALD, border_pt=1.0, rounded=True)
    add_textbox(
        slide,
        0.80,
        1.46,
        11.733,
        0.46,
        "TEMEL İLKE (Privacy-by-Design): Kimlik tespiti ve biyometrik eşleştirme yapılmaz; ham video işletme dışına çıkmaz.",
        font_size=12,
        bold=True,
        color=TEXT_EMERALD_LT,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )

    pillars = [
        (
            "1. Biyometrik Veri Yok",
            "KVKK Madde 6 Uyumu",
            ACCENT_EMERALD,
            CARD_EMERALD,
            [
                ("Yüz Tanıma Yapılmaz:", "Biyometrik şablon veya kimlik eşleştirme kesinlikle üretilmez."),
                ("Anonim Silüet Takibi:", "Yalnızca kişi kutusu (bounding box) ve geçici oturum ID numarası kullanılır."),
                ("Kişisel Veri Ayrımı:", "Ziyaretçinin kimliğiyle eşleşen hiçbir kayıt veritabanına yazılmaz."),
            ],
        ),
        (
            "2. Kenar İşleme (Edge)",
            "Ham Video Dışarı Çıkmaz",
            ACCENT_CYAN,
            CARD_CYAN,
            [
                ("Yerel İşleme İlkesi:", "Ham CCTV akışı işletme içindeki cihazda analiz edilir, buluta gönderilmez."),
                ("Yalnızca Sayısal JSON:", "Dışarı/panele yalnızca anonim sayısal metaveri aktarılır."),
                ("Örnek Çıktı:", "{\"saat\": \"14:00\", \"bolge\": \"Kasa\", \"kisi\": 6}"),
            ],
        ),
        (
            "3. Anlık Yüz Maskeleme",
            "cv_engine/privacy.py",
            ACCENT_AMBER,
            CARD_AMBER,
            [
                ("Üst %28 Gaussian Blur:", "Tespit edilen her kişinin baş/yüz bölgesi otomatik bulanıklaştırılır."),
                ("Çizim Öncesi Maskeleme:", "Kareye poligon veya etiket çizilmeden önce anonimleştirme çalışır."),
                ("Önizleme Güvenliği:", "Yönetici panelindeki örnek karelerde dahi yüzler tanınmaz hâldedir."),
            ],
        ),
        (
            "4. Aydınlatma & İmha",
            "KVKK Md. 7 & Md. 10",
            ACCENT_EMERALD,
            CARD_EMERALD,
            [
                ("Şeffaf Bilgilendirme:", "Kamera uyarı levhasına 'Anonim yoğunluk analizi yapılmaktadır' eklenir."),
                ("RAM'de Anlık İmha:", "Analiz edilen video kareleri bellekten anında silinir; ham kare saklanmaz."),
                ("Denetlenebilir Bayrak:", "API yanıtlarında kvkk_anonymized: true durumu raporlanır."),
            ],
        ),
    ]

    pw = 2.85
    gap = 0.244
    py = 2.14
    ph = 3.86
    for i, (ptitle, pbadge, acc, badge_bg, bullets) in enumerate(pillars):
        px = 0.60 + i * (pw + gap)
        add_rect(slide, px, py, pw, ph, CARD_DARK, border_color=BORDER_SLATE, border_pt=1.0, rounded=True)
        add_rect(slide, px + 0.01, py + 0.01, pw - 0.02, 0.07, acc)

        add_rect(slide, px + 0.16, py + 0.18, pw - 0.32, 0.30, badge_bg, rounded=True)
        add_textbox(slide, px + 0.20, py + 0.20, pw - 0.40, 0.26, pbadge, font_size=9.5, bold=True, color=acc, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

        add_textbox(slide, px + 0.16, py + 0.58, pw - 0.32, 0.34, ptitle, font_size=13, bold=True, color=TEXT_WHITE)

        add_rich_bullets(
            slide,
            px + 0.16,
            py + 1.00,
            pw - 0.32,
            2.74,
            bullets,
            bullet_char="• ",
            lead_color=TEXT_WHITE,
            body_color=TEXT_BODY,
            font_size=10.3,
            space_after_pt=7.0,
            line_spacing=1.13,
        )

    # Bottom Code Proof Strip
    add_rect(slide, 0.60, 6.18, 12.133, 0.62, CARD_ELEVATED, border_color=BORDER_SLATE, border_pt=1.0, rounded=True)
    add_textbox(
        slide,
        0.80,
        6.24,
        11.733,
        0.50,
        "Kod Düzeyinde Kanıt: blur_person_heads(frame, xyxy_boxes, head_ratio=0.28, blur_strength=31) — Canlı doğrulama Slayt 4'teki görselde mevcuttur.",
        font_size=10.5,
        bold=True,
        color=TEXT_CYAN_LT,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )


def build_slide_8_market_gtm(prs: Presentation, tam_img: Path) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide,
        8,
        "07 • PAZAR FIRSATI VE GO-TO-MARKET (GTM)",
        "Türkiye KOBİ Pazarı: Yüz Binlerce İşletmeye Sıfır Sürtünmeli Giriş",
        "TÜİK ve TOBB verilerine dayalı ölçeklenebilir hedef pazar ve 3 adımlı pazara giriş stratejisi.",
        ACCENT_AMBER,
    )

    # Left Column: TAM/SAM/SOM chart + ARR Card
    lx, ly, lw = 0.60, 1.42, 6.00
    add_rect(slide, lx, ly, lw, 4.18, CARD_DARK, border_color=BORDER_SLATE, border_pt=1.0, rounded=True)
    slide.shapes.add_picture(str(tam_img), Inches(lx + 0.10), Inches(ly + 0.10), width=Inches(lw - 0.20))

    add_rect(slide, lx, 5.74, lw, 1.06, CARD_EMERALD, border_color=ACCENT_EMERALD, border_pt=1.0, rounded=True)
    add_textbox(
        slide,
        lx + 0.18,
        5.84,
        lw - 0.36,
        0.28,
        "24 AY SONU GELİR POTANSİYELİ (%0,1 – %0,25 SOM PAYI)",
        font_size=10,
        bold=True,
        color=TEXT_EMERALD_LT,
    )
    add_textbox(
        slide,
        lx + 0.18,
        6.16,
        lw - 0.36,
        0.50,
        "250 – 700 İşletme @ ₺2.350 ARPU  →  ₺7,05M – ₺19,74M Yıllık Tekrarlayan Gelir (ARR)",
        font_size=12,
        bold=True,
        color=TEXT_WHITE,
    )

    # Right Column: 3-Step GTM Strategy
    rx, ry, rw = 6.86, 1.42, 5.873
    add_textbox(slide, rx, ry, rw, 0.32, "3 ADIMLI GO-TO-MARKET (GTM) STRATEJİSİ", font_size=13.5, bold=True, color=TEXT_CYAN_LT)

    gtm_steps = [
        (
            "1",
            "Ücretsiz 7 Günlük “CCTV Röntgeni”",
            "Sürtünmesiz Pilot & Hızlı İkna",
            "İşletmenin 5 dakikalık mevcut kamera kaydından ücretsiz ısı haritası ve darboğaz raporu üretilir. Müşteri değerini ilk gün görür.",
            ACCENT_EMERALD,
            CARD_EMERALD,
        ),
        (
            "2",
            "POS & Adisyon Yazılımı Ortaklıkları",
            "Kanal Satışı & Veri Füzyonu",
            "Kafe ve market POS yazılım firmalarıyla ortak satış ve CSV/API entegrasyonu kurularak hazır KOBİ müşteri tabanına ulaşılır.",
            ACCENT_CYAN,
            CARD_CYAN,
        ),
        (
            "3",
            "Mikro-Zincir Referans Yayılımı",
            "Çoklu Şube Çarpanı (3–15 Şube)",
            "Yerel kahve ve gurme market zincirlerinde tek pilot başarısıyla tüm şubelere hızlı lisans yaygınlaştırması yapılır.",
            ACCENT_AMBER,
            CARD_AMBER,
        ),
    ]

    for i, (num, title, tag, desc, acc, badge_bg) in enumerate(gtm_steps):
        gy = 1.84 + i * 1.68
        gh = 1.54
        add_rect(slide, rx, gy, rw, gh, CARD_DARK, border_color=BORDER_SLATE, border_pt=1.0, rounded=True)
        add_rect(slide, rx + 0.01, gy + 0.04, 0.08, gh - 0.08, acc)

        # Number badge
        add_rect(slide, rx + 0.22, gy + 0.20, 0.46, 0.46, badge_bg, border_color=acc, border_pt=1.0, rounded=True)
        add_textbox(slide, rx + 0.22, gy + 0.20, 0.46, 0.46, num, font_size=15, bold=True, color=acc, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

        add_textbox(slide, rx + 0.80, gy + 0.16, rw - 0.96, 0.30, title, font_size=13, bold=True, color=TEXT_WHITE)
        add_textbox(slide, rx + 0.80, gy + 0.46, rw - 0.96, 0.24, tag, font_size=9.5, bold=True, color=acc)
        add_textbox(slide, rx + 0.22, gy + 0.80, rw - 0.40, 0.66, desc, font_size=10.8, color=TEXT_BODY)


def build_slide_9_roadmap_closing(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide,
        9,
        "08 • YOL HARİTASI VE KAPANIŞ",
        "Aşama 1'den Ticarileşmeye: Net Ürün ve Büyüme Yol Haritası",
        "Çekirdek analitik motoru doğrulandı; Aşama 2 Tam SaaS MVP ile saha pilotlarına hazırız.",
        ACCENT_EMERALD,
    )

    phases = [
        (
            "TAMAMLANDI",
            "Aşama 1 — Çekirdek MVP",
            ACCENT_CYAN,
            CARD_CYAN,
            [
                ("FastAPI & SQLite Çekirdeği:", "/api/v1/* uçları ve kalıcı analiz veritabanı."),
                ("YOLO11n + ByteTrack:", "Bölge bazlı tekil kişi, bekleme süresi ve ısı haritası."),
                ("KVKK Yüz Maskeleme:", "Tüm karelerde otomatik üst %28 Gaussian Blur."),
                ("İlk POS Füzyonu:", "Saatlik projeksiyon ve 4 adımlı dönüşüm hunisi."),
            ],
        ),
        (
            "ŞU AN • AKTİF",
            "Aşama 2 — Tam SaaS MVP",
            ACCENT_EMERALD,
            CARD_EMERALD,
            [
                ("Next.js + Recharts Paneli:", "Tailwind ve shadcn/ui tabanlı modern yönetim arayüzü."),
                ("Tarayıcı Poligon Editörü:", "Fareyle bölge çizme, düzenleme, sıfırlama ve kaydetme."),
                ("Kafe Modu Motoru:", "Masa doluluğu, personel ayrımı & Toplanmamış Masa uyarısı."),
                ("YOLO-World & POS CSV:", "Metin komutlu ürün tespiti ve gerçek POS CSV yükleme."),
            ],
        ),
        (
            "3 – 6 AY • TİCARİLEŞME",
            "Aşama 3 — Ölçeklenme",
            ACCENT_AMBER,
            CARD_AMBER,
            [
                ("Canlı RTSP / NVR Akışı:", "Mağaza içi NVR kameralardan kesintisiz canlı akış."),
                ("Çoklu Şube Bulut Özeti:", "Zincir işletmeler için şubeler arası performans kıyaslaması."),
                ("Anlık Bildirim Botu:", "WhatsApp / Telegram üzerinden kasa ve masa alarmları."),
                ("İlk 10–25 Saha Pilotu:", "Gerçek kafe ve marketlerde ücretli abonelik dönüşümü."),
            ],
        ),
    ]

    pw = 3.86
    gap = 0.276
    py = 1.46
    ph = 3.32
    for i, (status, title, acc, badge_bg, bullets) in enumerate(phases):
        px = 0.60 + i * (pw + gap)
        is_current = i == 1
        add_rect(slide, px, py, pw, ph, CARD_DARK, border_color=acc if is_current else BORDER_SLATE, border_pt=1.6 if is_current else 1.0, rounded=True)
        add_rect(slide, px + 0.01, py + 0.01, pw - 0.02, 0.07, acc)

        add_rect(slide, px + 0.18, py + 0.18, 1.95, 0.28, badge_bg, border_color=acc, border_pt=0.8, rounded=True)
        add_textbox(slide, px + 0.22, py + 0.19, 1.87, 0.26, status, font_size=9.2, bold=True, color=acc, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

        add_textbox(slide, px + 0.18, py + 0.56, pw - 0.36, 0.34, title, font_size=14, bold=True, color=TEXT_WHITE)

        add_rich_bullets(
            slide,
            px + 0.18,
            py + 0.98,
            pw - 0.36,
            2.24,
            bullets,
            bullet_char="• ",
            lead_color=TEXT_WHITE,
            body_color=TEXT_BODY,
            font_size=10.3,
            space_after_pt=6.0,
            line_spacing=1.12,
        )

    # Bottom Closing CTA Banner
    bx, by, bw, bh = 0.60, 5.02, 12.133, 1.80
    add_rect(slide, bx, by, bw, bh, CARD_EMERALD, border_color=ACCENT_EMERALD, border_pt=1.5, rounded=True)
    add_textbox(
        slide,
        bx + 0.40,
        by + 0.18,
        bw - 0.80,
        0.48,
        "“Tavandaki kameranız zaten orada. Ona sadece görmeyi öğretiyoruz.”",
        font_size=21,
        bold=True,
        color=TEXT_WHITE,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )
    add_textbox(
        slide,
        bx + 0.40,
        by + 0.70,
        bw - 0.80,
        0.32,
        "Retail Vision AI  •  Fiziksel Mağazaların Google Analytics'i",
        font_size=12.5,
        bold=False,
        color=TEXT_EMERALD_LT,
        align=PP_ALIGN.CENTER,
    )

    cta_pills = [
        ("Canlı Demo: Next.js SaaS + Poligon Editörü", ACCENT_EMERALD),
        ("₺0 Donanım  •  %100 KVKK 6698 Uyumlu", ACCENT_CYAN),
        ("Pilot İşletme & Jüri İncelemesine Hazır", ACCENT_AMBER),
    ]
    pill_w = 3.60
    pill_gap = 0.28
    start_px = bx + (bw - (3 * pill_w + 2 * pill_gap)) / 2.0
    for i, (ptext, pacc) in enumerate(cta_pills):
        px = start_px + i * (pill_w + pill_gap)
        add_rect(slide, px, by + 1.18, pill_w, 0.40, CARD_DARK, border_color=pacc, border_pt=1.0, rounded=True)
        add_textbox(slide, px + 0.10, by + 1.20, pill_w - 0.20, 0.36, ptext, font_size=10, bold=True, color=TEXT_WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)


def main() -> None:
    if not ANALYTICS_JSON_PATH.exists():
        raise FileNotFoundError(f"Missing analytics JSON: {ANALYTICS_JSON_PATH}")
    if not HEATMAP_IMG_PATH.exists():
        raise FileNotFoundError(f"Missing heatmap image: {HEATMAP_IMG_PATH}")

    # Verify heatmap dimensions
    with Image.open(HEATMAP_IMG_PATH) as im:
        w, h = im.size
        if w < 640 or h < 360:
            raise ValueError(f"Unexpected low-res heatmap dimensions: {w}x{h}")

    analytics = load_analytics_data()
    os.makedirs(OUTPUT_PPTX_PATH.parent, exist_ok=True)

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    with tempfile.TemporaryDirectory(prefix="rv_pitch_charts_") as tmpdir:
        tmp = Path(tmpdir)
        arch_png = tmp / "arch_pipeline.png"
        funnel_png = tmp / "pos_funnel.png"
        mrr_png = tmp / "mrr_projection.png"
        tco_png = tmp / "tco_comparison.png"
        tam_png = tmp / "tam_sam_som.png"

        build_architecture_diagram(arch_png, width_in=12.133, height_in=2.36)
        build_funnel_chart(funnel_png, analytics["funnel"], width_in=5.38, height_in=2.48)
        build_mrr_projection_chart(mrr_png, width_in=6.11, height_in=4.48)
        build_tco_comparison_chart(tco_png, width_in=6.90, height_in=2.38)
        build_tam_sam_som_chart(tam_png, width_in=5.80, height_in=3.98)

        build_slide_1_cover(prs)
        build_slide_2_problem_solution(prs)
        build_slide_3_architecture(prs, arch_png)
        build_slide_4_mvp_proof(prs, analytics, funnel_png)
        build_slide_5_business_model(prs, mrr_png)
        build_slide_6_competition(prs, tco_png)
        build_slide_7_kvkk(prs)
        build_slide_8_market_gtm(prs, tam_png)
        build_slide_9_roadmap_closing(prs)

        prs.save(str(OUTPUT_PPTX_PATH))

    size_kb = OUTPUT_PPTX_PATH.stat().st_size / 1024.0
    print(f"Generated {OUTPUT_PPTX_PATH} ({len(prs.slides)} slides, {size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
