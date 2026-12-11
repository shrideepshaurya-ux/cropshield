"""Render a crisp, high-resolution CropShield methodology architecture diagram.

Outputs:
    docs/report_figures/cropshield_methodology_architecture.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "docs" / "report_figures" / "cropshield_methodology_architecture.png"


def _draw_card(
    ax,
    x0: float,
    y0: float,
    w: float,
    h: float,
    *,
    fill: str,
    edge: str,
    title: str,
    lines: list[str],
    title_color: str = "#0F172A",
    body_color: str = "#1E293B",
    lw: float = 1.6,
    title_fs: float = 10.8,
    body_fs: float = 8.9,
    rounding: float = 0.14,
    zorder: int = 3,
) -> None:
    box = patches.FancyBboxPatch(
        (x0, y0),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={rounding}",
        facecolor=fill,
        edgecolor=edge,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(box)
    cx = x0 + w / 2.0
    title_y = y0 + h * 0.72
    body_y = y0 + h * 0.34
    ax.text(
        cx,
        title_y,
        title,
        ha="center",
        va="center",
        fontsize=title_fs,
        fontweight="bold",
        fontfamily="DejaVu Sans",
        color=title_color,
        zorder=zorder + 1,
    )
    ax.text(
        cx,
        body_y,
        "\n".join(lines),
        ha="center",
        va="center",
        fontsize=body_fs,
        fontfamily="DejaVu Sans",
        color=body_color,
        linespacing=1.32,
        zorder=zorder + 1,
    )


def _draw_ortho_arrow(
    ax,
    points: list[tuple[float, float]],
    *,
    color: str = "#334155",
    lw: float = 1.7,
    label: str | None = None,
    label_pos: tuple[float, float] | None = None,
    label_color: str | None = None,
) -> None:
    if len(points) >= 2:
        for i in range(len(points) - 2):
            p1, p2 = points[i], points[i + 1]
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=color, lw=lw, solid_capstyle="round", zorder=2)
        p_prev, p_end = points[-2], points[-1]
        ax.annotate(
            "",
            xy=p_end,
            xytext=p_prev,
            arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=13, shrinkA=0, shrinkB=0),
            zorder=2,
        )
    if label and label_pos:
        ax.text(
            label_pos[0],
            label_pos[1],
            label,
            ha="center",
            va="center",
            fontsize=8.2,
            fontweight="bold",
            fontfamily="DejaVu Sans",
            color=label_color or color,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor="none", alpha=0.95),
            zorder=5,
        )


def build_architecture_diagram(out_path: Path = OUT_PATH) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(16.0, 8.2), dpi=300)
    ax.set_xlim(0, 16.0)
    ax.set_ylim(0, 8.2)
    ax.axis("off")
    fig.patch.set_facecolor("#F8FAFC")
    ax.set_facecolor("#F8FAFC")

    # Title & honest subtitle
    ax.text(
        8.0,
        7.82,
        "CropShield — Safety-Gated Precision Spraying & Multilingual Decision Architecture",
        ha="center",
        va="center",
        fontsize=18.0,
        fontweight="bold",
        fontfamily="DejaVu Sans",
        color="#0F172A",
    )
    ax.text(
        8.0,
        7.46,
        "Tomato & Grape Leaf Protection  |  RAM-Only Execution  |  Verified Official Advisory Only  |  Water-Only Actuator Interlock",
        ha="center",
        va="center",
        fontsize=10.3,
        fontfamily="DejaVu Sans",
        color="#475569",
    )

    # ------------------------------------------------------------------
    # BAND 1 (y = 5.65 .. 7.05): Sequential Safety-Gated ML Pipeline
    # ------------------------------------------------------------------
    y1, h1 = 5.65, 1.38
    _draw_card(
        ax,
        0.35,
        y1,
        2.55,
        h1,
        fill="#ECFDF5",
        edge="#059669",
        title="1. Input & Quality Gate",
        lines=[
            "Leaf image in RAM (0 disk save)",
            "Blocks corrupt, <64 px, blurry",
            "(Laplacian <40) & dark/glare",
        ],
    )
    _draw_card(
        ax,
        3.48,
        y1,
        2.55,
        h1,
        fill="#EEF2FF",
        edge="#4F46E5",
        title="2. Crop Gate (512-d)",
        lines=[
            "Foliar green% + L2 ONNX head",
            "Stops bare soil (100%) &",
            "non-target crops (onions 80%)",
        ],
    )
    _draw_card(
        ax,
        6.61,
        y1,
        2.62,
        h1,
        fill="#ECFDF5",
        edge="#059669",
        title="3. Calibrated ResNet-18",
        lines=[
            "ONNX CPU (42.66 MB, T=1.006)",
            "14 target classes + 15-class",
            "soil-debiased field adapter",
        ],
    )
    _draw_card(
        ax,
        9.81,
        y1,
        2.55,
        h1,
        fill="#EFF6FF",
        edge="#2563EB",
        title="4. Conformal & OOD Gate",
        lines=[
            "Split Conformal + Entropy +",
            "Free-Energy OOD (0.9703 AUROC)",
            "Catches unfamiliar/uncertain leaf",
        ],
    )
    _draw_card(
        ax,
        12.94,
        y1,
        2.71,
        h1,
        fill="#063B27",
        edge="#042F1E",
        title="5. Expected-Loss Policy",
        lines=[
            "Combines P(y|x), HSV area & weather",
            "Selects: Monitor | Intervene |",
            "Delay | Expert Verification",
        ],
        title_color="#FFFFFF",
        body_color="#D1FAE5",
        lw=2.0,
    )

    # Horizontal PASS arrows along Band 1
    pass_y = y1 + h1 * 0.5
    for x_start, x_end in [(2.90, 3.48), (6.03, 6.61), (9.23, 9.81), (12.36, 12.94)]:
        _draw_ortho_arrow(
            ax,
            [(x_start, pass_y), (x_end, pass_y)],
            color="#059669",
            lw=2.0,
            label="PASS",
            label_pos=((x_start + x_end) / 2.0, pass_y + 0.22),
            label_color="#047857",
        )

    # ------------------------------------------------------------------
    # BAND 2 (y = 3.55 .. 4.78): Fail-Safe Abstention & Context Signals
    # ------------------------------------------------------------------
    y2, h2 = 3.55, 1.22
    _draw_card(
        ax,
        0.35,
        y2,
        2.55,
        h2,
        fill="#FEF2F2",
        edge="#DC2626",
        title="Reject: Retake Photo",
        lines=[
            "Pump OFF  |  No prediction",
            "Zero chemical advice released",
        ],
        title_color="#991B1B",
        body_color="#7F1D1D",
    )
    _draw_card(
        ax,
        3.48,
        y2,
        3.75,
        h2,
        fill="#F5F3FF",
        edge="#6D28D9",
        title="Abstain: Expert Verification",
        lines=[
            "Non-target crop / OOD / ambiguous input",
            "Pump SAFE OFF  |  Zero chemical advice",
        ],
        title_color="#4C1D95",
        body_color="#3B0764",
    )
    _draw_card(
        ax,
        7.65,
        y2,
        2.75,
        h2,
        fill="#FFFBEB",
        edge="#D97706",
        title="Lesion Explainability",
        lines=[
            "Soil-aware HSV rough lesion %",
            "+ Grad-CAM focus (visual aid only)",
        ],
        title_color="#92400E",
        body_color="#78350F",
    )
    _draw_card(
        ax,
        10.72,
        y2,
        2.95,
        h2,
        fill="#F0F9FF",
        edge="#0284C7",
        title="48h IST Weather Gate",
        lines=[
            "Open-Meteo / manual / DHT22 fallback",
            "Wind 2–12 km/h, RH, 4h rainfastness",
        ],
        title_color="#075985",
        body_color="#0C4A6E",
    )

    # Downward FAIL / OOD arrows (Band 1 -> Band 2, cleanly routed without crossing!)
    _draw_ortho_arrow(
        ax,
        [(1.62, y1), (1.62, y2 + h2)],
        color="#DC2626",
        lw=1.8,
        label="FAIL",
        label_pos=(1.62, 5.20),
    )
    _draw_ortho_arrow(
        ax,
        [(4.75, y1), (4.75, y2 + h2)],
        color="#6D28D9",
        lw=1.8,
        label="NON-CROP / SOIL",
        label_pos=(4.75, 5.20),
    )
    _draw_ortho_arrow(
        ax,
        [(10.45, y1), (10.45, 5.24), (6.45, 5.24), (6.45, y2 + h2)],
        color="#6D28D9",
        lw=1.8,
        label="FAIL / OOD",
        label_pos=(8.45, 5.24),
    )

    # Upward Context arrows from HSV + Weather into Expected-Loss Policy (parallel non-overlapping rails!)
    _draw_ortho_arrow(
        ax,
        [(9.02, y2 + h2), (9.02, 5.10), (13.45, 5.10), (13.45, y1)],
        color="#D97706",
        lw=1.7,
        label="Rough Lesion %",
        label_pos=(10.50, 5.10),
        label_color="#B45309",
    )
    _draw_ortho_arrow(
        ax,
        [(12.20, y2 + h2), (12.20, 4.90), (13.95, 4.90), (13.95, y1)],
        color="#0284C7",
        lw=1.7,
        label="48h Spray Window",
        label_pos=(13.08, 4.90),
        label_color="#0369A1",
    )

    # ------------------------------------------------------------------
    # BAND 3 (y = 0.72 .. 2.72): Action Outputs & Read-Only Separation
    # ------------------------------------------------------------------
    y3, h3 = 0.75, 1.92
    # Right dashed Read-Only boundary container
    ro_container = patches.FancyBboxPatch(
        (8.45, 0.62),
        7.20,
        2.22,
        boxstyle="round,pad=0.0,rounding_size=0.14",
        facecolor="#F1F5F9",
        edgecolor="#475569",
        linewidth=1.5,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(ro_container)
    ax.text(
        12.05,
        2.63,
        "READ-ONLY USER DELIVERY CHANNELS  (Cannot Alter Policy, Thresholds, or Relay State)",
        ha="center",
        va="center",
        fontsize=8.8,
        fontweight="bold",
        fontfamily="DejaVu Sans",
        color="#334155",
        zorder=4,
    )

    # Advisory Card (Bottom-Left)
    _draw_card(
        ax,
        0.35,
        y3,
        4.10,
        h3,
        fill="#ECFDF5",
        edge="#059669",
        title="Cited Advisory & Tank Calculator",
        lines=[
            "• Unlocked ONLY on 'Consider intervention'",
            "• PPQS CIB&RC / TNAU / ICAR-NRCG rows",
            "• Generic actives + FRAC/IRAC + PHI + PPE",
            "• 15 L tank/acre math (UNVERIFIED -> label)",
        ],
        title_color="#065F46",
        body_color="#064E3B",
    )

    # Hardware Interlock Card (Bottom-Center-Left)
    _draw_card(
        ax,
        4.75,
        y3,
        3.40,
        h3,
        fill="#FEF2F2",
        edge="#DC2626",
        title="Water-Only Hardware Relay",
        lines=[
            "• Arduino / ESP32 + 5V water pump",
            "• Active ONLY on 'Consider intervention'",
            "• MAX_SAFE_PULSE_S = 3.0 s clamp",
            "• 3500 ms serial watchdog -> SAFE OFF",
        ],
        title_color="#991B1B",
        body_color="#7F1D1D",
    )

    # Three Read-Only Delivery Cards inside Dashed Boundary (EN / HI only)
    ro_y, ro_h = 0.78, 1.62
    _draw_card(
        ax,
        8.60,
        ro_y,
        2.16,
        ro_h,
        fill="#FFFFFF",
        edge="#0D9488",
        title="1-Page PDF (EN/HI)",
        lines=[
            "fpdf2 + uharfbuzz shaping",
            "8 sections, Noto fonts",
            "Gated doses only",
            "Zero missing glyphs",
        ],
        title_fs=9.4,
        body_fs=7.6,
    )
    _draw_card(
        ax,
        10.97,
        ro_y,
        2.16,
        ro_h,
        fill="#FFFFFF",
        edge="#2563EB",
        title="Ask Chat (EN/HI)",
        lines=[
            "BM25 + INT8 e5-small",
            "Extractive + verifier",
            "0% dose hallucination",
            "Inline Q&A safety rules",
        ],
        title_fs=9.4,
        body_fs=7.6,
    )
    _draw_card(
        ax,
        13.34,
        ro_y,
        2.16,
        ro_h,
        fill="#FFFFFF",
        edge="#7C3AED",
        title="Voice Msg (EN/HI)",
        lines=[
            "Piper EN/HI spoken summary",
            "Whisper mic + confirm",
            "Large 56px status cards",
            "Autoplay OFF + script",
        ],
        title_fs=9.4,
        body_fs=7.6,
    )

    # Unified Action Decision Bus down from Box 5 (x=14.65 clears Weather box x<=13.67!)
    bus_y = 3.24
    ax.plot([14.65, 14.65], [y1, bus_y], color="#1E293B", lw=1.9, solid_capstyle="round", zorder=2)
    ax.plot([2.40, 14.65], [bus_y, bus_y], color="#1E293B", lw=1.9, solid_capstyle="round", zorder=2)

    _draw_ortho_arrow(
        ax,
        [(2.40, bus_y), (2.40, y3 + h3)],
        color="#047857",
        lw=1.9,
        label="If Intervene & VERIFIED_ROW",
        label_pos=(2.40, 2.98),
        label_color="#065F46",
    )
    _draw_ortho_arrow(
        ax,
        [(6.45, bus_y), (6.45, y3 + h3)],
        color="#DC2626",
        lw=1.9,
        label="Interlock (Intervene Only)",
        label_pos=(6.45, 2.98),
        label_color="#991B1B",
    )
    _draw_ortho_arrow(
        ax,
        [(12.05, bus_y), (12.05, 2.84)],
        color="#334155",
        lw=1.9,
        label="Read-Only Decision State",
        label_pos=(12.05, 3.04),
        label_color="#1E293B",
    )

    # Bottom honest scope footnote
    ax.text(
        8.0,
        0.24,
        "Honest Scope: Decision-support prototype (not an agronomic prescription); PlantVillage test 99.82% (n=2,224) vs. wild PlantDoc domain shift 28.67% (n=879).",
        ha="center",
        va="center",
        fontsize=9.1,
        fontstyle="italic",
        fontfamily="DejaVu Sans",
        color="#475569",
    )

    plt.tight_layout(pad=0.12)
    fig.savefig(out_path, dpi=300, facecolor="#F8FAFC", bbox_inches="tight")
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    p = build_architecture_diagram()
    print(f"Generated architecture image: {p}")
