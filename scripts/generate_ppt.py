"""Generate the 12-slide CropShield presentation matching the VIT Pune reference format.

Usage:
    python scripts/generate_ppt.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

from generate_methodology_diagram import build_architecture_diagram


ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "docs" / "report_figures"
ARCH_PATH = FIG_DIR / "cropshield_methodology_architecture.png"
VIT_LOGO_PATH = FIG_DIR / "vit_logo.png"
OUT_PPTX_PATH = ROOT / "docs" / "CropShield_Presentation.pptx"

FOOTER_TEXT = (
    "SY B.Tech EDI Project | Dept. of CSE (AI & ML), "
    "BRACT's Vishwakarma Institute of Technology, Pune-37"
)
SLIDE_W = Inches(13.333333333333334)
SLIDE_H = Inches(7.5)

BLUE_HEADER = RGBColor(0x33, 0x33, 0xFF)
FOOTER_BLUE = RGBColor(0x43, 0xAE, 0xFF)
BLACK = RGBColor(0x00, 0x00, 0x00)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
DARK_SLATE = RGBColor(0x1E, 0x29, 0x3B)
IMG_BORDER = RGBColor(0xCB, 0xD5, 0xE1)


def _set_white_background(slide) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = WHITE


def _style_box(shape, border_pt: float | None = 1.75, border_color: RGBColor = BLACK, fill_color: RGBColor | None = WHITE) -> None:
    if fill_color is not None:
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill_color
    else:
        shape.fill.background()
    if border_pt is not None and border_pt > 0:
        shape.line.fill.solid()
        shape.line.color.rgb = border_color
        shape.line.width = Pt(border_pt)
    else:
        shape.line.fill.background()


def _add_chrome(slide, slide_num: int, title_text: str | None = None) -> None:
    """Apply top-left VIT logo, optional centered Times New Roman title, footer bar, and slide number."""
    _set_white_background(slide)
    slide.shapes.add_picture(str(VIT_LOGO_PATH), Inches(0.10), Inches(0.05), width=Inches(1.06), height=Inches(1.19))

    if title_text:
        tb = slide.shapes.add_textbox(Inches(1.20), Inches(0.18), Inches(10.95), Inches(0.92))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = title_text
        r.font.name = "Times New Roman"
        r.font.size = Pt(40)
        r.font.bold = True
        r.font.color.rgb = BLACK

    # Slide number right-aligned cleanly above the footer bar
    num_tb = slide.shapes.add_textbox(Inches(12.50), Inches(6.70), Inches(0.70), Inches(0.38))
    ntf = num_tb.text_frame
    ntf.margin_left = ntf.margin_right = ntf.margin_top = ntf.margin_bottom = 0
    np_ = ntf.paragraphs[0]
    np_.alignment = PP_ALIGN.RIGHT
    nr = np_.add_run()
    nr.text = str(slide_num)
    nr.font.name = "Arial"
    nr.font.size = Pt(16)
    nr.font.bold = True
    nr.font.color.rgb = BLACK

    # Bottom solid bright-blue footer bar matching template #43AEFF
    footer = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.0), Inches(7.12), SLIDE_W, Inches(0.38))
    _style_box(footer, border_pt=None, fill_color=FOOTER_BLUE)
    ftf = footer.text_frame
    ftf.vertical_anchor = MSO_ANCHOR.MIDDLE
    ftf.margin_left = Inches(0.15)
    ftf.margin_right = Inches(0.15)
    ftf.margin_top = Inches(0.01)
    ftf.margin_bottom = Inches(0.01)
    fp = ftf.paragraphs[0]
    fp.alignment = PP_ALIGN.CENTER
    fr = fp.add_run()
    fr.text = FOOTER_TEXT
    fr.font.name = "Arial"
    fr.font.size = Pt(15)
    fr.font.bold = True
    fr.font.color.rgb = BLACK


def _add_bordered_bullets(
    slide,
    bullets: Sequence[tuple[str | None, str]],
    *,
    left: float = 0.50,
    top: float = 1.35,
    width: float = 12.33,
    height: float = 5.38,
    font_name: str = "Arial",
    font_size: float = 16.5,
    space_after_pt: float = 8.0,
    bullet_prefix: str = "•  ",
) -> None:
    box = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    _style_box(box, border_pt=1.75, border_color=BLACK, fill_color=WHITE)
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = Inches(0.28)
    tf.margin_right = Inches(0.28)
    tf.margin_top = Inches(0.18)
    tf.margin_bottom = Inches(0.16)

    for idx, (lead, body) in enumerate(bullets):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.space_before = Pt(0)
        p.space_after = Pt(space_after_pt if idx < len(bullets) - 1 else 0)
        if bullet_prefix:
            rb = p.add_run()
            rb.text = bullet_prefix
            rb.font.name = font_name
            rb.font.size = Pt(font_size)
            rb.font.bold = True
            rb.font.color.rgb = BLACK
        if lead:
            rl = p.add_run()
            rl.text = lead
            rl.font.name = font_name
            rl.font.size = Pt(font_size)
            rl.font.bold = True
            rl.font.color.rgb = BLACK
        rm = p.add_run()
        rm.text = body
        rm.font.name = font_name
        rm.font.size = Pt(font_size)
        rm.font.bold = False
        rm.font.color.rgb = BLACK


def build_slide_1(prs: Presentation, blank_layout) -> None:
    slide = prs.slides.add_slide(blank_layout)
    _set_white_background(slide)

    # Top blue assessment banner
    hdr = slide.shapes.add_textbox(Inches(0.85), Inches(0.16), Inches(11.63), Inches(0.42))
    htf = hdr.text_frame
    htf.word_wrap = True
    hp = htf.paragraphs[0]
    hp.alignment = PP_ALIGN.CENTER
    hr = hp.add_run()
    hr.text = "SY B.TECH EDI PROJECT – PRESENTATION ASSESSMENT (2026–2027)"
    hr.font.name = "Arial"
    hr.font.size = Pt(16)
    hr.font.bold = True
    hr.font.color.rgb = BLUE_HEADER

    # Boxed project title
    title_box = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.95), Inches(0.82), Inches(11.43), Inches(1.18)
    )
    _style_box(title_box, border_pt=1.25, border_color=BLACK, fill_color=WHITE)
    ttf = title_box.text_frame
    ttf.word_wrap = True
    ttf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tp1 = ttf.paragraphs[0]
    tp1.alignment = PP_ALIGN.CENTER
    tp1.space_after = Pt(4)
    tr1 = tp1.add_run()
    tr1.text = "TITLE:- CROPSHIELD — RISK-AWARE SMART PRECISION SPRAYER"
    tr1.font.name = "Arial"
    tr1.font.size = Pt(24)
    tr1.font.bold = True
    tr1.font.color.rgb = BLACK

    tp2 = ttf.add_paragraph()
    tp2.alignment = PP_ALIGN.CENTER
    tr2 = tp2.add_run()
    tr2.text = "A Reliability-Gated, Weather-Aware Decision Framework for Tomato & Grape Protection"
    tr2.font.name = "Arial"
    tr2.font.size = Pt(15)
    tr2.font.bold = True
    tr2.font.color.rgb = DARK_SLATE

    # Metadata bar
    meta = slide.shapes.add_textbox(Inches(0.80), Inches(2.34), Inches(11.73), Inches(0.45))
    mtf = meta.text_frame
    mp = mtf.paragraphs[0]
    mp.alignment = PP_ALIGN.CENTER
    mr = mp.add_run()
    mr.text = "Branch:- CSE (AI & ML)          Track:- SY B.Tech EDI          Academic Year:- 2026–2027          Date:- Dec 2026"
    mr.font.name = "Arial"
    mr.font.size = Pt(15)
    mr.font.bold = True
    mr.font.color.rgb = BLACK

    # Left: Presented by label + bordered member box
    pb_lbl = slide.shapes.add_textbox(Inches(1.25), Inches(3.12), Inches(5.30), Inches(0.40))
    pp = pb_lbl.text_frame.paragraphs[0]
    pp.alignment = PP_ALIGN.CENTER
    pr = pp.add_run()
    pr.text = "Presented by"
    pr.font.name = "Arial"
    pr.font.size = Pt(18)
    pr.font.bold = True
    pr.font.color.rgb = BLACK

    pb_box = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(1.25), Inches(3.60), Inches(5.30), Inches(1.90)
    )
    _style_box(pb_box, border_pt=1.25, border_color=BLACK, fill_color=WHITE)
    ptf = pb_box.text_frame
    ptf.word_wrap = True
    ptf.vertical_anchor = MSO_ANCHOR.MIDDLE
    ptf.margin_left = Inches(0.28)
    ptf.margin_top = Inches(0.14)
    ptf.margin_bottom = Inches(0.14)
    members = [
        "1)  SHRIDEEP SHAURYA (1251030442)",
        "2)  SHUBH AGGARWAL (1251030197)",
        "3)  SHUBHAM N YADAV (1251030276)",
        "4)  SMITH PATIL (1251030005)",
    ]
    for i, mem in enumerate(members):
        p = ptf.paragraphs[0] if i == 0 else ptf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.space_after = Pt(6 if i < len(members) - 1 else 0)
        r = p.add_run()
        r.text = mem
        r.font.name = "Arial"
        r.font.size = Pt(16)
        r.font.color.rgb = BLACK

    # Right: Project Guide label + bordered guide box
    pg_lbl = slide.shapes.add_textbox(Inches(7.35), Inches(3.12), Inches(4.70), Inches(0.40))
    gp = pg_lbl.text_frame.paragraphs[0]
    gp.alignment = PP_ALIGN.CENTER
    gr = gp.add_run()
    gr.text = "Project Guide"
    gr.font.name = "Arial"
    gr.font.size = Pt(18)
    gr.font.bold = True
    gr.font.color.rgb = BLACK

    pg_box = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(7.35), Inches(3.60), Inches(4.70), Inches(0.85)
    )
    _style_box(pg_box, border_pt=1.25, border_color=BLACK, fill_color=WHITE)
    gtf = pg_box.text_frame
    gtf.vertical_anchor = MSO_ANCHOR.MIDDLE
    gp2 = gtf.paragraphs[0]
    gp2.alignment = PP_ALIGN.CENTER
    gr2 = gp2.add_run()
    gr2.text = "PROF. SONAL FATANGARE"
    gr2.font.name = "Arial"
    gr2.font.size = Pt(18)
    gr2.font.bold = True
    gr2.font.color.rgb = BLACK

    # Bottom Department & Institute block
    dept = slide.shapes.add_textbox(Inches(1.10), Inches(6.08), Inches(11.13), Inches(0.40))
    dp = dept.text_frame.paragraphs[0]
    dp.alignment = PP_ALIGN.CENTER
    dr = dp.add_run()
    dr.text = "DEPARTMENT OF COMPUTER SCIENCE AND ENGINEERING (AI & ML)"
    dr.font.name = "Arial"
    dr.font.size = Pt(17)
    dr.font.bold = True
    dr.font.color.rgb = BLACK

    inst = slide.shapes.add_textbox(Inches(1.10), Inches(6.62), Inches(11.13), Inches(0.45))
    ip = inst.text_frame.paragraphs[0]
    ip.alignment = PP_ALIGN.CENTER
    ir = ip.add_run()
    ir.text = "BRACT’S VISHWAKARMA INSTITUTE OF TECHNOLOGY, PUNE"
    ir.font.name = "Arial"
    ir.font.size = Pt(20)
    ir.font.bold = True
    ir.font.color.rgb = BLACK

    # Slide number
    n1 = slide.shapes.add_textbox(Inches(12.50), Inches(6.95), Inches(0.65), Inches(0.38))
    np1 = n1.text_frame.paragraphs[0]
    np1.alignment = PP_ALIGN.RIGHT
    nr1 = np1.add_run()
    nr1.text = "1"
    nr1.font.name = "Arial"
    nr1.font.size = Pt(16)
    nr1.font.bold = True
    nr1.font.color.rgb = BLACK


def build_presentation() -> Path:
    build_architecture_diagram(ARCH_PATH)

    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    blank_layout = prs.slide_layouts[6]

    # Slide 1: Title Slide
    build_slide_1(prs, blank_layout)

    # Slide 2: Introduction
    s2 = prs.slides.add_slide(blank_layout)
    _add_chrome(s2, 2, "Introduction")
    _add_bordered_bullets(
        s2,
        [
            (None, "CropShield is a safety-gated Tomato & Grape leaf decision-support app and water-only sprayer interlock prototype (not a certified prescription)."),
            (None, "Prevents unsafe blind predictions on blurry uploads, bare soil, or wrong crops before any spray recommendation is issued."),
            (None, "Runs purely in RAM (zero disk retention) through a Quality Gate and a 512-d ONNX Crop Gate filtering bare soil and non-target crops."),
            (None, "Classifies 14 Tomato & Grape leaf classes with temperature-scaled ResNet-18 ONNX Runtime on CPU (42.66 MB; 43–65.8 ms inference)."),
            (None, "Enforces Conformal sets, Entropy + Free-Energy OOD abstention (0.9618–0.9703 AUROC), and a 15-class soil-debiased field adapter."),
            (None, "Overlays Grad-CAM attention and a rough soil-suppressed HSV area map alongside hourly 48-hour IST Open-Meteo spray windows."),
            (None, "Selects No Spray, Consider Intervention, Delay & Reassess, or Expert Verification via Expected-Loss optimization."),
            (None, "Delivers cited PPQS CIB&RC/TNAU/ICAR-NRCG advice, 15 L tank math, EN/HI UI switch, 1-page Devanagari PDF, Voice messages, and RAG chatbot."),
        ],
        top=1.28,
        height=5.55,
        font_size=14.8,
        space_after_pt=6.0,
    )

    # Slide 3: Problem Statement
    s3 = prs.slides.add_slide(blank_layout)
    _add_chrome(s3, 3, "Problem Statement")
    _add_bordered_bullets(
        s3,
        [
            (None, "Standard plant-disease vision apps act as closed-world argmax classifiers: even blurry photos, dark frames, bare soil, or unsupported crops (such as onions or apples) receive a high-confidence Tomato/Grape disease label and trigger false sprays."),
            (None, "Real-world field domain shift drastically degrades lab-trained accuracy—dropping from 99.82% on held-out PlantVillage leaves (n = 2,224) to 28.67% raw accuracy on external wild PlantDoc photos (n = 879)—making un-gated model outputs unsafe for autonomous spraying."),
            (None, "A disease label alone never tells a farmer if upcoming rain or high wind will wash off sprays, what legally registered generic chemistry fits bacterial vs. fungal vs. mite vs. viral causes, or how to understand safety rules in English and Hindi."),
            (None, "Open-ended generative chatbots also risk hallucinating unverified pesticide doses or product brand names, violating Indian CIB&RC / Insecticides Act (1968) stewardship boundaries."),
        ],
        top=1.35,
        height=4.95,
        font_size=17.0,
        space_after_pt=12.0,
    )

    # Slide 4: Objectives
    s4 = prs.slides.add_slide(blank_layout)
    _add_chrome(s4, 4, "Objectives")
    _add_bordered_bullets(
        s4,
        [
            (None, "To audit PlantVillage (54,305 images; 67 within-class pHash duplicates removed) into zero-leakage Tomato & Grape splits benchmarked against external PlantDoc shift (879 images)."),
            (None, "To fine-tune ResNet-18 vs. MobileNetV3-small and export zero-PyTorch ONNX Runtime models (42.66 MB / 5.86 MB) calibrated via Temperature Scaling (T = 1.006)."),
            (None, "To chain Quality, Crop Identification, 15-Class Soil-Debiased Adapter, Conformal, and Free-Energy OOD gates so unfamiliar or noisy photos abstain safely."),
            (None, "To pair rough OpenCV HSV lesion segmentation & Grad-CAM explainability with 48h IST weather rules inside an Expected-Loss Policy cutting unnecessary sprays (89.24% → 8.17%)."),
            (None, "To enforce a water-only Arduino hardware relay interlock (3.0 s clamp, 3.5 s serial watchdog) unlocked strictly for Consider Intervention and locked OFF otherwise."),
            (None, "To deliver cited official CIB&RC/TNAU/ICAR guidance & deterministic tank/area math, EN/HI UI switching, 1-page PDFs, Voice messages, and RAG chat."),
        ],
        top=1.28,
        height=5.55,
        font_size=16.0,
        space_after_pt=10.0,
    )

    # Slide 5: TOOLS/TECHNOLOGY
    s5 = prs.slides.add_slide(blank_layout)
    _add_chrome(s5, 5, "TOOLS/TECHNOLOGY")
    _add_bordered_bullets(
        s5,
        [
            ("PyTorch & ONNX Runtime (1.32.0) – ", "Two-stage Colab T4 transfer learning exported to zero-PyTorch CPU ONNX inference (ResNet-18 & MobileNetV3-small)."),
            ("OpenCV (5.0), Pillow & SciPy 2D-DCT – ", "RAM sharpness/exposure Quality Gate, 64-bit pHash deduplication (Hamming <= 4), and HSV lesion overlays."),
            ("Scikit-Learn & Calibration – ", "Temperature Scaling (T = 1.006), Split Conformal sets, Energy OOD detection, and 512-d Crop/Field Adapters."),
            ("Streamlit Web Dashboard – ", "7-view persistent EN/HI portal (Overview, Diagnostics, Field Zones, Advisory, Ask CropShield, Voice Mode, Research)."),
            ("Open-Meteo API & YAML Rules – ", "Hourly 48h IST spray timing windows checking FAO drift & Cornell 4-hour rainfastness (plus manual fallback)."),
            ("fpdf2 (2.9.0) & uharfbuzz (0.57.0) – ", "Single-page A4 multilingual PDF generator with NotoSansDevanagari OpenType cluster shaping."),
            ("Hybrid RAG Grounded Chatbot – ", "BM25 + INT8 multilingual-e5-small ONNX Q&A with safety guardrails and numeric verifier (0% dose hallucination)."),
            ("Pytest & Arduino Serial HIL – ", "Automated static-import, i18n key parity, single-page PDF, chatbot safety, and 3.5 s watchdog verification."),
        ],
        top=1.28,
        height=5.55,
        font_size=14.8,
        space_after_pt=6.0,
        bullet_prefix="",
    )

    # Slide 6: MATERIAL/COMPONENTS
    s6 = prs.slides.add_slide(blank_layout)
    _add_chrome(s6, 6, "MATERIAL/COMPONENTS")
    _add_bordered_bullets(
        s6,
        [
            ("Leaf & Field Image Datasets – ", "PlantVillage (22,155 target + 32,083 OOD crops), PlantDoc (879 shift), 64 grouped seedlings & 15 onion captures."),
            ("Pre-Inference Safety Filters – ", "RAM-only file validator (<=15 MB, >=64x64, blur/brightness) + foliar green & 512-d L2 Crop Gate stopping bare soil/onions."),
            ("Calibrated Vision & Adapter – ", "ResNet-18 ONNX backbone + Temperature Scaler + Conformal sets + 15-class soil-debiased head with OOD sink class."),
            ("Lesion, Weather & Policy Core – ", "HSV + Grad-CAM explainer, 48h IST weather/manual fallback client, and 4-action Expected-Loss decision policy."),
            ("Cited Advisory & Calculator – ", "configs/advisory.csv (14 rows from PPQS CIB&RC, TNAU, ICAR-NRCG) + deterministic 15 L tank/acre arithmetic helper."),
            ("Water-Only Spray Hardware – ", "Arduino / ESP32 + 5V relay + clean water pump + DHT22 sensor with 3.0 s max pulse & 3.5 s timeout safety lock."),
            ("Bilingual PDF, Chat & Voice – ", "i18n/{en,hi}.json bilingual catalog, 49-chunk KB, 1-page PDF, Ask CropShield RAG, and EN/HI Piper/Whisper Voice Mode."),
        ],
        top=1.28,
        height=5.55,
        font_size=15.0,
        space_after_pt=7.5,
        bullet_prefix="",
    )

    # Slide 7: Methodology
    s7 = prs.slides.add_slide(blank_layout)
    _add_chrome(s7, 7, "Methodology")
    # Center the generated methodology architecture cleanly between title and footer
    fc_w, fc_h = Image.open(ARCH_PATH).size
    target_fc_h = 5.65
    disp_fc_w = target_fc_h * (fc_w / fc_h)
    fc_x = (13.3333333 - disp_fc_w) / 2.0
    pic_arch = s7.shapes.add_picture(
        str(ARCH_PATH), Inches(fc_x), Inches(1.20), height=Inches(target_fc_h)
    )
    pic_arch.line.fill.solid()
    pic_arch.line.color.rgb = IMG_BORDER
    pic_arch.line.width = Pt(0.75)

    # Slide 8: Project screenshot (2 side-by-side application screens)
    s8 = prs.slides.add_slide(blank_layout)
    _add_chrome(s8, 8, "Project screenshot")
    img_left = FIG_DIR / "screen_01_overview.png"
    img_right = FIG_DIR / "screen_02_diagnostics_diseased.png"
    target_h = 4.95
    w_l, h_l = Image.open(img_left).size
    w_r, h_r = Image.open(img_right).size
    disp_w_l = target_h * (w_l / h_l)
    disp_w_r = target_h * (w_r / h_r)
    gap_in = 0.50
    start_x = (13.3333333 - (disp_w_l + gap_in + disp_w_r)) / 2.0
    top_y = 1.48

    pic_l = s8.shapes.add_picture(
        str(img_left), Inches(start_x), Inches(top_y), height=Inches(target_h)
    )
    pic_l.line.fill.solid()
    pic_l.line.color.rgb = IMG_BORDER
    pic_l.line.width = Pt(0.75)

    pic_r = s8.shapes.add_picture(
        str(img_right), Inches(start_x + disp_w_l + gap_in), Inches(top_y), height=Inches(target_h)
    )
    pic_r.line.fill.solid()
    pic_r.line.color.rgb = IMG_BORDER
    pic_r.line.width = Pt(0.75)

    # Slide 9: Project screenshot (1 centered application screen)
    s9 = prs.slides.add_slide(blank_layout)
    _add_chrome(s9, 9, "Project screenshot")
    img_center = FIG_DIR / "screen_04_advisory_safety.png"
    w_c, h_c = Image.open(img_center).size
    target_h_c = 5.45
    disp_w_c = target_h_c * (w_c / h_c)
    center_x = (13.3333333 - disp_w_c) / 2.0
    pic_c = s9.shapes.add_picture(
        str(img_center), Inches(center_x), Inches(1.30), height=Inches(target_h_c)
    )
    pic_c.line.fill.solid()
    pic_c.line.color.rgb = IMG_BORDER
    pic_c.line.width = Pt(0.75)

    # Slide 10: Future Enhancements (5 headings x 2 indented sub-bullets each, matching Template Slide 10)
    s10 = prs.slides.add_slide(blank_layout)
    _add_chrome(s10, 10, "Future Enhancements")
    box10 = s10.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.50), Inches(1.26), Inches(12.33), Inches(5.60)
    )
    _style_box(box10, border_pt=1.5, border_color=BLACK, fill_color=WHITE)
    tf10 = box10.text_frame
    tf10.word_wrap = True
    tf10.vertical_anchor = MSO_ANCHOR.TOP
    tf10.margin_left = Inches(0.28)
    tf10.margin_right = Inches(0.25)
    tf10.margin_top = Inches(0.12)
    tf10.margin_bottom = Inches(0.10)

    future_groups = [
        (
            "1. Multi-Site Field Data & Open-Set Crop Encoder",
            [
                "Collect geo-diverse diseased field images to close the 28.67% PlantDoc shift gap and cut 46.30% Crop Gate rejections.",
                "Adopt an open-set crop encoder hardened against field weeds and confounders (such as onion_13.jpg).",
            ],
        ),
        (
            "2. Formal Agronomist & Native-Speaker Validation Sign-Off",
            [
                "Complete licensed agronomist review for UNVERIFIED advisory rows (Bacterial Spot, Late Blight, Mites) before publishing doses.",
                "Finalize native-speaker review of Hindi (hi) pesticide safety terminology and Devanagari PDF translations.",
            ],
        ),
        (
            "3. Region-Specific Crop Extension & Agronomic Expansion",
            [
                "Extend verified disease classes and cited CIB&RC advisories beyond Tomato and Grape.",
                "Add region-specific state extension advisories and verified translations alongside English and Hindi.",
            ],
        ),
        (
            "4. Expert-Annotated Lesion Severity & Orchard Spray Maps",
            [
                "Replace rough unvalidated HSV color heuristics with segmentation trained on human-annotated severity masks.",
                "Aggregate geo-tagged Field Zones captures into block-level treatment heatmaps.",
            ],
        ),
        (
            "5. Farmer Field Comprehension & Edge Memory Optimization",
            [
                "Run structured farmer comprehension trials (recording sample size n) on bilingual PDF cards and diagnostics.",
                "Lazy-load quantized ONNX and RAG weights to keep RAM comfortably within lightweight cloud and mobile deployment limits.",
            ],
        ),
    ]
    p_idx = 0
    for gi, (heading, subs) in enumerate(future_groups):
        p = tf10.paragraphs[0] if p_idx == 0 else tf10.add_paragraph()
        p_idx += 1
        p.space_before = Pt(4.5 if gi > 0 else 0)
        p.space_after = Pt(1.5)
        rh = p.add_run()
        rh.text = heading
        rh.font.name = "Times New Roman"
        rh.font.size = Pt(14.5)
        rh.font.bold = True
        rh.font.color.rgb = BLACK
        for s_i, sub in enumerate(subs):
            sp = tf10.add_paragraph()
            p_idx += 1
            sp.space_before = Pt(0)
            sp.space_after = Pt(1.5)
            rs = sp.add_run()
            rs.text = f"    •  {sub}"
            rs.font.name = "Times New Roman"
            rs.font.size = Pt(13.2)
            rs.font.color.rgb = BLACK

    # Slide 11: References
    s11 = prs.slides.add_slide(blank_layout)
    _add_chrome(s11, 11, "References")
    refs = [
        ("[1] ", "S. P. Mohanty, D. P. Hughes, and M. Salathé, “Using deep learning for image-based plant disease detection,” Front. Plant Sci., vol. 7, Art. 1419, 2016."),
        ("[2] ", "D. Singh et al., “PlantDoc: A dataset for visual plant disease detection,” in Proc. ACM IKDD CoDS & COMAD, 2020, pp. 249–253."),
        ("[3] ", "C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, “On calibration of modern neural networks,” in Proc. ICML, 2017, pp. 1321–1330."),
        ("[4] ", "Y. Geifman and R. El-Yaniv, “Selective classification for deep neural networks,” in Adv. Neural Inf. Process. Syst. (NeurIPS), vol. 30, 2017."),
        ("[5] ", "D. Hendrycks and K. Gimpel, “A baseline for detecting misclassified and out-of-distribution examples in neural networks,” in Proc. ICLR, 2017."),
        ("[6] ", "W. Liu, X. Wang, J. Owens, and Y. Li, “Energy-based out-of-distribution detection,” in Adv. Neural Inf. Process. Syst. (NeurIPS), vol. 33, 2020."),
        ("[7] ", "K. He, X. Zhang, S. Ren, and J. Sun, “Deep residual learning for image recognition,” in Proc. IEEE CVPR, 2016, pp. 770–778."),
        ("[8] ", "A. Howard et al., “Searching for MobileNetV3,” in Proc. IEEE/CVF ICCV, 2019, pp. 1314–1324."),
        ("[9] ", "Open-Meteo API (https://api.open-meteo.com); FAO Guidelines on Ground Application of Pesticides (2001) & Cornell PSEP Rainfastness."),
        ("[10] ", "PPQS CIB&RC, TNAU Agritech Portal, NHB, ICAR-IIHR, ICAR-NRCG Annexure-5 & The Insecticides Act, 1968 (Govt. of India)."),
    ]
    _add_bordered_bullets(
        s11,
        refs,
        top=1.26,
        height=5.60,
        font_name="Arial",
        font_size=14.5,
        space_after_pt=6.0,
        bullet_prefix="",
    )

    # Slide 12: Thank You
    s12 = prs.slides.add_slide(blank_layout)
    _add_chrome(s12, 12, None)
    ty = s12.shapes.add_textbox(Inches(1.0), Inches(2.15), Inches(11.333333), Inches(2.50))
    ty_tf = ty.text_frame
    ty_tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tp = ty_tf.paragraphs[0]
    tp.alignment = PP_ALIGN.CENTER
    tr = tp.add_run()
    tr.text = "Thank You"
    tr.font.name = "Times New Roman"
    tr.font.size = Pt(60)
    tr.font.bold = True
    tr.font.color.rgb = BLACK

    prs.save(str(OUT_PPTX_PATH))
    return OUT_PPTX_PATH


if __name__ == "__main__":
    out = build_presentation()
    print(f"Generated: {out}")
