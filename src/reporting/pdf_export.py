"""Part 4: Single-page A4 high-contrast PDF report generator in selected language (en / hi / mr).

Uses fpdf2 + uharfbuzz text shaping with bundled NotoSans and NotoSansDevanagari fonts so
Hindi and Marathi conjuncts render cleanly with zero missing-glyph boxes.
"""

from __future__ import annotations

import io
from bisect import bisect_left
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from fpdf import FPDF
from fpdf.fonts import TTFFont
from PIL import Image

from src.decision.policy import (
    ACTION_DELAY,
    ACTION_EXPERT,
    ACTION_INTERVENE,
    ACTION_MONITOR,
)
from src.i18n.catalog import (
    IST,
    format_ist_datetime,
    format_ist_window,
    localize_action,
    localize_class,
    localize_crop,
    localize_reason_keys,
    localize_schedule_summary,
    normalize_lang,
    t,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_FONT_DIR = _REPO_ROOT / "assets" / "fonts"


def _rgb_to_png_bytes(rgb: np.ndarray, max_dim: int = 480) -> io.BytesIO:
    pil = Image.fromarray(np.asarray(rgb, dtype=np.uint8)).convert("RGB")
    w, h = pil.size
    if max(w, h) > max_dim:
        scale = float(max_dim) / float(max(w, h))
        pil = pil.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    buf.seek(0)
    return buf


def _resolve_status_badge(result: Any, lang: str) -> tuple[str, tuple[int, int, int]]:
    quality = getattr(result, "quality", None)
    crop = getattr(result, "crop_result", None)
    decision = getattr(result, "decision", None)
    preds = list(getattr(result, "top_predictions", []) or [])

    if quality is not None and not quality.passed:
        return t("status.retake_photo", lang), (185, 28, 28)
    if crop is not None and not crop.supported:
        if crop.name == "unrecognized":
            return t("status.unsure_expert", lang), (180, 83, 9)
        return t("status.unsupported_crop", lang), (71, 85, 105)
    if decision is not None and decision.abstained:
        return t("status.unsure_expert", lang), (180, 83, 9)
    if preds:
        top_cls = str(preds[0].get("class_name", ""))
        if top_cls.lower().endswith("___healthy"):
            return t("status.healthy", lang), (22, 101, 52)
        return t("status.disease_detected", lang), (185, 28, 28)
    return t("status.unsure_expert", lang), (180, 83, 9)


def _translate_unit(unit: str, lang: str) -> str:
    u = (unit or "").strip().lower()
    mapping = {
        "g": "pdf.unit_g",
        "ml": "pdf.unit_ml",
        "l": "pdf.unit_l",
        "acre": "pdf.unit_acre",
        "hectare": "pdf.unit_hectare",
        "days": "pdf.unit_days",
    }
    if u in mapping:
        return t(mapping[u], lang)
    return unit


def _translate_label_field(val: str | None, lang: str) -> str:
    s = (val or "").strip()
    if not s or s.upper() == "N/A":
        return t("common.na", lang)
    if "follow" in s.lower() and "label" in s.lower():
        return t("pdf.follow_label", lang)
    return s


def _localized_source_title(guidance: dict[str, Any] | None, lang: str) -> str:
    if not guidance:
        return t("pdf.src_policy", lang)
    url = str(guidance.get("source_url") or "")
    if "nrcgrapes" in url:
        return t("pdf.src_nrcg", lang)
    if "insecticide" in url.lower():
        return t("pdf.src_ppqs_insecticide", lang)
    if "Fungicide" in url or "fungicide" in url:
        return t("pdf.src_ppqs_fungicide", lang)
    if "tnau.ac.in" in url:
        return t("pdf.src_tnau", lang)
    return t("pdf.src_policy", lang)


def _shape_text_cluster_split(
    font_self: TTFFont,
    text: str,
    font_size_pt: float,
    text_shaping_params: dict[str, Any] | None,
) -> Sequence[dict[str, Any]]:
    """Shape text via HarfBuzz while distributing cluster codepoints cleanly across GSUB glyphs.

    Stock fpdf2 assigns all Unicode scalars of a multi-glyph cluster to the first glyph and leaves
    trailing glyphs unmapped (causing CID bytes like \\x04 or \\n during PDF text extraction).
    Distributing codepoints sequentially keeps both visual shaping and PDF ToUnicode clean.
    """
    if not text:
        return []
    glyph_infos, glyph_positions = font_self.perform_harfbuzz_shaping(
        text, font_size_pt, text_shaping_params
    )

    def _cluster_for_idx(clusters: list[int], idx: int) -> int:
        pos = bisect_left(clusters, idx)
        if pos == 0:
            return clusters[0]
        if pos == len(clusters) or clusters[pos] != idx:
            return clusters[pos - 1]
        return clusters[pos]

    cluster_list = sorted({int(gi.cluster) for gi in glyph_infos})
    cluster_chars: dict[int, list[int]] = {}
    for i, ch in enumerate(text):
        cluster_chars.setdefault(_cluster_for_idx(cluster_list, i), []).append(ord(ch))

    cluster_glyph_idxs: dict[int, list[int]] = {}
    for seq_idx, gi in enumerate(glyph_infos):
        cluster_glyph_idxs.setdefault(int(gi.cluster), []).append(seq_idx)

    per_seq_unicodes: dict[int, tuple[int, ...]] = {}
    for cl, seqs in cluster_glyph_idxs.items():
        codes = cluster_chars.get(cl, [])
        g, n = len(seqs), len(codes)
        if n == 0:
            continue
        if n >= g:
            base, rem = divmod(n, g)
            offset = 0
            for j, seq in enumerate(seqs):
                take = base + (1 if j < rem else 0)
                per_seq_unicodes[seq] = tuple(codes[offset : offset + take])
                offset += take
        else:
            for j, seq in enumerate(seqs):
                per_seq_unicodes[seq] = (codes[j],) if j < n else ()

    text_info: list[dict[str, Any]] = []
    for cluster_seq, gi in enumerate(glyph_infos):
        u_tup = per_seq_unicodes.get(cluster_seq, ())
        gname = font_self.ttfont.getGlyphName(gi.codepoint)
        gwidth = round(font_self.scale * font_self.ttfont["hmtx"].metrics[gname][0])
        glyph = font_self.subset.get_glyph(
            glyph=gi.codepoint,
            unicode=u_tup,
            glyph_name=gname,
            glyph_width=gwidth,
        )
        if glyph is None:
            continue
        gp = glyph_positions[cluster_seq]
        force_pos = (
            gwidth != gp.x_advance
            or gp.x_offset != 0
            or gp.y_offset != 0
            or gp.y_advance != 0
        )
        text_info.append(
            {
                "mapped_char": font_self.subset.pick_glyph(glyph),
                "x_advance": gp.x_advance,
                "y_advance": gp.y_advance,
                "x_offset": gp.x_offset,
                "y_offset": gp.y_offset,
                "force_positioning": force_pos,
            }
        )
    return text_info


class _ClusterSplitTTFFont(TTFFont):
    """Per-report TTFFont subclass keeping cluster-level ToUnicode clean on HarfBuzz glyphs."""

    __slots__ = ()

    def shape_text(
        self,
        text: str,
        font_size_pt: float,
        text_shaping_params: dict[str, Any] | None,
    ) -> Sequence[dict[str, Any]]:
        return _shape_text_cluster_split(self, text, font_size_pt, text_shaping_params)


def _attach_clean_cluster_shaping(pdf: FPDF) -> None:
    """Bind clean cluster-split HarfBuzz ToUnicode shaper onto all TTFFont instances of `pdf`."""
    for font_obj in pdf.fonts.values():
        if isinstance(font_obj, TTFFont):
            font_obj.__class__ = _ClusterSplitTTFFont


def _class_guidance_text(
    class_id: str | None,
    field_name: str,
    fallback_key: str,
    lang: str,
) -> str:
    if class_id:
        candidate = f"adv_row.{class_id}.{field_name}"
        translated = t(candidate, lang)
        if translated != candidate:
            return translated
    return t(fallback_key, lang)


def generate_diagnostic_pdf_bytes(
    result: Any,
    filename: str = "upload.jpg",
    sector_id: str | None = None,
    lang: str = "en",
    location_label: str | None = None,
    orig_rgb: np.ndarray | None = None,
) -> bytes:
    """Render an uncluttered, high-contrast 1-page A4 report exclusively in `lang`."""
    code = normalize_lang(lang)
    del filename  # internal temp name kept out of translated body prose

    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=False, margin=7.0)
    pdf.set_margins(left=10.0, top=8.0, right=10.0)

    # Register bundled Latin & Devanagari Noto fonts + enable HarfBuzz shaping
    latin_reg = _FONT_DIR / "NotoSans-Regular.ttf"
    latin_bold = _FONT_DIR / "NotoSans-Bold.ttf"
    dev_reg = _FONT_DIR / "NotoSansDevanagari-Regular.ttf"
    dev_bold = _FONT_DIR / "NotoSansDevanagari-Bold.ttf"

    pdf.add_font("NotoLatin", "", str(latin_reg))
    pdf.add_font("NotoLatin", "B", str(latin_bold))
    pdf.add_font("NotoDev", "", str(dev_reg))
    pdf.add_font("NotoDev", "B", str(dev_bold))
    _attach_clean_cluster_shaping(pdf)

    primary_font = "NotoDev" if code == "hi" else "NotoLatin"
    fallback_font = ["NotoLatin"] if code == "hi" else ["NotoDev"]
    pdf.set_font(primary_font, "", 9.0)
    pdf.set_fallback_fonts(fallback_font)
    pdf.set_text_shaping(use_shaping_engine=True)

    pdf.add_page()
    W = 190.0
    X0 = 10.0

    def _font(style: str = "", size: float = 9.0, rgb_color: tuple[int, int, int] = (15, 23, 42)) -> None:
        pdf.set_font(primary_font, style, size)
        pdf.set_text_color(*rgb_color)

    def _section_heading(title: str, y_pos: float) -> float:
        pdf.set_xy(X0, y_pos)
        pdf.set_fill_color(241, 245, 249)
        pdf.set_draw_color(203, 213, 225)
        _font("B", 9.5, (15, 23, 42))
        pdf.cell(W, 6.0, f"  {title}", border="B", fill=True, new_x="LMARGIN", new_y="NEXT")
        return pdf.get_y() + 1.5

    # ==================================================================
    # 1. HEADER BAR
    # ==================================================================
    y = 8.0
    pdf.set_fill_color(20, 83, 45)
    pdf.rect(X0, y, W, 18.0, style="F")

    _font("B", 15.0, (255, 255, 255))
    pdf.set_xy(X0 + 4.0, y + 2.5)
    pdf.cell(95.0, 6.5, t("app.brand_name", code))

    _font("", 8.5, (220, 252, 231))
    pdf.set_xy(X0 + 4.0, y + 9.5)
    pdf.cell(95.0, 5.0, t("pdf.header_subtitle", code))

    now_str = format_ist_datetime(datetime.now(IST), code)
    loc_text = (location_label or sector_id or "").strip() or t("common.na", code)
    lang_display = t(f"lang.{code}", code)

    _font("", 8.0, (240, 253, 244))
    pdf.set_xy(X0 + 102.0, y + 2.2)
    pdf.cell(84.0, 4.3, f"{t('pdf.dt_label', code)}: {now_str}", align="R")
    pdf.set_xy(X0 + 102.0, y + 6.8)
    pdf.cell(84.0, 4.3, f"{t('pdf.loc_label', code)}: {loc_text}", align="R")
    pdf.set_xy(X0 + 102.0, y + 11.4)
    pdf.cell(84.0, 4.3, f"{t('pdf.lang_label', code)}: {lang_display}", align="R")

    y = 28.0

    # ==================================================================
    # 2. UPLOADED LEAF PHOTO & AFFECTED-AREA OVERLAY SIDE BY SIDE
    # ==================================================================
    y = _section_heading(t("pdf.sec_images", code), y)
    quality = getattr(result, "quality", None)
    severity = getattr(result, "severity", None)
    photo_rgb = orig_rgb if orig_rgb is not None else getattr(quality, "rgb_array", None)
    overlay_rgb = getattr(severity, "overlay_rgb", None)

    img_box_w = 40.0
    img_box_h = 26.0
    col_w = 92.0

    # Left card: original uploaded leaf
    pdf.set_draw_color(203, 213, 225)
    pdf.set_fill_color(248, 250, 252)
    pdf.rect(X0, y, col_w, 33.0, style="DF")
    if photo_rgb is not None:
        pdf.image(_rgb_to_png_bytes(photo_rgb), x=X0 + 26.0, y=y + 1.5, w=img_box_w, h=img_box_h, keep_aspect_ratio=True)
    else:
        _font("", 8.0, (100, 116, 139))
        pdf.set_xy(X0 + 2.0, y + 12.0)
        pdf.cell(col_w - 4.0, 5.0, t("pdf.no_overlay", code), align="C")
    _font("B", 8.0, (51, 65, 85))
    pdf.set_xy(X0 + 2.0, y + 28.0)
    pdf.cell(col_w - 4.0, 4.2, t("pdf.orig_photo", code), align="C")

    # Right card: HSV affected-area overlay
    rx0 = X0 + col_w + 6.0
    pdf.rect(rx0, y, col_w, 33.0, style="DF")
    if overlay_rgb is not None:
        pdf.image(_rgb_to_png_bytes(overlay_rgb), x=rx0 + 26.0, y=y + 1.5, w=img_box_w, h=img_box_h, keep_aspect_ratio=True)
    else:
        _font("", 8.0, (100, 116, 139))
        pdf.set_xy(rx0 + 2.0, y + 12.0)
        pdf.cell(col_w - 4.0, 5.0, t("pdf.no_overlay", code), align="C")
    _font("B", 8.0, (51, 65, 85))
    pdf.set_xy(rx0 + 2.0, y + 28.0)
    pdf.cell(col_w - 4.0, 4.2, t("pdf.overlay_photo", code), align="C")

    y += 35.0

    # ==================================================================
    # 3. RESULT: CROP, DISEASE + CONFIDENCE, STATUS BADGE
    # ==================================================================
    y = _section_heading(t("pdf.sec_result", code), y)
    crop_res = getattr(result, "crop_result", None)
    preds = list(getattr(result, "top_predictions", []) or [])
    rel = dict(getattr(result, "reliability", {}) or {})
    decision = getattr(result, "decision", None)
    abstained = bool(getattr(decision, "abstained", rel.get("abstain", False)))

    top_class_id = str(preds[0]["class_name"]) if (preds and not abstained) else None
    top_conf_pct = f"{float(preds[0]['probability']) * 100.0:.1f}%" if (preds and not abstained) else None

    if crop_res is not None:
        crop_disp = localize_crop(crop_res.name, code)
    elif top_class_id and "___" in top_class_id:
        crop_disp = localize_crop(top_class_id.split("___")[0], code)
    else:
        crop_disp = t("common.unknown", code)

    if top_class_id:
        disease_disp = localize_class(top_class_id, code)
        conf_disp = top_conf_pct or t("common.na", code)
    elif crop_res is not None and not crop_res.supported:
        disease_disp = t("adv.retake_or_expert", code)
        conf_disp = f"{crop_res.confidence * 100.0:.1f}%"
    else:
        disease_disp = t("adv.retake_or_expert", code)
        c_val = rel.get("calibrated_confidence") or rel.get("max_confidence")
        conf_disp = f"{float(c_val) * 100.0:.1f}%" if c_val is not None else t("common.na", code)

    badge_text, badge_rgb = _resolve_status_badge(result, code)

    pdf.set_draw_color(203, 213, 225)
    pdf.set_fill_color(255, 255, 255)
    res_card_y = y
    pdf.rect(X0, res_card_y, W, 23.0, style="DF")

    # Badge pill top-right inside Result card
    pdf.set_fill_color(*badge_rgb)
    _font("B", 8.5, (255, 255, 255))
    pdf.set_xy(X0 + 126.0, res_card_y + 2.2)
    pdf.cell(61.0, 6.0, badge_text, fill=True, align="C")

    _font("B", 9.0, (51, 65, 85))
    pdf.set_xy(X0 + 3.0, res_card_y + 2.5)
    pdf.cell(42.0, 5.2, f"{t('pdf.crop_detected', code)}:")
    _font("B", 9.5, (15, 23, 42))
    pdf.cell(78.0, 5.2, crop_disp)

    _font("B", 9.0, (51, 65, 85))
    pdf.set_xy(X0 + 3.0, res_card_y + 8.5)
    pdf.cell(42.0, 5.2, f"{t('pdf.disease_detected', code)}:")
    _font("B", 9.5, (15, 23, 42))
    pdf.multi_cell(140.0, 4.8, disease_disp, align="L")

    _font("B", 9.0, (51, 65, 85))
    pdf.set_xy(X0 + 3.0, res_card_y + 17.5)
    pdf.cell(42.0, 4.8, f"{t('pdf.confidence', code)}:")
    _font("", 9.0, (15, 23, 42))
    pdf.cell(45.0, 4.8, conf_disp)

    y = res_card_y + 25.0

    # ==================================================================
    # 4. AFFECTED LEAF AREA (% + ROUGH ESTIMATE NOTE)
    # ==================================================================
    y = _section_heading(t("pdf.sec_area", code), y)
    area_pct = getattr(severity, "affected_area_pct", None)
    area_str = f"{float(area_pct):.2f}%" if area_pct is not None else t("common.na", code)

    pdf.set_fill_color(248, 250, 252)
    pdf.rect(X0, y, W, 11.5, style="DF")
    _font("B", 11.0, (15, 23, 42))
    pdf.set_xy(X0 + 3.0, y + 1.5)
    pdf.cell(26.0, 8.0, area_str)
    _font("", 8.2, (71, 85, 105))
    pdf.set_xy(X0 + 30.0, y + 1.8)
    pdf.multi_cell(157.0, 4.0, t("pdf.area_rough_note", code), align="L")
    y += 13.5

    # ==================================================================
    # 5. RECOMMENDED ACTION IN ONE LINE + REASONS
    # ==================================================================
    y = _section_heading(t("pdf.sec_action", code), y)
    action_en = getattr(decision, "action", ACTION_EXPERT)
    action_key = getattr(decision, "action_key", "")
    action_disp = localize_action(action_en, code, action_key=action_key)
    relay = getattr(result, "relay", None)
    pump_on = bool(getattr(relay, "pump_on", False))

    act_colors = {
        ACTION_INTERVENE: (185, 28, 28),
        ACTION_DELAY: (180, 83, 9),
        ACTION_MONITOR: (22, 101, 52),
        ACTION_EXPERT: (71, 85, 105),
    }
    a_col = act_colors.get(action_en, (71, 85, 105))

    act_y = y
    pdf.set_draw_color(*a_col)
    pdf.set_fill_color(255, 255, 255)
    pdf.rect(X0, act_y, W, 24.0, style="DF")

    pdf.set_fill_color(*a_col)
    _font("B", 9.5, (255, 255, 255))
    pdf.set_xy(X0 + 2.5, act_y + 2.0)
    pdf.cell(94.0, 6.2, action_disp, fill=True)

    _font("B", 7.8, (51, 65, 85))
    pdf.set_xy(X0 + 99.0, act_y + 2.3)
    relay_txt = t("pdf.relay_on", code) if pump_on else t("pdf.relay_off", code)
    pdf.cell(88.5, 5.5, f"{t('pdf.pump_relay', code)}: {relay_txt}", align="R")

    r_keys = getattr(decision, "reason_keys", None) or []
    r_fb = getattr(decision, "reasons", None) or []
    loc_reasons = localize_reason_keys(r_keys, r_fb, code)
    if crop_res is not None and not crop_res.supported and not loc_reasons:
        loc_reasons = [t(crop_res.message_key, code, **crop_res.message_params)]

    _font("", 8.2, (15, 23, 42))
    pdf.set_xy(X0 + 3.0, act_y + 9.5)
    reason_block = " | ".join(loc_reasons[:3]) if loc_reasons else action_disp
    pdf.multi_cell(W - 6.0, 4.1, reason_block, align="L")
    y = act_y + 26.0

    # ==================================================================
    # 6. CONDITIONAL SPRAY / NON-SPRAY GUIDANCE + TIMING & WEATHER
    # ==================================================================
    advisory = dict(getattr(result, "advisory", {}) or {})
    chem_allowed = (
        action_en == ACTION_INTERVENE
        and bool(advisory.get("chemical_advice_allowed", False))
        and bool(top_class_id)
        and (not str(top_class_id).lower().endswith("___healthy"))
        and (quality is None or quality.passed)
        and (crop_res is None or crop_res.supported)
        and not abstained
    )
    guidance = advisory.get("guidance")
    qty = dict(advisory.get("quantity", {}) or {})
    weather = getattr(result, "weather", None)

    sec6_title = t("pdf.sec_spray", code) if chem_allowed else t("pdf.sec_no_spray", code)
    y = _section_heading(sec6_title, y)
    sec6_y = y
    box_h = 54.0
    pdf.set_draw_color(203, 213, 225)
    pdf.set_fill_color(248, 250, 252)
    pdf.rect(X0, sec6_y, W, box_h, style="DF")

    cur_y = sec6_y + 2.2
    if chem_allowed and isinstance(guidance, dict):
        ai_txt = f"{guidance.get('active_ingredient', '')} ({guidance.get('frac_irac_group', '')})".strip()
        u_disp = _translate_unit(str(qty.get("dose_unit") or guidance.get("dose_unit") or ""), code)
        dmin = qty.get("dose_min_per_litre")
        dmax = qty.get("dose_max_per_litre")
        dose_disp = (
            f"{dmin} {u_disp} / {t('pdf.unit_l', code)}"
            if dmin == dmax
            else f"{dmin} - {dmax} {u_disp} / {t('pdf.unit_l', code)}"
        )

        tmin = qty.get("tank_product_min")
        tmax = qty.get("tank_product_max")
        tank_l = qty.get("tank_litres", 15.0)
        tank_disp = (
            f"{tmin} {u_disp}" if tmin == tmax else f"{tmin} - {tmax} {u_disp}"
        )
        if qty.get("area_calculated"):
            a_u_disp = _translate_unit(str(qty.get("area_unit", "acre")), code)
            a_min = qty.get("area_product_min")
            a_max = qty.get("area_product_max")
            a_qty_str = f"{a_min} {u_disp}" if a_min == a_max else f"{a_min} - {a_max} {u_disp}"
            w_min = qty.get("spray_volume_l_min")
            w_max = qty.get("spray_volume_l_max")
            w_str = f"{w_min}" if w_min == w_max else f"{w_min}-{w_max}"
            area_line = (
                f"{t('pdf.qty_area', code, area=qty.get('area_value'), unit=a_u_disp, water=w_str)}: {a_qty_str}"
            )
        else:
            area_line = None

        max_sp = _translate_label_field(guidance.get("max_applications_per_season"), code)
        min_int = _translate_label_field(guidance.get("min_interval_days"), code)

        _font("B", 8.8, (15, 23, 42))
        pdf.set_xy(X0 + 3.0, cur_y)
        pdf.cell(W - 6.0, 4.6, f"{t('pdf.ai_group', code)}: {ai_txt}")
        cur_y += 5.0

        _font("", 8.5, (15, 23, 42))
        pdf.set_xy(X0 + 3.0, cur_y)
        pdf.cell(92.0, 4.5, f"{t('pdf.dose_per_l', code)}: {dose_disp}")
        pdf.cell(92.0, 4.5, f"{t('pdf.qty_tank', code, tank=tank_l)}: {tank_disp}")
        cur_y += 4.8

        if area_line:
            pdf.set_xy(X0 + 3.0, cur_y)
            pdf.cell(W - 6.0, 4.4, area_line)
            cur_y += 4.7

        pdf.set_xy(X0 + 3.0, cur_y)
        pdf.cell(W - 6.0, 4.4, f"{t('pdf.sprays_interval', code)}: {max_sp} / {min_int}")
        cur_y += 5.2

        # Mite reminder when spider mites are handled with acaricide
        if advisory.get("disease_type") == "mite":
            _font("B", 8.0, (124, 45, 18))
            pdf.set_xy(X0 + 3.0, cur_y)
            pdf.multi_cell(W - 6.0, 3.9, t("adv.mite_no_fungicide_note", code), align="L")
            cur_y = pdf.get_y() + 0.8
    else:
        # Strict non-chemical path: zero pesticide dose or tank quantity rendered!
        if abstained or (quality is not None and not quality.passed) or (crop_res is not None and not crop_res.supported):
            headline = t("adv.retake_or_expert", code)
            if crop_res is not None and not crop_res.supported:
                body_line = t(crop_res.message_key, code, **crop_res.message_params)
            elif quality is not None and not quality.passed:
                rk = localize_reason_keys(quality.reason_keys, quality.reasons, code)
                body_line = f"{t(quality.user_message_key, code, **quality.user_message_params)} ({', '.join(rk)})" if rk else t(quality.user_message_key, code, **quality.user_message_params)
            else:
                body_line = t("dec.reliability_fail", code)
        else:
            headline = t("adv.no_spray_now", code)
            dtype = str(advisory.get("disease_type", ""))
            non_chem = _class_guidance_text(top_class_id, "non_chemical", "adv.pillar_label", code)
            notes: list[str] = [non_chem]
            if dtype == "viral":
                notes.insert(0, t("adv.viral_no_cure_note", code))
                vec = _class_guidance_text(top_class_id, "vector", "common.na", code)
                if vec != t("common.na", code):
                    notes.append(vec)
            elif dtype == "bacterial":
                notes.insert(0, t("adv.bacterial_note", code))
            elif advisory.get("advisory_status") == "UNVERIFIED_CONSULT_AGRONOMIST":
                notes.insert(0, t("adv.dose_unavailable", code))
            body_line = " | ".join(notes)

        _font("B", 9.5, (15, 23, 42))
        pdf.set_xy(X0 + 3.0, cur_y)
        pdf.cell(W - 6.0, 5.0, headline)
        cur_y += 5.4

        _font("", 8.3, (15, 23, 42))
        pdf.set_xy(X0 + 3.0, cur_y)
        pdf.multi_cell(W - 6.0, 4.0, body_line, align="L")
        cur_y = max(pdf.get_y() + 1.2, sec6_y + 25.0)

    # Spray window + weather summary inside Section 6 (helpful for spray OR delay)
    cur_y = min(cur_y, sec6_y + 34.0)
    sched = getattr(weather, "spray_schedule", None) if weather is not None else None
    _font("B", 8.3, (20, 83, 45))
    pdf.set_xy(X0 + 3.0, cur_y)
    pdf.cell(W - 6.0, 4.2, f"{t('pdf.best_windows', code)}:")
    cur_y += 4.3

    _font("", 8.0, (15, 23, 42))
    pdf.set_xy(X0 + 3.0, cur_y)
    if sched is not None and sched.windows:
        win_strs = [
            f"{format_ist_window(w.start_iso, w.end_iso, code)} ({t(w.period_key, code)})"
            for w in sched.windows[:2]
        ]
        win_text = " | ".join(win_strs)
    elif sched is not None:
        win_text = localize_schedule_summary(sched, code)
    else:
        win_text = t("wx.win_unavailable", code)
    pdf.multi_cell(W - 6.0, 3.8, win_text, align="L")
    cur_y = pdf.get_y() + 0.8

    _font("", 8.0, (51, 65, 85))
    pdf.set_xy(X0 + 3.0, min(cur_y, sec6_y + box_h - 5.2))
    if weather is not None and weather.status != "unknown" and weather.temperature_c is not None:
        wx_line = t(
            "pdf.wx_summary",
            code,
            temp=f"{weather.temperature_c:.1f}",
            rh=f"{(weather.relative_humidity_pct or 0.0):.0f}",
            wind=f"{(weather.wind_speed_kmh or 0.0):.1f}",
            hours=weather.lookahead_hours,
            prob=f"{(weather.forecast_max_rain_prob_pct or 0.0):.0f}",
        )
    else:
        wx_line = t("pdf.wx_unavailable", code)
    pdf.cell(W - 6.0, 4.2, wx_line)

    y = sec6_y + box_h + 2.5

    # ==================================================================
    # 7. SAFETY BOX (PPE, PHI, BEES/WATER, MANDATORY DISCLAIMER)
    # ==================================================================
    y = _section_heading(t("pdf.sec_safety", code), y)
    saf_y = y
    saf_h = 37.5
    pdf.set_draw_color(217, 119, 6)
    pdf.set_fill_color(255, 251, 235)
    pdf.rect(X0, saf_y, W, saf_h, style="DF")

    ppe_txt = _class_guidance_text(top_class_id, "ppe", "adv.pillar_ppe", code)
    phi_txt = _class_guidance_text(top_class_id, "phi", "adv.pillar_phi", code)
    bee_txt = _class_guidance_text(top_class_id, "bee_water", "adv.pillar_bees", code)

    _font("", 7.8, (15, 23, 42))
    pdf.set_xy(X0 + 3.0, saf_y + 1.8)
    pdf.multi_cell(W - 6.0, 3.7, f"{t('pdf.ppe_label', code)}: {ppe_txt}", align="L")
    sy = pdf.get_y() + 0.5
    pdf.set_xy(X0 + 3.0, sy)
    pdf.cell(W - 6.0, 3.9, f"{t('pdf.phi_label', code)}: {phi_txt}")
    sy = pdf.get_y() + 4.1
    pdf.set_xy(X0 + 3.0, sy)
    pdf.multi_cell(W - 6.0, 3.7, f"{t('pdf.bee_label', code)}: {bee_txt}", align="L")

    _font("B", 8.0, (124, 45, 18))
    pdf.set_xy(X0 + 3.0, saf_y + saf_h - 9.2)
    pdf.multi_cell(W - 6.0, 3.8, t("legal.disclaimer", code), align="L")

    y = saf_y + saf_h + 2.5

    # ==================================================================
    # 8. FOOTER (SOURCE + LAST VERIFIED DATE + ONE-SENTENCE LIMITATION)
    # ==================================================================
    y = _section_heading(t("pdf.sec_footer", code), y)
    src_title = _localized_source_title(guidance if isinstance(guidance, dict) else None, code)
    src_url = str(guidance.get("source_url", "")) if isinstance(guidance, dict) else ""
    ver_date = str(guidance.get("last_verified_date", "2026-12-10")) if isinstance(guidance, dict) else "2026-12-10"
    src_line = f"{t('common.source', code)}: {src_title}" + (f" ({src_url})" if src_url else "")
    ver_line = f"{t('common.last_verified', code)}: {ver_date}"

    _font("", 7.5, (51, 65, 85))
    pdf.set_xy(X0, y)
    pdf.multi_cell(W, 3.5, f"{src_line}  |  {ver_line}", align="L")
    fy = pdf.get_y() + 0.6
    _font("", 7.3, (71, 85, 105))
    pdf.set_xy(X0, fy)
    pdf.multi_cell(W, 3.5, t("common.limitation_sentence", code), align="L")

    # Strict 1-page guarantee
    if pdf.page > 1:
        raise RuntimeError(f"Generated PDF exceeded 1 page ({pdf.page} pages) for lang={code}.")

    out_bytes = bytes(pdf.output())
    return out_bytes
