"""In-memory ReportLab PDF generator for CropShield diagnostic & safety reports."""

from __future__ import annotations

import io
from datetime import datetime
from typing import Any

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def _pil_to_rl_image(rgb_array, width_in: float = 2.0) -> RLImage | None:
    if rgb_array is None:
        return None
    pil = Image.fromarray(rgb_array.astype("uint8"), mode="RGB")
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    buf.seek(0)
    h_in = width_in * (pil.height / max(pil.width, 1))
    return RLImage(buf, width=width_in * inch, height=h_in * inch)


def generate_diagnostic_pdf_bytes(
    result: Any,
    filename: str = "leaf_sample.jpg",
    sector_id: str | None = None,
) -> bytes:
    """Render a clean one-to-two page A4 diagnostic & safety report PDF strictly in memory."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
    )
    styles = getSampleStyleSheet()
    title_st = ParagraphStyle(
        "CSTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=16,
        textColor=colors.HexColor("#0B2B22"),
        spaceAfter=4,
    )
    sub_st = ParagraphStyle(
        "CSSub",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        textColor=colors.HexColor("#475569"),
        spaceAfter=10,
    )
    sec_st = ParagraphStyle(
        "CSSec",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11,
        textColor=colors.HexColor("#065F46"),
        spaceBefore=8,
        spaceAfter=4,
    )
    body_st = ParagraphStyle(
        "CSBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=12.5,
        textColor=colors.HexColor("#0F172A"),
    )

    story = []
    ts_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    sector_str = f" | Sector: {sector_id}" if sector_id else ""

    story.append(Paragraph("CropShield — Precision Disease Diagnostic & Safety Report", title_st))
    story.append(
        Paragraph(
            f"Sample: <b>{filename}</b>{sector_str} | Generated: {ts_str} | Backend: {getattr(result, 'backend', 'onnxruntime')}",
            sub_st,
        )
    )

    # Action Banner Summary
    dec = result.decision
    if dec is not None:
        action_hex = {
            "Consider intervention": "#991B1B",
            "Delay and reassess": "#92400E",
            "Expert verification": "#3730A3",
            "No spray / monitor": "#065F46",
        }.get(dec.action, "#0B2B22")
        reasons_txt = "<br/>".join(f"- {r}" for r in dec.reasons[:4])
        relay_txt = (
            f"RELAY: WATER PULSE ON ({result.relay.mode})"
            if (result.relay and result.relay.pump_on)
            else f"RELAY: SAFE OFF ({result.relay.mode if result.relay else 'dry_run'})"
        )
        act_tbl = Table(
            [
                [Paragraph(f"<b>Recommended Action: {dec.action}</b> &nbsp;&nbsp;|&nbsp;&nbsp; <b>{relay_txt}</b>", body_st)],
                [Paragraph(reasons_txt, body_st)],
            ],
            colWidths=[7.0 * inch],
        )
        act_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#ECFDF5")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor(action_hex)),
                    ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#CBD5E1")),
                    ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#E2E8F0")),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                    ("LEFTPADDING", (0, 0), (-1, -1), 8),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ]
            )
        )
        story.append(act_tbl)
        story.append(Spacer(1, 8))

    # Visual Evidence Row (Input, Grad-CAM, HSV Map)
    imgs_row = []
    caps_row = []
    if result.quality.passed and result.quality.rgb_array is not None:
        imgs_row.append(_pil_to_rl_image(result.quality.rgb_array, width_in=2.1))
        caps_row.append(Paragraph("<b>Input Image (Quality Passed)</b>", body_st))
    if getattr(result, "cam_overlay_rgb", None) is not None:
        imgs_row.append(_pil_to_rl_image(result.cam_overlay_rgb, width_in=2.1))
        caps_row.append(Paragraph("<b>Grad-CAM AI Saliency Map</b>", body_st))
    if result.severity is not None and result.severity.overlay_rgb is not None:
        imgs_row.append(_pil_to_rl_image(result.severity.overlay_rgb, width_in=2.1))
        caps_row.append(Paragraph(f"<b>HSV Rough Area ({result.severity.affected_area_pct:.2f}%)</b>", body_st))

    if imgs_row:
        col_w = [7.0 * inch / len(imgs_row)] * len(imgs_row)
        v_tbl = Table([imgs_row, caps_row], colWidths=col_w)
        v_tbl.setStyle(
            TableStyle(
                [
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(v_tbl)

    # Telemetry & Conformal Metrics
    story.append(Paragraph("Diagnostic, Calibration, Conformal & Weather Summary", sec_st))
    rel = result.reliability or {}
    conf_info = getattr(result, "conformal", None) or {}
    conf_classes = ", ".join(
        c["class_name"].replace("___", " - ") for c in conf_info.get("classes", [])
    ) or "N/A"
    wx = result.weather
    wx_str = (
        f"{wx.status.upper()} (T={wx.temperature_c} C, RH={wx.relative_humidity_pct}%, Wind={wx.wind_speed_kmh} km/h)"
        if (wx and wx.temperature_c is not None)
        else (wx.status.upper() if wx else "UNKNOWN")
    )
    crop_res = getattr(result, "crop_result", None)
    crop_str = (
        f"{crop_res.name} ({crop_res.confidence*100:.1f}%, {'Supported' if crop_res.supported else 'Blocked — Not Tomato/Grape'})"
        if crop_res is not None
        else "Not Run / Bypassed"
    )
    top_pred_str = (
        f"{result.top_predictions[0]['class_name']} ({result.top_predictions[0]['probability']*100:.1f}%)"
        if result.top_predictions
        else "Withheld / Blocked at Pre-Gate"
    )
    summary_rows = [
        ["Parameter", "Measured Output"],
        ["Quality Gate", f"{'PASSED' if result.quality.passed else 'FAILED'} (Sharpness: {result.quality.metrics.get('laplacian_var', 'N/A')})"],
        ["Crop-Identification Gate", crop_str],
        ["Top Calibrated Class", top_pred_str],
        ["OOD & Entropy Gate", f"{'RELIABLE ID' if rel.get('reliable') else 'ABSTAINED'} (Entropy: {rel.get('normalized_entropy', 0.0):.3f}, Energy: {rel.get('ood_energy', 0.0):.2f})" if rel else "Skipped / Blocked by Crop Gate"],
        ["95% Conformal Prediction Set", f"{conf_classes} (|C(x)| = {conf_info.get('set_size', 0)})" if conf_info else "Withheld / Not Active"],
        ["Rough HSV Lesion Area", f"{result.severity.affected_area_pct:.2f}% (unvalidated visual aid only)" if result.severity else "Skipped"],
        ["Meteorological Check", wx_str],
    ]
    stbl = Table(summary_rows, colWidths=[2.1 * inch, 4.9 * inch])
    stbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(stbl)

    # Advisory Table Section
    adv = result.advisory or {}
    story.append(Paragraph("Official Extension Guidance & Safety Interlock", sec_st))
    guidance = adv.get("guidance")
    if adv.get("advisory_status") == "VERIFIED_ROW" and guidance:
        adv_rows = [
            ["Product Type", str(guidance.get("product_type", ""))],
            ["Active Ingredient Group", str(guidance.get("active_ingredient_group", ""))],
            ["PHI & Resistance Rotation", f"PHI: {guidance.get('phi_days')} | {guidance.get('resistance_rotation_note')}"],
            ["PPE & Non-Chemical IPM", f"PPE: {guidance.get('ppe_summary')} | IPM: {guidance.get('non_chemical_options')}"],
            ["Official Source", f"{guidance.get('source_name')} ({guidance.get('source_date')})"],
        ]
        atbl = Table(
            [[Paragraph(f"<b>{k}</b>", body_st), Paragraph(v, body_st)] for k, v in adv_rows],
            colWidths=[1.8 * inch, 5.2 * inch],
        )
        atbl.setStyle(
            TableStyle(
                [
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                    ("TOPPADDING", (0, 0), (-1, -1), 3),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ]
            )
        )
        story.append(atbl)
    else:
        story.append(Paragraph(str(adv.get("message", "No pesticide guidance released.")), body_st))

    story.append(Spacer(1, 8))
    story.append(
        Paragraph(
            "<i>Disclaimer: Trained and evaluated on public datasets (PlantVillage tomato and grape, tested on PlantDoc). "
            "Not validated in the field. Advisory entries are retrieved from official Indian extension sources and cannot "
            "be validated for field agronomic correctness. Decision support only, not a pesticide prescription.</i>",
            sub_st,
        )
    )

    doc.build(story)
    return buf.getvalue()
