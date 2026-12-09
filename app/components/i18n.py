"""Multilingual UI translation catalog (English, Marathi / मराठी, Hindi / हिंदी)."""

from __future__ import annotations

import streamlit as st

LANG_OPTIONS = {
    "EN": "English",
    "MR": "मराठी (Marathi)",
    "HI": "हिंदी (Hindi)",
}

TRANSLATIONS: dict[str, dict[str, str]] = {
    "EN": {
        "diag_title": "Diagnostics Lab",
        "diag_sub": "Upload, capture via webcam, or run a preset Tomato/Grape leaf strictly in memory.",
        "input_hdr": "1. Leaf Image & Field Mode",
        "wx_hdr": "2. Field Meteorological Context",
        "banner_prefix": "Recommended Action",
        "open_adv_btn": "Open Advisory, Dose & Relay →",
        "download_pdf": "Download PDF Diagnostic Report",
        "qual_card": "Input Image & Quality Gate",
        "cam_card": "AI Grad-CAM Saliency Map",
        "hsv_card": "Affected-Area HSV Map",
        "adv_title": "Advisory, Dose Helper & Safety Interlock",
        "adv_sub": "Official CIB&RC / ICAR / TNAU extension lookup (never model-generated), farmer-entered arithmetic calculator, and water-only relay status.",
        "pillars_hdr": "Five Mandatory Chemical Safety & Regulatory Pillars",
        "zones_title": "Field Zone Precision Spray Map",
        "zones_sub": "Aggregate leaf diagnoses across orchard/field plot sectors (A1–C4) to replace uniform blanket spraying with targeted spot intervention.",
        "actions": {
            "Consider intervention": "Consider intervention",
            "No spray / monitor": "No spray / monitor",
            "Delay and reassess": "Delay and reassess",
            "Expert verification": "Expert verification",
        },
        "wx_status": {"favorable": "FAVORABLE", "unfavorable": "UNFAVORABLE", "unknown": "UNKNOWN"},
    },
    "MR": {
        "diag_title": "रोग निदान प्रयोगशाळा (Diagnostics Lab)",
        "diag_sub": "टोमॅटो किंवा द्राक्षाच्या पानांचा फोटो अपलोड करा किंवा कॅमेऱ्याने घ्या (फोटो मेमरीमध्येच तपासला जातो).",
        "input_hdr": "१. पानाचा फोटो आणि फील्ड मोड",
        "wx_hdr": "२. शेतातील हवामान स्थिती",
        "banner_prefix": "शिफारस केलेली कृती",
        "open_adv_btn": "औषध सल्ला, मात्रा आणि रिले उघडा →",
        "download_pdf": "PDF निदान अहवाल डाउनलोड करा",
        "qual_card": "फोटो व गुणवत्ता तपासणी (Quality Gate)",
        "cam_card": "AI लक्ष केंद्रित नकाशा (Grad-CAM)",
        "hsv_card": "अंदाजे बाधित पान क्षेत्र (HSV)",
        "adv_title": "अधिकृत कृषी सल्ला, मात्रा गणित आणि सुरक्षा रिले",
        "adv_sub": "CIB&RC / ICAR / TNAU अधिकृत माहिती, लेबल-आधारित द्रावण गणित आणि फक्त पाण्यासाठी रिले कंट्रोल.",
        "pillars_hdr": "रासायनिक फवारणीचे पाच अनिवार्य सुरक्षा नियम",
        "zones_title": "शेत विभाग अचूक फवारणी नकाशा (Field Zone Map)",
        "zones_sub": "संपूर्ण शेतावर सरसकट फवारणी टाळून फक्त रोगग्रस्त विभागांवरच अचूक फवारणी नियोजन करा.",
        "actions": {
            "Consider intervention": "फवारणीचा विचार करा (Consider intervention)",
            "No spray / monitor": "फवारणी नको / निरीक्षण करा (No spray)",
            "Delay and reassess": "थांबा व पुन्हा तपासा (Delay & reassess)",
            "Expert verification": "तज्ञांची तपासणी आवश्यक (Expert review)",
        },
        "wx_status": {"favorable": "अनुकूल (FAVORABLE)", "unfavorable": "प्रतिकूल (UNFAVORABLE)", "unknown": "अज्ञात (UNKNOWN)"},
    },
    "HI": {
        "diag_title": "फसल रोग निदान प्रयोगशाला (Diagnostics Lab)",
        "diag_sub": "टमाटर या अंगूर की पत्ती की फोटो अपलोड करें या कैमरे से लें (फोटो डिस्क पर सेव नहीं होती)।",
        "input_hdr": "1. पत्ती की फोटो और फील्ड मोड",
        "wx_hdr": "2. खेत का मौसम विवरण",
        "banner_prefix": "अनुशंसित कार्रवाई",
        "open_adv_btn": "सलाह, खुराक और सुरक्षा रिले खोलें →",
        "download_pdf": "PDF निदान रिपोर्ट डाउनलोड करें",
        "qual_card": "इनपुट फोटो व गुणवत्ता जांच (Quality Gate)",
        "cam_card": "AI ध्यान मानचित्र (Grad-CAM)",
        "hsv_card": "अनुमानित प्रभावित क्षेत्र (HSV)",
        "adv_title": "आधिकारिक कृषि सलाह, खुराक कैलकुलेटर और सुरक्षा रिले",
        "adv_sub": "CIB&RC / ICAR / TNAU प्रमाणित मार्गदर्शन, बोतल-लेबल आधारित गणना और केवल पानी हेतु रिले नियंत्रण।",
        "pillars_hdr": "रासायनिक छिड़काव के पांच अनिवार्य सुरक्षा स्तंभ",
        "zones_title": "खेत क्षेत्र सटीक छिड़काव मानचित्र (Field Zone Map)",
        "zones_sub": "पूरे खेत में अंधाधुंध छिड़काव की बजाय सेक्टर-वार जांच कर रासायनिक बचत की गणना करें।",
        "actions": {
            "Consider intervention": "छिड़काव पर विचार करें (Consider intervention)",
            "No spray / monitor": "छिड़काव नहीं / निगरानी करें (No spray)",
            "Delay and reassess": "रुकें और पुनः जांचें (Delay & reassess)",
            "Expert verification": "कृषि विशेषज्ञ सत्यापन (Expert review)",
        },
        "wx_status": {"favorable": "अनुकूल (FAVORABLE)", "unfavorable": "प्रतिकूल (UNFAVORABLE)", "unknown": "अज्ञात (UNKNOWN)"},
    },
}


def render_language_selector() -> str:
    """Render top-right compact language switcher persisting in st.session_state."""
    if "ui_lang" not in st.session_state:
        st.session_state["ui_lang"] = "EN"
    col_sp, col_lang = st.columns([4.2, 1.3])
    with col_lang:
        chosen = st.selectbox(
            "Language / भाषा",
            options=list(LANG_OPTIONS.keys()),
            index=list(LANG_OPTIONS.keys()).index(st.session_state["ui_lang"]),
            format_func=lambda k: LANG_OPTIONS[k],
            key="ui_lang_select",
            label_visibility="collapsed",
        )
        st.session_state["ui_lang"] = chosen
    return st.session_state["ui_lang"]


def tr(key: str, lang: str | None = None) -> str:
    """Lookup localized UI string cleanly with English fallback."""
    code = lang or st.session_state.get("ui_lang", "EN")
    return TRANSLATIONS.get(code, TRANSLATIONS["EN"]).get(key, TRANSLATIONS["EN"].get(key, key))
