"""Build structured multilingual Knowledge Base chunks & hybrid index under kb/."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.advisory.lookup import load_advisory_table
from src.chat.embedder import MultilingualEmbedder
from src.i18n.catalog import SUPPORTED_LANGS, localize_class, localize_crop, t

REPO_ROOT = Path(__file__).resolve().parents[2]
_DOSE_LEAK_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:g/l|ml/l|g\s+per\s+l|ml\s+per\s+l|ग्राम/ली|मि\.ली\./ली|ग्रॅम/लि|मि\.ली\./लि)\b",
    re.IGNORECASE,
)


def _extract_numbers(text: str) -> list[str]:
    return sorted(set(re.findall(r"\b\d+(?:\.\d+)?\b", text)))


def _build_advisory_chunks(repo_root: Path) -> list[dict[str, Any]]:
    table = load_advisory_table(repo_root / "configs" / "advisory.csv")
    chunks: list[dict[str, Any]] = []

    for cls_id, row in table.items():
        crop_raw = row["crop"].lower()
        dtype = row["disease_type"].lower()
        status = row["status"]
        has_numeric_dose = bool(
            status == "VERIFIED_ROW"
            and row.get("dose_min_per_litre")
            and row.get("dose_unit")
            and dtype in ("fungal", "mite")
        )

        for lang in SUPPORTED_LANGS:
            cls_disp = localize_class(cls_id, lang)
            crop_disp = localize_crop(crop_raw, lang)
            type_disp = t(f"adv.type_{dtype}", lang)
            phi_key = f"adv_row.{cls_id}.phi"
            phi_disp = t(phi_key, lang) if t(phi_key, lang) != phi_key else row["phi_days"]
            ppe_disp = t(f"adv_row.{cls_id}.ppe", lang)
            bee_disp = t(f"adv_row.{cls_id}.bee_water", lang)
            rot_disp = t(f"adv_row.{cls_id}.rotation", lang)
            non_chem_disp = t(f"adv_row.{cls_id}.non_chemical", lang)
            vec_disp = (
                t(f"adv_row.{cls_id}.vector", lang)
                if dtype == "viral"
                else ""
            )

            # Build strictly gated text per disease type and verification status
            if dtype == "healthy":
                if lang == "hi":
                    body = (
                        f"{cls_disp} ({crop_disp}, प्रकार: {type_disp}): पत्तियां स्वस्थ हैं। "
                        f"रासायनिक छिड़काव की आवश्यकता नहीं है। गैर-रासायनिक देखभाल: {non_chem_disp}"
                    )
                elif lang == "mr":
                    body = (
                        f"{cls_disp} ({crop_disp}, प्रकार: {type_disp}): पाने निरोगी आहेत. "
                        f"रासायनिक फवारणीची गरज नाही. देखभाल: {non_chem_disp}"
                    )
                else:
                    body = (
                        f"{cls_disp} ({crop_disp}, type: {type_disp}): Foliage is healthy. "
                        f"No chemical spray is indicated. Routine care: {non_chem_disp}"
                    )
            elif dtype == "viral":
                if lang == "hi":
                    body = (
                        f"{cls_disp} ({crop_disp}, प्रकार: {type_disp}): विषाणु रोग का कोई रासायनिक इलाज नहीं है; "
                        f"कवकनाशी कभी उपयोगी नहीं हैं। गैर-रासायनिक व कीट प्रबंधन: {non_chem_disp} | "
                        f"वाहक नियंत्रण: {vec_disp} | कटाई पूर्व अंतराल (PHI): {phi_disp} | सुरक्षा (PPE): {ppe_disp} | "
                        f"मधुमक्खी व जल सुरक्षा: {bee_disp} | मार्गदर्शन: {rot_disp}"
                    )
                elif lang == "mr":
                    body = (
                        f"{cls_disp} ({crop_disp}, प्रकार: {type_disp}): विषाणूजन्य रोगावर कोणतेही रासायनिक औषध नाही; "
                        f"बुरशीनाशक वापरू नये. रासायनिक-विरहित व कीड नियंत्रण: {non_chem_disp} | "
                        f"वाहक नियंत्रण: {vec_disp} | PHI: {phi_disp} | सुरक्षा (PPE): {ppe_disp} | "
                        f"मधमाशा व जल सुरक्षितता: {bee_disp} | मार्गदर्शन: {rot_disp}"
                    )
                else:
                    body = (
                        f"{cls_disp} ({crop_disp}, type: {type_disp}): No chemical cure exists for plant viruses. "
                        f"Immediate roguing and sanitation: {non_chem_disp} | Vector management: {vec_disp} | "
                        f"PHI: {phi_disp} | PPE: {ppe_disp} | Bees & water safety: {bee_disp} | Note: {rot_disp}"
                    )
            elif has_numeric_dose:
                d_min = row["dose_min_per_litre"]
                d_max = row["dose_max_per_litre"]
                d_unit = row["dose_unit"]
                dose_str = f"{d_min} {d_unit}/L" if d_min == d_max else f"{d_min}-{d_max} {d_unit}/L"
                tank_15_min = round(float(d_min) * 15.0, 2)
                tank_15_max = round(float(d_max) * 15.0, 2)
                tank_str = f"{tank_15_min} {d_unit}" if tank_15_min == tank_15_max else f"{tank_15_min}-{tank_15_max} {d_unit}"
                v_min = row["spray_volume_l_per_acre_min"]
                v_max = row["spray_volume_l_per_acre_max"]
                vol_str = f"{v_min} L/acre" if v_min == v_max else f"{v_min}-{v_max} L/acre"
                ai = row["active_ingredient"]
                grp = row["frac_irac_group"]
                mode_disp = t(f"adv.mode_{row['mode'].lower()}", lang)
                mite_warn = t("adv.mite_no_fungicide_note", lang) if dtype == "mite" else ""

                if lang == "hi":
                    body = (
                        f"{cls_disp} ({crop_disp}, प्रकार: {type_disp}, स्थिति: सत्यापित): "
                        f"सक्रिय तत्व: {ai} ({grp}), क्रिया विधि: {mode_disp}। "
                        f"सत्यापित खुराक: {dose_str} पानी (15 ली. टंकी हेतु {tank_str}, छिड़काव घोल {vol_str})। "
                        f"अधिकतम छिड़काव व अंतराल: उत्पाद लेबल का पालन करें। PHI: {phi_disp}। "
                        f"PPE: {ppe_disp} | मधुमक्खी व जल सुरक्षा: {bee_disp} | प्रतिरोध बदलाव: {rot_disp} | "
                        f"गैर-रासायनिक IPM: {non_chem_disp} {mite_warn}"
                    ).strip()
                elif lang == "mr":
                    body = (
                        f"{cls_disp} ({crop_disp}, प्रकार: {type_disp}, स्थिती: प्रमाणित): "
                        f"सक्रिय घटक: {ai} ({grp}), कार्यपद्धती: {mode_disp}. "
                        f"प्रमाणित मात्रा: {dose_str} पाणी (15 लि. टाकीसाठी {tank_str}, फवारणी द्रावण {vol_str}). "
                        f"कमाल फवारण्या व अंतर: उत्पादन लेबलचे पालन करा. PHI: {phi_disp}. "
                        f"PPE: {ppe_disp} | मधमाशा व जल सुरक्षितता: {bee_disp} | फेरपालट: {rot_disp} | "
                        f"रासायनिक-विरहित उपाय: {non_chem_disp} {mite_warn}"
                    ).strip()
                else:
                    body = (
                        f"{cls_disp} ({crop_disp}, type: {type_disp}, status: VERIFIED_ROW): "
                        f"Generic active ingredient: {ai} ({grp}), mode: {mode_disp}. "
                        f"Verified label dose: {dose_str} water ({tank_str} per 15 L tank, spray volume {vol_str}). "
                        f"Max sprays & interval: {row['max_applications_per_season']} / {row['min_interval_days']}. "
                        f"PHI: {phi_disp}. PPE: {ppe_disp} | Bees & water safety: {bee_disp} | "
                        f"Rotation: {rot_disp} | Non-chemical IPM: {non_chem_disp} {mite_warn}"
                    ).strip()
            else:
                # UNVERIFIED row: ZERO numeric doses!
                bac_warn = t("adv.bacterial_note", lang) if dtype == "bacterial" else ""
                dose_msg = t("adv.dose_unavailable", lang)
                if lang == "hi":
                    body = (
                        f"{cls_disp} ({crop_disp}, प्रकार: {type_disp}, स्थिति: असत्यापित): "
                        f"{dose_msg}। {bac_warn} "
                        f"समूह संदर्भ: {row['active_ingredient']} ({row['frac_irac_group']})। "
                        f"गैर-रासायनिक उपाय: {non_chem_disp} | PHI: {phi_disp} | PPE: {ppe_disp} | "
                        f"मधुमक्खी व जल सुरक्षा: {bee_disp} | सलाह: {rot_disp}"
                    ).strip()
                elif lang == "mr":
                    body = (
                        f"{cls_disp} ({crop_disp}, प्रकार: {type_disp}, स्थिती: अप्रमाणित): "
                        f"{dose_msg}. {bac_warn} "
                        f"संदर्भ: {row['active_ingredient']} ({row['frac_irac_group']}). "
                        f"रासायनिक-विरहित उपाय: {non_chem_disp} | PHI: {phi_disp} | PPE: {ppe_disp} | "
                        f"मधमाशा व जल सुरक्षितता: {bee_disp} | सल्ला: {rot_disp}"
                    ).strip()
                else:
                    body = (
                        f"{cls_disp} ({crop_disp}, type: {type_disp}, status: UNVERIFIED): "
                        f"{dose_msg}. {bac_warn} "
                        f"Reference: {row['active_ingredient']} ({row['frac_irac_group']}). "
                        f"Non-chemical options: {non_chem_disp} | PHI: {phi_disp} | PPE: {ppe_disp} | "
                        f"Bees & water safety: {bee_disp} | Note: {rot_disp}"
                    ).strip()

            if status != "VERIFIED_ROW":
                assert not _DOSE_LEAK_RE.search(body), f"Unexpected dose in non-verified chunk {cls_id}/{lang}: {body}"

            chunks.append(
                {
                    "id": f"adv_{lang}_{cls_id}",
                    "text": body,
                    "language": lang,
                    "topic": "advisory",
                    "crop": crop_raw,
                    "disease_class": cls_id,
                    "source_title": row["source_title"],
                    "source_url": row["source_url"],
                    "last_verified_date": row["last_verified_date"],
                    "status": status,
                    "has_dose": has_numeric_dose,
                    "allowed_numbers": _extract_numbers(body) if has_numeric_dose else [],
                }
            )
    return chunks


def _build_weather_chunks(repo_root: Path) -> list[dict[str, Any]]:
    wx_cfg = yaml.safe_load((repo_root / "configs" / "weather_rules.yaml").read_text(encoding="utf-8"))
    rules = wx_cfg["rules"]
    sources = {s["id"]: s for s in wx_cfg.get("sources", [])}
    fao = sources.get("FAO_2001_GROUND", {})
    cornell = sources.get("CORNELL_RAINFASTNESS", {})

    w_min = rules["wind_speed_kmh"]["inversion_calm_threshold"]
    w_max = rules["wind_speed_kmh"]["max_safe_ground_spray"]
    w_id_lo = rules["wind_speed_kmh"]["ideal_min"]
    w_id_hi = rules["wind_speed_kmh"]["ideal_max"]
    t_min = rules["temperature_c"]["min_c"]
    t_max = rules["temperature_c"]["max_safe_c"]
    rh_min = rules["relative_humidity_pct"]["min_safe_pct"]
    rh_max = rules["relative_humidity_pct"]["max_dew_runoff_pct"]
    la = rules["rainfastness_forecast"]["lookahead_hours"]
    r_prob = rules["rainfastness_forecast"]["rain_prob_delay_pct"]
    r_mm = rules["rainfastness_forecast"]["rain_mm_delay_threshold"]

    entries = [
        (
            "wx_wind_temp_rh",
            fao,
            {
                "en": (
                    f"Safe spraying weather thresholds (FAO Ground Practice): Wind speed must stay between "
                    f"{w_min} and {w_max} km/h (ideal {w_id_lo}-{w_id_hi} km/h; below {w_min} km/h causes calm "
                    f"inversion drift, above {w_max} km/h causes off-target drift). Air temperature must be "
                    f"{t_min} to {t_max} C (above {t_max} C causes evaporation and leaf scorch). Relative "
                    f"humidity must be {rh_min}% to {rh_max}% (below {rh_min}% evaporates droplets; above "
                    f"{rh_max}% causes dew runoff)."
                ),
                "hi": (
                    f"छिड़काव के सुरक्षित मौसम नियम (FAO): हवा की गति {w_min} से {w_max} किमी/घंटा के बीच "
                    f"(सर्वोत्तम {w_id_lo}-{w_id_hi} किमी/घंटा) होनी चाहिए; {w_min} से कम में इन्वर्जन और {w_max} से ऊपर "
                    f"ड्रिफ्ट खतरा रहता है। तापमान {t_min} से {t_max} C और सापेक्ष आर्द्रता {rh_min}% से {rh_max}% के बीच होनी चाहिए।"
                ),
                "mr": (
                    f"फवारणीसाठी सुरक्षित हवामान नियम (FAO): वाऱ्याचा वेग {w_min} ते {w_max} किमी/तास "
                    f"(उत्तम {w_id_lo}-{w_id_hi} किमी/तास) असावा; {w_min} पेक्षा कमी किंवा {w_max} पेक्षा जास्त वारा असल्यास "
                    f"फवारणी टाळावी. तापमान {t_min} ते {t_max} C आणि आर्द्रता {rh_min}% ते {rh_max}% असावी."
                ),
            },
        ),
        (
            "wx_rain_bees_ist",
            cornell,
            {
                "en": (
                    f"Rainfastness and 48-hour IST spray timing (Cornell PSEP & FAO): Do not spray during active "
                    f"rain or when rain probability >= {r_prob:.0f}% or forecast rain >= {r_mm} mm within the next "
                    f"{la} hours. Preferred spray windows in IST are early morning 05:00-09:00 IST and late "
                    f"afternoon/evening 16:00-19:00 IST. Avoid peak bee-foraging hours (09:00-16:00 IST) and "
                    f"night dew hours. If forecast data is missing, follow manual field rules."
                ),
                "hi": (
                    f"बारिश व 48-घंटे IST छिड़काव समय (Cornell PSEP व FAO): बारिश हो रही हो या अगले {la} घंटों में "
                    f"बारिश की संभावना >= {r_prob:.0f}% या वर्षा >= {r_mm} मिमी हो तो छिड़काव न करें। सर्वोत्तम समय सुबह "
                    f"05:00-09:00 IST या शाम 16:00-19:00 IST है। मधुमक्खी समय (09:00-16:00 IST) से बचें।"
                ),
                "mr": (
                    f"पाऊस व 48-तास IST फवारणी वेळ (Cornell PSEP व FAO): सध्या पाऊस असल्यास किंवा पुढील {la} तासांत "
                    f"पावसाची शक्यता >= {r_prob:.0f}% किंवा पाऊस >= {r_mm} मिमी असल्यास फवारणी करू नये. योग्य वेळ सकाळी "
                    f"05:00-09:00 IST किंवा संध्याकाळी 16:00-19:00 IST आहे. मधमाशांच्या वेळेत (09:00-16:00 IST) फवारणी टाळा."
                ),
            },
        ),
    ]

    chunks: list[dict[str, Any]] = []
    for base_id, src, texts in entries:
        for lang, txt in texts.items():
            chunks.append(
                {
                    "id": f"{base_id}_{lang}",
                    "text": txt,
                    "language": lang,
                    "topic": "weather",
                    "crop": "general",
                    "disease_class": "",
                    "source_title": src.get("title", "Cited Agricultural Weather Rules"),
                    "source_url": src.get("url", "https://psep.cce.cornell.edu/facts-slides-self/facts/mod-ap-weather.aspx"),
                    "last_verified_date": src.get("accessed_date", "2026-12-09"),
                    "status": "VERIFIED_POLICY",
                    "has_dose": False,
                    "allowed_numbers": [],
                }
            )
    return chunks


def _build_faq_and_extension_chunks() -> list[dict[str, Any]]:
    faq_items = [
        (
            "faq_supported_crops",
            "faq",
            "CropShield Crop Scope & Gate",
            "https://ppqs.gov.in/divisions/cib-rc/major-uses-of-pesticides",
            {
                "en": (
                    "CropShield supports tomato and grape leaves only (14 PlantVillage classes: 10 tomato, 4 grape). "
                    "The pre-classifier Crop Gate uses 512-d ONNX features and foliar green coverage (>= 1.6%) to stop "
                    "bare soil and non-target crops such as onion, chilli, brinjal, or apple before disease classification, "
                    "keeping the sprayer relay OFF."
                ),
                "hi": (
                    "CropShield केवल टमाटर और अंगूर की पत्तियों (14 वर्ग) का समर्थन करता है। क्रॉप गेट खाली मिट्टी और "
                    "प्याज, मिर्च, बैंगन या सेब जैसी गैर-लक्षित फसलों को रोग पहचान से पहले ही रोक देता है और स्प्रेयर रिले को बंद रखता है।"
                ),
                "mr": (
                    "CropShield फक्त टोमॅटो आणि द्राक्षाच्या पानांसाठी (14 वर्ग) कार्य करते. पीक गेट रिकामी माती आणि "
                    "कांदा, मिरची, वांगी किंवा सफरचंद यांसारखी लक्ष्य नसलेली पिके रोग ओळखण्यापूर्वीच थांबवते आणि रिले बंद ठेवते."
                ),
            },
        ),
        (
            "faq_quality_privacy",
            "faq",
            "CropShield Quality Gate & Privacy Policy",
            "https://ppqs.gov.in/divisions/cib-rc/major-uses-of-pesticides",
            {
                "en": (
                    "Every uploaded photo is checked strictly in RAM and never saved to disk. The Quality Gate rejects "
                    "empty, corrupt, >15 MB, low-resolution (<64x64 px), blurry (Laplacian variance <40), dark, overexposed, "
                    "or low-contrast blank photos and instructs the user to retake the photo."
                ),
                "hi": (
                    "अपलोड की गई हर फोटो केवल मेमोरी (RAM) में जांची जाती है और डिस्क पर सहेजी नहीं जाती। गुणवत्ता गेट "
                    "खाली, खराब, 15 MB से बड़ी, कम रिज़ॉल्यूशन (<64x64), धुंधली, बहुत अंधेरी या अधिक चमक वाली फोटो को अस्वीकार कर दोबारा फोटो लेने को कहता है।"
                ),
                "mr": (
                    "अपलोड केलेला प्रत्येक फोटो केवळ रॅममध्ये तपासला जातो आणि डिस्कवर जतन केला जात नाही. गुणवत्ता गेट "
                    "रिकाम्या, खराब, 15 MB पेक्षा मोठ्या, धूसर, खूप अंधाऱ्या किंवा अतिप्रकाशित प्रतिमा नाकारते आणि पुन्हा फोटो घेण्यास सांगते."
                ),
            },
        ),
        (
            "faq_ood_abstain_relay",
            "faq",
            "CropShield Reliability Gate, Abstention & Water-Only Relay",
            "https://ppqs.gov.in/divisions/cib-rc/major-uses-of-pesticides",
            {
                "en": (
                    "Why CropShield abstains or keeps the pump OFF: The Reliability/OOD Gate checks calibrated confidence, "
                    "normalized predictive entropy, free-energy OOD score, and the 15th OOD/soil sink class in the single-site "
                    "field adapter. If any safety gate fails, CropShield outputs Expert verification or Delay and reassess. "
                    "The hardware relay controls clean water only (3.0 s max firmware pulse clamp and 3.5 s serial-silence watchdog) "
                    "and stays OFF unless final action is Consider intervention."
                ),
                "hi": (
                    "CropShield कब रुकता है और पंप बंद रखता है: विश्वसनीयता/OOD गेट कैलिब्रेटेड विश्वास, एन्ट्रॉपी, "
                    "ऊर्जा OOD स्कोर और 15वें मिट्टी/OOD सिंक वर्ग की जांच करता है। किसी भी जांच में संदेह होने पर विशेषज्ञ सत्यापन "
                    "या प्रतीक्षा का निर्णय दिया जाता है। हार्डवेयर रिले केवल साफ पानी के लिए है (अधिकतम 3.0 सेकंड पल्स और 3.5 सेकंड वॉचडॉग) "
                    "और निर्णय 'नियंत्रित उपचार पर विचार करें' न होने तक बंद रहता है।"
                ),
                "mr": (
                    "CropShield कधी थांबते आणि पंप बंद ठेवते: विश्वसनीयता/OOD गेट विश्वासार्हता, एंट्रॉपी, ऊर्जा OOD गुण "
                    "आणि 15व्या माती/OOD सिंक वर्गाची तपासणी करते. संशय असल्यास तज्ञ पडताळणी किंवा थांबण्याचा सल्ला दिला जातो. "
                    "हार्डवेअर रिले फक्त स्वच्छ पाण्यासाठी आहे (कमाल 3.0 सेकंद पल्स व 3.5 सेकंद वॉचडॉग) आणि निर्णय अनुकूल असल्याशिवाय बंद राहतो."
                ),
            },
        ),
        (
            "faq_area_and_limitations",
            "faq",
            "CropShield HSV Lesion Aid & Honest Field Scope",
            "https://www.nrcgrapes.in/Annexure-5%20&%209.htm",
            {
                "en": (
                    "Affected leaf area percentage is a rough, unvalidated OpenCV HSV color heuristic with soil suppression, "
                    "not a laboratory pathology score, and Grad-CAM only shows model attention, not spray volume. GrabCut is kept "
                    "OFF by default because it hurts accuracy on soil-background seedlings. Field adaptation was evaluated on "
                    "single-site healthy tomato seedlings and 15 onion photos (1/15 onion_13 slipped through without triggering spray); "
                    "external field PlantDoc accuracy drops sharply under domain shift."
                ),
                "hi": (
                    "प्रभावित पत्ती क्षेत्र प्रतिशत केवल एक अनुमानित HSV रंग माप है, प्रयोगशाला रोग माप नहीं, और Grad-CAM केवल मॉडल ध्यान दिखाता है। "
                    "मिट्टी वाली तस्वीरों पर GrabCut प्रदर्शन घटाता है इसलिए वह डिफ़ॉल्ट रूप से बंद रहता है। फील्ड मूल्यांकन एक स्थान के "
                    "स्वस्थ टमाटर पौधों व 15 प्याज फोटो तक सीमित है; बाहरी PlantDoc छवियों पर सटीकता काफी कम होती है।"
                ),
                "mr": (
                    "बाधित पान क्षेत्र टक्केवारी हा केवळ ढोबळ HSV रंग अंदाज आहे, अचूक प्रयोगशाळा मोजमाप नाही, आणि Grad-CAM फक्त मॉडेलचे लक्ष दर्शवतो. "
                    "मातीच्या फोटोंवर GrabCut अचूकता कमी करतो म्हणून तो बंद ठेवला आहे. शेत चाचणी एकाच ठिकाणची निरोगी टोमॅटो रोपे व 15 कांदा फोटोंपुरती मर्यादित आहे."
                ),
            },
        ),
        (
            "ext_ppqs_tnau_nrcg_notes",
            "extension",
            "Paraphrased Extension Summary (PPQS CIB&RC, TNAU Agritech, ICAR-NRCG)",
            "https://ppqs.gov.in/divisions/cib-rc/major-uses-of-pesticides",
            {
                "en": (
                    "Paraphrased Indian extension guidance: Always verify crop-pest registration on the current PPQS CIB&RC "
                    "Major Uses of Pesticides schedule or ICAR-NRC Grapes Annexure-5 before purchasing or mixing any plant protection "
                    "product. Rotate FRAC/IRAC modes of action to delay pathogen/mite resistance, prioritize cultural sanitation and "
                    "certified seed, and never exceed label Pre-Harvest Intervals (PHI). Always read the physical product label."
                ),
                "hi": (
                    "सारांश कृषि विस्तार मार्गदर्शन (PPQS CIB&RC, TNAU, ICAR-NRCG): किसी भी उत्पाद को खरीदने या मिलाने से पहले "
                    "वर्तमान CIB&RC पंजीकरण व ICAR-NRCG Annexure-5 की पुष्टि करें। प्रतिरोध से बचने के लिए FRAC/IRAC समूह बदलें, "
                    "रोगग्रस्त पत्तियों की सफाई को प्राथमिकता दें और कटाई-पूर्व अंतराल (PHI) व पैकेट लेबल का पालन करें।"
                ),
                "mr": (
                    "सारांश कृषी विस्तार मार्गदर्शन (PPQS CIB&RC, TNAU, ICAR-NRCG): कोणतेही उत्पादन वापरण्यापूर्वी सध्याच्या CIB&RC नोंदणीची "
                    "आणि ICAR-NRCG Annexure-5 ची खात्री करा. प्रतिकारशक्ती टाळण्यासाठी FRAC/IRAC गट आलटून-पालटून वापरा, "
                    "स्वच्छता पाळा आणि कापणीपूर्व प्रतीक्षा (PHI) व पॅकेट लेबल नियमांचे पालन करा."
                ),
            },
        ),
    ]

    chunks: list[dict[str, Any]] = []
    for base_id, topic, src_title, src_url, texts in faq_items:
        for lang, txt in texts.items():
            chunks.append(
                {
                    "id": f"{base_id}_{lang}",
                    "text": txt,
                    "language": lang,
                    "topic": topic,
                    "crop": "general",
                    "disease_class": "",
                    "source_title": src_title,
                    "source_url": src_url,
                    "last_verified_date": "2026-12-10",
                    "status": "VERIFIED_POLICY",
                    "has_dose": False,
                    "allowed_numbers": [],
                }
            )
    return chunks


def build_kb_and_index(
    repo_root: Path = REPO_ROOT,
    kb_dir: Path | None = None,
    embedder: MultilingualEmbedder | None = None,
) -> dict[str, Any]:
    """Generate kb/chunks.jsonl and dense+metadata index kb/index.npz cleanly."""
    out_dir = kb_dir or (repo_root / "kb")
    out_dir.mkdir(parents=True, exist_ok=True)

    chunks = (
        _build_advisory_chunks(repo_root)
        + _build_weather_chunks(repo_root)
        + _build_faq_and_extension_chunks()
    )

    chunks_path = out_dir / "chunks.jsonl"
    with chunks_path.open("w", encoding="utf-8") as handle:
        for ch in chunks:
            handle.write(json.dumps(ch, ensure_ascii=False) + "\n")

    if embedder is None:
        embedder = MultilingualEmbedder(repo_root / "models" / "chat" / "multilingual_e5_small_int8")

    vecs = embedder.encode_passages([ch["text"] for ch in chunks])
    np.savez_compressed(out_dir / "index.npz", embeddings=vecs.astype(np.float32))

    meta_path = out_dir / "index_meta.json"
    existing_thr = 0.42
    if meta_path.is_file():
        try:
            old_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if "relevance_threshold" in old_meta:
                existing_thr = float(old_meta["relevance_threshold"])
        except Exception:
            pass

    meta = {
        "num_chunks": len(chunks),
        "embedding_backend": embedder.backend,
        "embedding_dim": int(vecs.shape[1]) if vecs.ndim == 2 else 0,
        "relevance_threshold": existing_thr,
        "languages": list(SUPPORTED_LANGS),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
