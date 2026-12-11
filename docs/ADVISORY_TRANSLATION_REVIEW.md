# CropShield Advisory Citation & Translation Review Status

## 1. Translation Review Status (`i18n/hi.json`, `i18n/mr.json`)

> **IMPORTANT:** All Hindi (`hi`) and Marathi (`mr`) safety, PPE, Pre-Harvest Interval (PHI), bee/water warnings, vector control guidance, and non-chemical IPM advisory strings **needs native-speaker/agronomist review** before any real-world grower deployment.

| Language | Scope | Status | Reviewer Name | Review Date |
| :--- | :--- | :--- | :--- | :--- |
| `en` | UI + PDF + Safety + Citation Extraction | Verified against cited documents | Project Author | 2026-12-10 |
| `hi` | Safety / Advisory / PPE / PHI / Report (`adv.*`, `adv_row.*`, `legal.*`, `wx.*`, `pdf.*`) | **needs native-speaker/agronomist review** | _Pending_ | _Pending_ |
| `mr` | Safety / Advisory / PPE / PHI / Report (`adv.*`, `adv_row.*`, `legal.*`, `wx.*`, `pdf.*`) | **needs native-speaker/agronomist review** | _Pending_ | _Pending_ |

---

## 2. Official Advisory Table Verification & Agronomist Review (`configs/advisory.csv`)

Every numeric label dose in `configs/advisory.csv` is strictly traceable to an official Indian extension/regulatory PDF or crop portal URL. Rows where a label rate for Tomato/Grape and the exact pathogen could not be confirmed in the cited document remain explicitly marked `UNVERIFIED` with empty numeric doses (so the UI/PDF outputs `"Dose not available - follow the product label"`).

**No row has been clinically signed off by a practicing field agronomist yet** (Agronomist sign-off = `_Pending_`).

| Class ID | Crop | Disease Type | CSV Status | Active Ingredient & Group | Document Source Verified | Agronomist Reviewed By | Review Date |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `Tomato___Early_blight` | Tomato | `fungal` | `VERIFIED_ROW` | Mancozeb 75% WG (`FRAC M03`) — `2.0 g/L`, PHI `5-6 days` | Government of India PPQS/CIB&RC Fungicide MUP (30.09.2026) | _Pending_ | _Pending_ |
| `Tomato___Late_blight` | Tomato | `fungal` | `VERIFIED_ROW` | Azoxystrobin 23% SC (`FRAC 11`) — `1.0 ml/L`, PHI `3 days` | Government of India PPQS/CIB&RC Fungicide MUP (30.09.2026) | _Pending_ | _Pending_ |
| `Tomato___Septoria_leaf_spot` | Tomato | `fungal` | `VERIFIED_ROW` | Fluxapyroxad 250 + Pyraclostrobin 250 SC (`FRAC 7 + 11`) — `0.4-0.5 ml/L`, PHI `10 days` | Government of India PPQS/CIB&RC Fungicide MUP (30.09.2026) | _Pending_ | _Pending_ |
| `Tomato___Spider_mites Two-spotted_spider_mite` | Tomato | `mite` | `VERIFIED_ROW` | Fenazaquin 10% EC (`IRAC 21A`, acaricide only) — `2.5 ml/L`, PHI `7 days` | Government of India PPQS/CIB&RC Insecticide/Acaricide MUP (30.09.2026) | _Pending_ | _Pending_ |
| `Tomato___Tomato_Yellow_Leaf_Curl_Virus` | Tomato | `viral` | `VERIFIED_ROW` (no cure) | Roguing + whitefly vector IPM (`IRAC 4A` ref only above ETL; no chemical viral dose) | TNAU Agritech Tomato Leaf Curl Virus Portal | _Pending_ | _Pending_ |
| `Tomato___Tomato_mosaic_virus` | Tomato | `viral` | `VERIFIED_ROW` (no cure) | Mechanical sanitation & roguing only | TNAU Agritech Tomato Mosaic Virus Portal | _Pending_ | _Pending_ |
| `Tomato___Bacterial_spot` | Tomato | `bacterial` | `UNVERIFIED` | Copper-based bactericide group ref + note (`fungicides alone do not control bacteria`) | TNAU Tomato Bacterial Portal | _Pending_ | _Pending_ |
| `Tomato___Leaf_Mold` | Tomato | `fungal` | `UNVERIFIED` | Numeric dose omitted (`UNVERIFIED`) | PPQS/CIB&RC Fungicide MUP Review | _Pending_ | _Pending_ |
| `Tomato___Target_Spot` | Tomato | `fungal` | `UNVERIFIED` | Numeric dose omitted (`UNVERIFIED`) | PPQS/CIB&RC Fungicide MUP Review | _Pending_ | _Pending_ |
| `Grape___Black_rot` | Grape | `fungal` | `UNVERIFIED` | Numeric dose omitted (`UNVERIFIED`) | ICAR-NRC Grapes Annexure-5 Portal | _Pending_ | _Pending_ |
| `Grape___Esca_(Black_Measles)` | Grape | `fungal` | `UNVERIFIED` | Sanitation & dry-weather pruning paste (`UNVERIFIED` foliar rate) | ICAR-NRC Grapes Annexure-5 Portal | _Pending_ | _Pending_ |
| `Grape___Leaf_blight_(Isariopsis_Leaf_Spot)` | Grape | `fungal` | `UNVERIFIED` | Numeric dose omitted (`UNVERIFIED`) | ICAR-NRC Grapes Annexure-5 Portal | _Pending_ | _Pending_ |
| `Tomato___healthy` | Tomato | `healthy` | `NO_TREATMENT_NEEDED` | None (scouting & hygiene only) | Decision Policy Baseline | _Pending_ | _Pending_ |
| `Grape___healthy` | Grape | `healthy` | `NO_TREATMENT_NEEDED` | None (canopy & hygiene only) | Decision Policy Baseline | _Pending_ | _Pending_ |

## 3. Sign-Off Procedure for Reviewers

To move any row or language translation out of `_Pending_`:
1. A qualified agronomist reviews the exact active ingredient, FRAC/IRAC code, PHI, PPE, and label applicability against current CIB&RC / State Agricultural University registrations.
2. A native Hindi (`hi`) or Marathi (`mr`) agricultural extension speaker verifies all safety warnings, units, and non-chemical instructions in `i18n/hi.json` and `i18n/mr.json`.
3. Update the Reviewer Name and Review Date columns above alongside the corresponding PR.
