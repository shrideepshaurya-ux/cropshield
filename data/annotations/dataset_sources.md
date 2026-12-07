# Dataset Sources, Versions, Licences & Audit Notes

> Note: PlantVillage contains lab-style leaf photos on plain backgrounds and cannot justify field-robustness claims.

## PlantVillage
- **Resolved path:** `C:\Users\welcome\.gemini\antigravity\scratch\smart-precision-sprayer\data\raw\plantvillage\raw\color`
- **Configured source:** spMohanty/PlantVillage-Dataset (GitHub) & mohanty/PlantVillage (Hugging Face)
- **Configured version:** 1.0.0 (2016-09-01 per CITATION.cff)
- **Configured licence:** CC BY-SA 3.0 noted in plant_village.py (no LICENSE file in repo root; original paper Frontiers in Plant Science 2016)
- **Valid images audited:** 54305
- **Metadata files found on disk:** ['C:\\Users\\welcome\\.gemini\\antigravity\\scratch\\smart-precision-sprayer\\data\\raw\\plantvillage\\CITATION.cff', 'C:\\Users\\welcome\\.gemini\\antigravity\\scratch\\smart-precision-sprayer\\data\\raw\\plantvillage\\README.md', 'C:\\Users\\welcome\\.gemini\\antigravity\\scratch\\smart-precision-sprayer\\data\\raw\\plantvillage\\README_HF.md']
- **Domain note:** Lab-style leaf images against plain backgrounds; cannot support field-robustness claims.

## PlantDoc
- **Resolved path:** `C:\Users\welcome\.gemini\antigravity\scratch\smart-precision-sprayer\data\raw\plantdoc`
- **Configured source:** pratikkayal/PlantDoc-Dataset (GitHub, Singh et al. CoDS-COMAD 2020)
- **Configured version:** master (CoDS-COMAD 2020 release)
- **Configured licence:** CC BY 4.0 (verified in LICENSE.txt)
- **Valid images audited:** 2572
- **Metadata files found on disk:** ['C:\\Users\\welcome\\.gemini\\antigravity\\scratch\\smart-precision-sprayer\\data\\raw\\plantdoc\\LICENSE.txt', 'C:\\Users\\welcome\\.gemini\\antigravity\\scratch\\smart-precision-sprayer\\data\\raw\\plantdoc\\README.md']
- **Domain note:** External field-style test set for domain shift only; never used for training.

## Non-Leaf OOD
- **Resolved path:** `None`
- **Configured source:** Non-leaf OOD images (TODO: record source once collected)
- **Configured version:** TODO_VERIFY_FROM_SOURCE
- **Configured licence:** TODO_VERIFY_FROM_SOURCE
- **Valid images audited:** 0
- **Metadata files found on disk:** []

## PlantDoc Domain-Shift Coverage Note
- Matched 9 Tomato classes and 2 Grape classes in PlantDoc.
