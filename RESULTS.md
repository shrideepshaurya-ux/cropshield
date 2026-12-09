# CropShield — Master Verification & Honesty Results (`RESULTS.md`)

All metrics below are directly measured from saved JSON evaluation outputs (`models/metadata/`).
**Locked Test Rule:** `models/exported/resnet18.onnx` and its locked PlantVillage test evaluation were never modified or retrained on field/onion images.

---

## 1. End-to-End Audit Comparison (Before vs. After Crop Gate + Soil-Debiased Adapter)

| Benchmark Dataset (`n`) | Metric Reported | Lab-Only Baseline (No Crop Gate) | Naive Soil Adapter (Shortcut Flaw) | **Soil-Debiased Adapter + Crop Gate** |
|---|---|---:|---:|---:|
| **Untouched Real Onions on Soil** (`n=15`) | Safely Abstained / Rejected (`95% Wilson CI`) | `100.0%` `[79.6%, 100.0%]` | **`6.7%`** `[1.2%, 29.8%]` *(FAIL)* | **`93.3%`** `[70.2%, 98.8%]` |
| **Untouched Real Onions on Soil** (`n=15`) | Falsely Accepted `Tomato___healthy` | `0.0%` `[0.0%, 20.4%]` | **`93.3%`** `[70.2%, 98.8%]` *(FAIL)* | **`6.7%`** `[1.2%, 29.8%]` *(1/15: `onion_13`)* |
| **Untouched Real Onions on Soil** (`n=15`) | False Pump Actuations (`pump=ON`) | `0 / 15` | `0 / 15` | **`0 / 15`** (`0.0%`) |
| **Pure Bare-Soil Patches** (`n=30`) | Blocked / Abstained (`95% Wilson CI`) | `100.0%` `[88.7%, 100.0%]` | **`23.3%`** `[11.8%, 40.9%]` *(FAIL)* | **`100.0%`** `[88.7%, 100.0%]` (`93.3%` Crop Gate) |
| **Pure Bare-Soil Patches** (`n=30`) | Falsely Accepted `Tomato___healthy` | `0.0%` | **`76.7%`** `[59.1%, 88.2%]` *(FAIL)* | **`0.0%`** `[0.0%, 11.4%]` |
| **Composited Diseased PV on Soil** (`n=80`) | Flipped to False `Tomato___healthy` | `1 / 80` (`1.3%`) | **`63 / 80`** (`78.8%`) *(FAIL)* | **`0 / 80`** (`0.0%`) *(93.8% safely abstained)* |
| **Plot-Grouped Healthy Seedlings** (`n=64`) | Healthy-Leaf Verified Recall (`95% CI`) | `0.0%` `[0.0%, 5.7%]` | `100.0%` `[94.3%, 100.0%]` *(via shortcut)* | **`73.4%`** `[61.5%, 82.7%]` *(98.4% argmax healthy; 0 sprays)* |
| **PlantVillage Diseased Test Sample** (`n=253`) | Non-Healthy Disease Recall (`95% CI`) | `91.7%` `[87.6%, 94.5%]` | `94.1%` `[90.5%, 96.4%]` | **`90.1%`** `[85.8%, 93.2%]` *(2.8% Crop Gate reject)* |
| **PlantDoc Diseased Shift Sample** (`n=120`) | Non-Healthy Disease Recall (`95% CI`) | `17.5%` `[11.7%, 25.3%]` | `14.2%` `[9.0%, 21.5%]` | **`10.8%`** `[6.4%, 17.7%]` *(89.2% safely abstained)* |

> **Soil-Aware HSV Segmentation Improvement:** Across the 65 unseen seedlings evaluated under [eval_field_pipeline_comparison.py](scripts/eval_field_pipeline_comparison.py), mean false soil/highlight HSV lesion area fell from **`81.27%`** (143 raw images under un-anchored HSV) to **`1.63%`** (`max 7.34%`).

---

## 2. Decomposed ID-Only vs. 256×256 OOD Crops (`n=4,224`, Zero CIFAR-32 Proxy)

From [statistics_honesty_audit.json](models/metadata/statistics_honesty_audit.json) with **500–1,000 Bootstrap 95% CIs**:
* **ID-Only PlantVillage ONNX Test (`n=2,224`):** Accuracy = **`99.82%`** `[99.64%, 99.96%]`. All systems `A–E` achieve **`0.0%`** `[0.0%, 0.0%]` unnecessary spray rate on ID test leaves. System `E` trades **`4.25%`** `[3.40%, 5.13%]` missed-disease monitor rate on ultra-mild low-area (`<3%` synthetic HSV) cases.
* **OOD-Crops-Only (`256×256`, `n=2,000`, excluding CIFAR-10 `32×32` weak proxy):** AUROC = **`0.9703`** `[0.9651, 0.9747]`. Unnecessary chemical intervention rate drops cleanly:
  * `A_standard_argmax` & `B_calibrated_argmax`: **`87.7%`** `[86.1%, 89.1%]`
  * `C_confidence_only`: **`17.1%`** `[15.3%, 18.8%]`
  * `C_plus_weather_baseline` (Fair Confidence + Weather Rules baseline): **`12.9%`** `[11.4%, 14.5%]`
  * `D_ood_aware_selective`: **`10.0%`** `[8.7%, 11.4%]`
  * **`E_full_proposed_framework`**: **`6.8%`** `[5.7%, 8.1%]` *(nearly **halves** false OOD spraying vs. fair `Confidence+Weather` baseline)*

### Ablation Anomaly Explanation (`wo_area_threshold` & `D` vs `E`)
In `src/evaluation/benchmark.py`, `_evaluate_action_list()` charges fixed penalty `c_missed = 4.0` whenever `No spray / monitor` is returned on any diseased class, regardless of lesion area. Because `wo_area_threshold` (`Baseline D`) sprays chemically on every reliable diseased sample (`0.0%` missed disease rate), whereas Full System `E` monitors tiny `<3%` area leaves (`4.25%` ID-only / `1.88%` legacy combined), `wo_area_threshold` avoids `c_missed` penalties and reports slightly lower synthetic expected cost (`1.3601` vs. `1.3768`).

### Split Conformal Prediction Under Distribution Shift (`alpha=0.05`, Target `95%`)
* **PlantVillage Locked Test (`n=2,224`):** **`99.82%`** empirical coverage (`mean_set_size = 1.00`)
* **PlantDoc External Shift (`n=879`):** **`28.44%`** empirical coverage (*undercoverage reported honestly due to covariate shift*)
* **Lab-Only Single-Site Field Seedlings (`n=64`):** **`0.00%`** empirical coverage (*conformal exchangeability fails across dry farm soil shift without adaptation*)

---

## 3. Hardware Watchdog & HIL Verification (`tests/test_hardware_hil.py`)
* Firmware [hardware/cropshield_sprayer_hil.ino](hardware/cropshield_sprayer_hil.ino) enforces both bounded `MAX_SAFE_PULSE_S = 3.0` cutoff and `SERIAL_WATCHDOG_MS = 3500` serial inactivity shutoff (`WATCHDOG:SERIAL_SILENT_OFF`) plus `PING` -> `ACK:PONG`.

---

## 4. Model Card, Data Card & Limitations
* **Field Dataset Card (`data/field_collection/COLLECTION_METADATA.csv`):** Single farm site in Maharashtra region + collector nursery terrace pots; one smartphone camera; single collection window; `130` healthy tomato seedlings (unverified visual appearance, grouped by 6-shot walk blocks + `dhash <= 12` clustering into `adapt` & `test`), `13` nursery captures, and `15` untouched real-world onion greens (`ood_crops/onion/`) kept strictly out of all fitting. Landowner & collector consent recorded; no faces/GPS retained.
* **Limitations & Claims Removed:**
  * Renamed `"Indian field-adapted"` to **`"Single-site field-adapted"`**; replaced `"real-time"` with **`"field-collected"`**.
  * Replaced bare `"100% accuracy on real farm seedlings"` claim with **`"73.4% [61.5%, 82.7%] verified healthy-seedling recall after de-biasing soil shortcuts (98.4% argmax healthy; 0 false sprays)"`**.
  * GrabCut isolation (`field_mode=True`) degrades wide soil seedling recall (`10.77%`) and should remain disabled on soil seedlings (`field_mode=False`).
  * No diseased field-collected tomato plants exist in the collection yet (evaluated via PV `test`, `PlantDoc`, and `80` diseased leaves composited onto real farm soil).
  * Failure Gallery includes: `03_blurry_tomato_leaf.jpg` (blocked by Laplacian blur gate), `onion_01..15` (`14/15` blocked; **`onion_13.jpg`** slipped both gates as `Tomato___healthy 97.5%` with `pump=False`), and `93.8%` abstention on small composited diseased PV leaves surrounded by wide bare soil (`0%` false healthy predictions).
