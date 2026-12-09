# CropShield — Master Verification & Honesty Results (`RESULTS.md`)

All metrics below are taken directly from saved evaluation artifacts in `models/metadata/` ([`field_adapter_audit_after.json`](models/metadata/field_adapter_audit_after.json), [`field_adapter_audit_before.json`](models/metadata/field_adapter_audit_before.json), [`statistics_honesty_audit.json`](models/metadata/statistics_honesty_audit.json), [`metrics_resnet18.json`](models/metadata/metrics_resnet18.json), and [`field_65_pipeline_eval.json`](models/metadata/field_65_pipeline_eval.json)).
**Locked Test Rule:** `models/exported/resnet18.onnx` and `data/splits/split.json` were never modified or retrained on field or onion images.

---

## 0. Pipeline Configuration Legend (Config Tagging)

Every reported metric corresponds strictly to one of the exact configurations below:
* **`Base-PyTorch` (Colab Test `n=2,216`):** Fine-tuned PyTorch `resnet18_best.pt` evaluated on Colab's original `split.json` (`2,216` images); Crop Gate OFF, Adapter OFF, OOD Gate OFF -> **`99.77%` (`0.99774`)** accuracy ([`metrics_resnet18.json`](models/metadata/metrics_resnet18.json)).
* **`Config A` (`Base ONNX`, Adapter OFF, Crop Gate OFF):** Exported `resnet18.onnx` + `temperature=1.006` + PV-calibrated OOD/Entropy gate (`split.json n=2,224`) -> **`99.82%` `[99.54%, 99.93%]` Wilson / `[99.64%, 99.96%]` Bootstrap** raw argmax, **`93.53%`** gated exact accuracy.
* **`Config B` (`Base ONNX + Crop Gate`, Adapter OFF, Crop Gate ON):** `Config A` preceded by the 512-d Crop Gate (`min_conf=0.7825`, `foliar>=1.6%`) -> **`99.82%`** raw argmax, **`90.15%`** gated exact accuracy on PV Test.
* **`Legacy Naive Adapter` (`2528b6e`, 14-class, Crop Gate OFF):** Older non-debiased 512-d field head (archived before soil debiasing) -> **`99.64%`** raw argmax on PV Test, **FAILED shortcut audit** (`93.3%` onions & `78.8%` composites flipped to `Tomato___healthy`).
* **`Config C` (`Debiased Adapter`, Adapter ON, Crop Gate OFF):** Retrained Soil-Debiased 15-class (14 classes + 15th soil/OOD sink) 512-d adapter + sink/OOD gate (`split.json n=2,224`) -> **`99.33%`** raw argmax, **`94.11%`** gated exact accuracy.
* **`Config D` (`Full Guarded Pipeline`, Adapter ON, Crop Gate ON):** Crop Gate ON + Soil-Debiased 15-class Adapter ON + Sink/OOD Gate ON -> **`99.33%`** raw argmax, **`91.95%`** gated exact accuracy on PV Test.

---

## 1. End-to-End Shortcut, Bare-Soil & Real Onion OOD Audit (`n=4` Configs + Legacy Naive)

All single-site seedlings come from one farm plot (`130` grouped by 6-shot walk blocks + `dhash <= 12` clustering into `adapt` and held-out `field_test` `n=64`; closest cross-split distance `dhash = 15 > 12`, `0` image overlap).
**Zero Bare-Soil Leakage:** All `30` `field_test` soil corners come strictly from held-out `field_test` images (`fit_eval_filename_overlap_count = 0`), plus `6` completely disjoint bare-soil corners from the untouched `onion` frames (`bare_soil_disjoint_onion_plot`). *Caveat: all photos come from the same geographic day/site.*

| Evaluation Set (`n`) | Metric (`95% Wilson CI`) | `Config A` (Base OFF/OFF) | `Config B` (Base + CropGate) | Legacy Naive Adapter (`2528b6e`) | `Config C` (Debiased, No CropGate) | **`Config D` (Full: Debiased + CropGate)** |
|---|---|---:|---:|---:|---:|---:|
| **Untouched Onion Greens on Soil** (`n=15`) | Safely Blocked / Abstained | `100.0%` `[79.6%, 100%]` | `100.0%` `[79.6%, 100%]` | **`6.7%`** `[1.2%, 29.8%]` *(FAIL)* | **`93.3%`** *(1/15 `onion_13` slipped)* | **`93.3%`** `[70.2%, 98.8%]` (**1/15 slipped: `onion_13`**) |
| **Untouched Onion Greens on Soil** (`n=15`) | False `Tomato___healthy` Accepted | `0.0%` | `0.0%` | **`93.3%`** *(14/15; FAIL)* | `6.7%` (`1/15`: `onion_13`) | **`6.7%`** (`1/15`: **`onion_13`**; **`0/15` sprays**) |
| **Held-Out Bare Soil (`field_test`)** (`n=30`) | Blocked / Abstained (`0` false healthy) | `100.0%` | `100.0%` (`96.7%` CG) | **`23.3%`** *(76.7% false healthy)* | `100.0%` | **`100.0%`** `[88.7%, 100%]` (`96.7%` CG, **`0` false healthy**) |
| **Disjoint Onion-Plot Bare Soil** (`n=6`) | Blocked / Abstained (`0` false healthy) | `100.0%` | `100.0%` (`100%` CG) | — | **`66.7%`** *(2/6 false healthy!)* | **`100.0%`** `[61.0%, 100%]` (`100%` CG, **`0` false healthy**) |
| **Composited Diseased PV on Soil** (`n=80`) | Raw Missed as Healthy -> Gated Missed | `0/80` -> `0/80` | `0/80` -> `0/80` | **`63/80 (78.8%)`** *(FAIL)* | `6/80` -> `0/80` (`95.0%` abs.) | **`6/80 (7.5%)` raw -> `0/80 (0.0%)` gated** (`95.0%` abstained) |
| **Composited Diseased PV on Soil** (`n=80`) | Raw Exact Class / Raw Non-Healthy Recall | `35.0%` / `100.0%` | `35.0%` / `100.0%` | — / `21.3%` | `57.5%` / `92.5%` | **`57.5%` raw exact / `92.5%` raw dis.** (`5.0%` gated) |
| **Plot-Grouped Healthy Seedlings** (`n=64`) | Healthy Verified Recall (`95% CI`) | `0.0%` `[0.0%, 5.7%]` (`1` spray) | `0.0%` (`1` spray) | `100.0%` *(via shortcut)* | `73.4%` (`0` sprays) | **`73.4%`** `[61.5%, 82.7%]` (`98.4%` raw argmax; **`0` sprays**) |

### Explaining the ~`26.6%` (`17/64`) Usability Cost on Healthy Seedlings (`Config D`)
Although `0 / 64` seedlings trigger a false chemical spray and `63 / 64` (`98.4%`) have `Tomato___healthy` as their raw argmax prediction (`Config C/D`), **`17 / 64` (`26.6%`) are routed to `Expert verification`** (human review cost):
1. **`2 / 64` (`3.1%`) Crop Gate false rejections:** `img61.jpeg` scored `tomato 70.4% < 78.25% MIN_CONF` (`unrecognized`) and `img145.jpeg` predicted `non_target_crop` (`43.3%`).
2. **`2 / 64` (`3.1%`) Soil Sink gate rejections:** `img123.jpeg` (`sink_prob = 0.18 > 0.152`) and `img130.jpeg` (`0.19 > 0.152`) had excessive soil background ratio.
3. **`12 / 64` (`18.8%`) PV-Weighted OOD/Entropy gate abstentions:** Even when softmax predicted `Tomato___healthy` (`0.66–0.968`), threshold fitting (`np.vstack([e_val_2227, e_adapt_val_20])`) was 99% weighted toward plain-background PV leaves (`max_ood_energy = -6.20`), rejecting normal field seedlings at `E = -6.09 to -4.31`.
4. **`1 / 64` (`1.6%`) Disease uncertainty abstention:** `img70.jpeg` predicted `Tomato___Tomato_mosaic_virus (0.214)` with high entropy (`0.813`) and abstained safely.

### Why `95.0%` (`76/80`) of Composited Diseased Leaves Abstained (`Config D`)
The **`5.0%` (`4/80`) gated disease recall** on pasted composites must **not** be misinterpreted as clean field disease understanding: median OOD free energy on pasted composites was **`-3.954`** (`Config D`) / **`-3.785`** (`Config A`), compared to **`-9.769`** on real PV leaves and **`-7.005`** on real field seedlings, plus **`30.0%` (`24/80`)** Crop Gate rejections — showing the OOD gate largely rejects hard-pasted cut edges as visually unnatural. Comparing raw argmax *before* gating separates adapter debiasing: exact disease accuracy rises from `35.0%` (`Config A`) to **`57.5%`** (`Config C/D`), and raw missed-as-healthy drops from `78.8%` (`Legacy Naive`) to **`7.5%` (`6/80`)**.

> **Soil-Aware HSV & GrabCut Note (`field_65_pipeline_eval.json` on grouped `n=64`):** Mean `G - R` leaf-anchored HSV lesion area is **`1.56%`** (`max 9.16%`; vs `81.27%` un-anchored raw soil HSV across 143 captures). Enabling GrabCut (`field_mode=True`) degrades healthy recall on grouped seedlings to **`4.69%`** (`3/64`, with `3` false pump triggers; `10.77%` on the legacy ungrouped `65` split) and must stay OFF on bare-soil seedlings.

---

## 2. Crop Gate False-Reject Rate & Adapter ON vs OFF (`PV Test n=2,224` & `PlantDoc n=879`)

Evaluated across **100%** of locked PlantVillage ONNX Test (`2,224` images: `1,818` Tomato, `406` Grape; `2,024` diseased) and **100%** of PlantDoc (`879` real-world web field photos: `746` Tomato, **`133` Grape (`69` healthy + `64` Black Rot)**; `747` diseased):

| Pipeline Configuration | PV Test Raw Acc (`n=2,224`) | **PV Crop Gate False Reject (All / Tom / Grp)** | PV Disease Recall (`Gated / Raw`, `n=2,024`) | PV Missed Dis. (`Raw / Gated`) | **PlantDoc Raw Acc (`n=879`)** | **PlantDoc Crop Gate False Reject (All / Tom / Grp)** | **PlantDoc Disease Recall (`Gated / Raw`, `n=747`)** | **PlantDoc Missed-Dis -> Healthy (`Raw / Gated`)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Config A` (Base ONNX, CG OFF)** | **`99.82%`** | `0.00%` *(OFF)* | `93.5%` / `100.0%` | `0` / **`0`** | `28.67%` | `0.00%` *(OFF)* | `17.9%` / `99.6%` | `0.40%` (`3`) / **`0.00%` (`0`)** |
| **`Config B` (Base ONNX + Crop Gate)** | `99.82%` | **`4.09%`** (`4.24%` / `3.41%`) | `90.3%` / `100.0%` | `0` / **`0`** | `28.67%` | **`46.30%`** (`39.8%` / **`82.7%`**) | `11.4%` / `99.6%` | `0.40%` (`3`) / **`0.00%` (`0`)** |
| **`Config C` (Debiased Adapter, CG OFF)** | **`99.33%`** | `0.00%` *(OFF)* | `94.0%` / `99.95%` | `1` / **`0`** | **`35.61%`** | `0.00%` *(OFF)* | `13.0%` / `94.4%` | `5.62%` (`42`) / `0.67%` (`5`) |
| **`Config D` (Debiased Adapter + CG)** | **`99.33%`** | **`4.09%`** (`4.24%` / `3.41%`) | `91.9%` / `99.95%` | `1` / **`0`** | **`35.61%`** | **`46.30%`** (`39.8%` / **`82.7%`**) | `10.4%` / `94.4%` | `5.62%` (`42`) / `0.67%` (`5`) |

* **Critical Crop Gate Usability Finding:** While the lightweight ResNet18 Crop Gate only rejects **`3.12%`** of single-site field seedlings (`2/64`) and **`4.09%`** of studio PV Test leaves (`4.24%` Tomato / `3.41%` Grape), it wrongly rejects **`46.30%`** of external field-style **PlantDoc** targets (**`39.81%`** of Tomatoes and **`82.71%`** of real-world field Grapes!). Thus, **this PlantVillage-ResNet18 Crop Gate is NOT usable for general multi-vineyard / open-world deployment** without replacing the gate encoder with an open-set backbone (e.g. `CLIP`) and field vineyard grape examples.
* **Adapter Tradeoff on Shifted Disease Data (`PlantDoc n=747` diseased):** Turning the Debiased Adapter ON (`Config C/D`) raises raw PlantDoc 14-class accuracy from `28.67%` to `35.61%`, **but** increases raw missed-disease-as-healthy from `0.40%` (`3/747`) to **`5.62%` (`42/747`)**, leaving **`0.67%` (`5/747`)** missed-disease errors even after OOD gating (`0/747` with Adapter OFF `Config A/B`).

---

## 3. Decomposed ID-Only vs. 256×256 OOD Crops (`n=4,224`, Zero CIFAR-32 Proxy)

From [`statistics_honesty_audit.json`](models/metadata/statistics_honesty_audit.json) (`Config A` thresholds on `split.json`, **500–1,000 Bootstrap 95% CIs**):
* **ID-Only (`Config A` Base ONNX on PV Test `n=2,224`):** Accuracy = **`99.82%`** `[99.64%, 99.96%]`. All systems `A–E` have `0.0%` unnecessary spray rate; System `E` trades `4.25%` `[3.40%, 5.13%]` missed-disease monitor rate on ultra-mild `<3%` synthetic area cases.
* **OOD-Crops-Only (`256x256` PV non-target classes, `n=2,000`, excluding CIFAR-10 `32x32` weak proxy):** Energy AUROC = **`0.9703`** `[0.9651, 0.9747]`. Unnecessary spray rate drops:
  * `A_standard_argmax` / `B_calibrated_argmax`: **`87.7%`** `[86.1%, 89.1%]`
  * `C_confidence_only`: **`17.1%`** `[15.3%, 18.8%]`
  * `C_plus_weather_baseline` (Fair Confidence + Weather Rules baseline): **`12.9%`** `[11.4%, 14.5%]`
  * `D_ood_aware_selective`: **`10.0%`** `[8.7%, 11.4%]`
  * **`E_full_proposed_framework`**: **`6.8%`** `[5.7%, 8.1%]`
* **Ablation Cost Explanation (`wo_area_threshold`):** `_evaluate_action_list()` charges `c_missed = 4.0` whenever `No spray / monitor` is assigned to a diseased class regardless of area, so always-spraying baselines avoid that synthetic penalty (`1.3601` vs. `1.3768`).
* **Split Conformal Coverage Under Domain Shift (`alpha=0.05`, Target `95%`):**
  * `Config A` PV Locked Test (`n=2,224`): **`99.82%`** (`mean_set_size = 1.00`)
  * `Config A` PlantDoc Shift (`n=879`): **`28.44%`** *(thumbnail pre-pass)* / **`28.90%`** *(`metrics_resnet18.json` full-res Colab PyTorch)* — honest severe undercoverage under covariate shift.
  * `Config A` Lab-Only Grouped Seedlings (`n=64`): **`0.00%`**

---

## 4. Failure Gallery (Incl. `onion_13.jpg`) & Scope Limitations

### Known Failure Gallery
1. **Slipped Onion OOD (`onion_13.jpg` — `1/15` missed under `Config C/D`; see [`app/assets/failure_gallery/onion_13_false_tomato.jpg`](app/assets/failure_gallery/onion_13_false_tomato.jpg)):**
   * **Observed Verdict (`Config D`):** Crop Gate = `tomato` (`0.932 >= 0.7825`), Disease Head = `Tomato___healthy` (`0.9746`, `E = -6.80 <= -6.20`, `norm_entropy = 0.059`) -> accepted as `No spray / monitor` (**`relay pump_on = False`**).
   * **Visual Root Cause:** Unlike wide onion scenes (`onion_01, 03, 06, 08`), `onion_13.jpg` is a close-up of bright green cylindrical onion shoots sweeping across sunlit brown clay soil with no horizon/sky, collector fingertips at top-left, and small compound/broadleaf dicot weeds in the bottom-left corner. Under `224x224` PlantVillage-ResNet18 GAP features — with `0` onion or weed examples in fitting — `"slender bright-green shoots over Maharashtra brown clay soil"` mapped directly onto the `field_adapt` healthy seedling manifold. **Never quote `93.3%` without noting `1/15 (onion_13) slipped through as Tomato___healthy`.**
2. **Quality Blur Gate (`03_blurry_tomato_leaf.jpg`):** Rejected at Laplacian variance quality check before inference (`pump=False`).
3. **High-Res OOD/Composite Shift:** `95.0%` of pasted PV diseased-on-soil composites abstained largely from hard cut-out energy shift (`E_p50=-3.954`).

### Scope & Claim Discipline
* **Non-Target Crop Scope:** Non-target real-world field testing covers **`15` field-collected onion photos and bare soil only (`30` held-out `field_test` corners + `6` disjoint onion-plot corners)**. No claims are made for wild generalization to unseen crop species; morphologically closer solanaceous look-alikes (**chilli, brinjal, potato**) were **never field-tested** (`CropGate` saw only studio PlantVillage pepper/potato examples) and represent the primary unmeasured false-accept risk.
* **Field Dataset Card (`data/field_collection/COLLECTION_METADATA.csv`):** Single site in Maharashtra belt + collector nursery terrace pots (`130` healthy-appearance seedlings, `13` exploratory nursery captures, `15` untouched onions; unverified visual labels, no PCR/agronomist assay, zero diseased field tomato captures).
* **Terminology Standardized:** `"Single-site field-adapted"` (replaces `"Indian field-adapted"`) and `"field-collected"` (replaces `"real-time"`).

---

## 5. Hardware Watchdog & Bench Test Status (`hardware/cropshield_sprayer_hil.ino`)
* **Verified Firmware Bounds + Software HIL State Machine (`tests/test_hardware_hil.py`):**
  * **Firmware max pulse clamp:** `MAX_SAFE_PULSE_S = 3.0` (`if (isnan(dur) || dur < 0.2f) dur = 0.2f; if (dur > MAX_SAFE_PULSE_S) dur = MAX_SAFE_PULSE_S;`) enforces a hard `<= 3.0s` cutoff in hardware `loop()` regardless of longer host commands (plus `min(max(d, 0.2), 3.0)` on Python side).
  * **Serial-silence watchdog:** `SERIAL_WATCHDOG_MS = 3500` stops any active pump (`WATCHDOG:SERIAL_SILENT_OFF`) if serial communication goes silent mid-pulse during continuous streaming/re-triggers.
* **Physical USB Cable-Unplug Status:** **Not physically executed on hardware in this environment** because no Arduino/ESP32 serial device is attached (`COM ports: []`). Use the physical bench verification checklist in [`hardware/README.md`](hardware/README.md) with external 5V supply to verify physical cable unplugging on the real relay rig.
