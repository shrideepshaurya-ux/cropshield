# CropShield — Project Pitch & Viva Defense Guide

**Project Title:** CropShield — Risk-Aware Smart Precision Sprayer: A Reliability-Gated, Weather-Aware Decision Framework for Crop Disease Spraying Recommendations  
**Team:** Shrideep Shaurya (1251030442), Shubh Aggarwal (1251030197), Shubham N Yadav (1251030276), Smith Patil (1251030005)  
**Department:** Computer Science & Engineering (AI & ML), BRACT'S Vishwakarma Institute of Technology, Pune  
**Guide:** Prof. Sonal Fatangare  

---

## 1. 60-Second Elevator Pitch (Spoken Script)

> "Hello everyone. Most AI plant disease apps have a dangerous blind spot: they always force a guess. If a farmer uploads a blurry photo, a dark photo, or even a leaf from an apple or corn crop the model was never trained on, a standard neural network still guesses a tomato disease with high confidence. Blindly spraying chemicals based on that prediction wastes pesticides, pollutes soil and water, or leaves an actual outbreak untreated.
>
> We built **CropShield** — a reliability-gated, weather-aware precision crop protection platform for Tomato and Grape crops. Instead of stopping at a raw disease label, every leaf passes through **five mandatory safety stages**:
> 1. **Image Quality Gate** rejecting corrupt, dark, low-resolution, or blurry uploads strictly in memory;
> 2. **Temperature-Calibrated ONNX Runtime CNNs** (`ResNet18` and `MobileNetV3-small`) trained on deduplicated, leakage-free PlantVillage splits;
> 3. **Entropy & Free-Energy Out-of-Distribution (OOD) Gate** that automatically abstains on unfamiliar crops (`0.9618` OOD AUROC) and locks all spray advice;
> 4. **OpenCV HSV Lesion Mapping & Weather Gate** checking rough visible discoloration alongside live `Open-Meteo` / manual rainfastness and drift rules (FAO & Cornell guidelines); and
> 5. **Expected-Loss Decision Engine + Official Extension Advisory**, picking *No Spray / Monitor*, *Consider Intervention*, *Delay & Reassess*, or *Expert Verification* — never generating unverified pesticide doses from AI, and enabling our water-only relay pulse strictly when intervention passes every check.
>
> On our `6,216`-image combined test and unfamiliar-crop benchmark, CropShield cuts unnecessary spray recommendations from **`89.2%` down to `8.2%`**, reaches **`99.77%` locked test accuracy**, and runs smoothly on a standard laptop CPU in **`62.6 ms`** (`10.3 ms` with `MobileNetV3-small`)."

---

## 2. 3-Minute Full Presentation Pitch (Structured Flow)

### Slide 1 — The Real-World Problem
- Conventional agri-vision prototypes behave as closed-world `argmax` classifiers: every input gets forced into one training class.
- Overconfidence + domain shift (`99.77%` on lab PlantVillage vs. `28.90%` zero-shot on wild field PlantDoc images across `879` matched images) means acting solely on top-1 predictions causes wrong spraying.
- Even when a diagnosis is right, spraying right before rain causes chemical washoff, and blind dose generation risks regulatory non-compliance (CIB&RC / Insecticides Act, 1968).

### Slide 2 — Engineering Rigor & Anti-Leakage Pipeline
- Audited **`54,305` valid PlantVillage images** (`22,222` Tomato/Grape target across 14 classes + `32,083` unfamiliar crop images across 12 OOD crops) and **`2,572` PlantDoc images** (`879` matched field images).
- Used **64-bit DCT perceptual hashing (`Hamming <= 4`)** to detect 72 near-duplicate pairs and remove **`67` within-class duplicates** prior to leaf-grouped **`70/10/10/10` splitting** across **`10,668` unique leaf groups** (`0` overlap).
- Enforced a strict **one-time held-out test lock (`TEST_DONE` sentinel)** after fitting temperature scaling (`T = 1.006` ResNet18, `T = 0.888` MobileNetV3-small) and reliability thresholds strictly on validation/calibration splits.

### Slide 3 — Results & Why Every Gate Matters
- **Model Selection:** ResNet18 (`99.55%` val acc, `0.9944` val macro-F1, `42.66 MB` ONNX) selected for precision alongside MobileNetV3-small (`99.19%` val acc, `5.86 MB` ONNX, `10.32 ms` CPU).
- **Locked Test Set (`2,216` held-out images):** **`99.77%` accuracy**, **`0.9975` macro-F1**, **`0.00337` ECE**, **`0.00417` Brier score**, **`5.03e-5` AURC**.
- **OOD Separation:** **`0.9618` AUROC** on unfamiliar `256×256` crops (`0.9719` CIFAR-10 non-leaf proxy; `0.9669` combined).
- **Benchmark & Ablations (`6,216` ID Test + OOD):**
  - Baseline A (Standard Classifier): `89.24%` unnecessary interventions
  - Baseline C (Confidence Selective): `22.21%` unnecessary interventions
  - Baseline D (OOD-Aware Selective): `11.38%` unnecessary interventions
  - **Full CropShield Framework (E):** **`8.17%` unnecessary interventions** (`0.0188` missed disease rate; dropping OOD check spikes unnecessary sprays back to `14.98%`).

### Slide 4 — Safety, UI & Reproducibility
- 4-page **CropShield** Streamlit dashboard (`Overview`, `Diagnostics Lab`, `Advisory & Safety`, `Research & Benchmarks`), running lightweight **ONNX Runtime** (`0.318 GB` peak RSS RAM, `108.86 MB` app runtime without raw datasets or PyTorch server bloat).
- Strict **non-prescriptive safety**: official curated CSV (`TNAU Agritech`, `NHB`, `ICAR-IIHR`, `ICAR-NRC Grapes Annexure-5`, `MANAGE`) + pure arithmetic farmer label calculator + `WaterRelayController` (`PULSE:1.50\n` simulated water-only interlock).
- Verified by **`28/28` automated `pytest` checks** (8 dedicated safety invariants covering corrupt files, zero disk retention, blur, OOD, missing/rainy weather, missing advisories, and hardware relay lock).

---

## 3. 2-Minute Live Demo Script (What to Click During Evaluation)

1. **`Overview` Page:** Highlight the 5-stage gated flow, `99.77%` test accuracy, `0.9618` OOD AUROC, and `89.2% → 8.2%` unnecessary spray drop.
2. **`Diagnostics Lab` — Scenario 1 (`Clear Diseased — Tomato Early Blight`):** Show quality verification (`5277.97` sharpness), calibrated `99.9%` Early Blight prediction (`OOD Energy: -9.89`), `22.43%` HSV rough lesion overlay, favorable manual weather (`24°C`, `65% RH`, `5.5 km/h` wind), and expected-loss winner **`Consider intervention` (`0.850` vs. `5.000` No Spray)**.
3. **Flip Rain Slider / Select `Unfamiliar Crop — Apple Scab (OOD)`:** Show how even on a sharp green leaf, raw classifier bias (`64.9% Tomato Late Blight`) is caught immediately by Free-Energy (`-1.98 > -8.38`) & Entropy (`0.458 > 0.021`) -> flips to **`ABSTAINED — REVIEW / Expert verification`** and locks **`RELAY: SAFE OFF`**.
4. **`Advisory & Safety` Page:** Switch back to Early Blight to display cited `TNAU/NHB` advisory cards, 5 regulatory safety pillars, tank-mix arithmetic helper (`2.50 × 15 L = 37.5 g or mL`), and water-only serial relay status.
5. **`Research & Benchmarks` Page:** Open *Policy Benchmark & Ablations* tab to prove Baselines A–E, ablations, and cost sweep `1x–12x`.

---

## 4. Tough Examiner Q&A (Cheat Sheet)

| Question | Confident, Honest Answer |
| :--- | :--- |
| **Why is PlantDoc accuracy `28.9%`?** | Because PlantVillage consists of uniform studio backgrounds, whereas PlantDoc contains wild cluttered backgrounds and lighting shift. Rather than hiding this gap, we measured it openly (`879` images) as quantitative proof that field deployments must use quality gating, OOD abstention, and domain adaptation before trusting predictions blindly. |
| **Why didn't you let the AI recommend dosages?** | Under India's Insecticides Act (1968) and CIB&RC regulations, autonomous chemical prescription from an unvalidated vision model is unsafe and legally non-compliant. Our advisory table retrieves only cited government/ICAR extension references and performs deterministic arithmetic strictly on rates the user reads off the registered bottle label. |
| **How did you guarantee zero data leakage?** | We clustered near-duplicate images via 64-bit DCT pHash (`Hamming <= 4`), removed `67` redundant within-class duplicates, grouped images by source `leaf_id` (`10,668` groups), ran stratified group splitting, and verified zero overlap via automated assertions in `tests/test_split.py`. |
| **Why include a water-only relay if you didn't do field trials?** | It demonstrates safe hardware cyber-physical fail-safe design (`WaterRelayController` locks `SAFE OFF` on every abstain, blur, missing-weather, or rain-delay condition and pulses only on `Consider intervention`), while avoiding unsafe chemical actuation in an academic lab setting. |
| **Could this run on edge hardware like Raspberry Pi?** | Yes — exporting to `ONNX Runtime` decouples inference from PyTorch (`~109 MB` runtime codebase, `5.86 MB` MobileNetV3-small ONNX at `10.32 ms` CPU inference and `~326 MB` RSS RAM). |
