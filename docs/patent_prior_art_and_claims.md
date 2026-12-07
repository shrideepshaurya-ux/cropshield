# Patent Prior-Art Search Notes & Draft Claim Structure (Educational Reference)

> **CRITICAL IPR RULE:** Do **not** publicly present, publish a paper, upload code to a public repository, or demonstrate this work externally before consulting your institute's **IPR Cell** (VIT Pune IPR / Entrepreneurship Cell) or a registered patent attorney/agent. Public disclosure before filing can destroy novelty under Indian Patent Act Section 29–34 exceptions.

## 1. Prior-Art Search Protocol (Run Before Claim Finalization)
Search these three databases and record exact publication numbers, filing dates, and differences:
1. **Indian Patent Office (IPO / InPASS):** `https://iprsearch.ipindia.gov.in/PublicSearch`
   - Queries: `"precision spraying" AND "plant disease"`, `"pesticide" AND "image processing" AND "weather"`, `"agricultural sprayer" AND "neural network"`.
2. **Google Patents:** `https://patents.google.com/`
   - Queries: `"precision spraying" "plant disease" "deep learning"`, `"agricultural sprayer" "uncertainty" OR "out-of-distribution"`, `"variable rate" "weather forecast" "fungicide" "vision"`.
3. **Google Scholar / IEEE / ACM:**
   - Queries: `"plant disease" "out-of-distribution" "precision spraying"`, `"temperature scaling" "plant disease" "decision"`, `"expected loss" "pesticide" "image classification"`.

### Initial Literature Context Observed (Accessed 2026-12-07)
- Existing agricultural vision patents and papers widely cover **camera-based plant/weed detection + CNN classification + solenoid/nozzle actuation** for variable-rate or spot spraying.
- Academic studies also recognize the **lab-to-field reliability gap** (overconfident PlantVillage predictions failing under field domain shift or unseen stresses) and separately apply **temperature scaling, predictive entropy, or OOD detection** in deep learning.
- **Unverified Potential Novelty Angle:** Novelty is **unverified** until your prior-art log is completed AND your Kaggle GPU ablation study demonstrates measurable benefit from combining: (a) pre-inference quality + reliability/OOD abstention gating that withholds chemical guidance, (b) expected-loss minimization combining calibrated disease posterior + lesion area heuristic + forecast rain/weather timing rules, and (c) safety-interlocked actuator gating.

## 2. Preliminary Draft Claim Outline (For IPR Cell Review — Not Legal Advice)
- **Claim 1 (Independent Method Claim):** A computer-implemented decision-support method for crop protection comprising:
  1. Receiving an input leaf image and executing an image-quality gate (blur, exposure, resolution, integrity);
  2. Computing calibrated class probabilities via temperature scaling using a fine-tuned neural network;
  3. Computing an uncertainty and out-of-distribution (OOD) reliability score and abstaining with zero chemical guidance when either quality or reliability thresholds fail;
  4. Estimating a discolored leaf-area ratio and retrieving meteorological context (including short-horizon precipitation and wind speed); and
  5. Selecting one discrete management action (`monitor`, `consider intervention`, `delay and reassess`, or `expert verification`) by minimizing expected loss parameterized by calibrated disease probability, affected-area modulation, and weather timing penalties.
- **Claim 2 (System Claim):** A processor and memory configured to execute the method of Claim 1 alongside a curated non-generative advisory lookup table linked to official extension records.
- **Claim 3 (Dependent Actuator Control Claim):** The system of Claim 2, further comprising a relay and pump actuator interlock configured to permit fluid actuation **strictly** when the selected action is immediate intervention and both quality and reliability gates pass.

## 3. Design Registration Note
Under the Indian **Designs Act, 2000**, a **design registration** protects *only* the visual aesthetic shape/configuration of a physical article (e.g., a custom-molded sprayer enclosure or nozzle housing). Software logic, pipelines, and standard off-the-shelf microcontroller boxes are not eligible for design registration.
