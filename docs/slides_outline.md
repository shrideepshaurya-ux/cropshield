# Presentation Slide Outline (8–10 Slides)

1. **Title & Honest Framing:** Risk-Aware Smart Precision Sprayer (Tomato & Grape) — VIT Pune SY EDI Team + Honest Statement box.
2. **Problem & Motivation:** Risks of blind argmax spraying (overconfident OOD guesses, blurry inputs, spraying before rain, unsafe LLM-generated chemical advice).
3. **End-to-End Gated Pipeline:** Diagram of all stages (Quality Gate → Classifier → Temperature Scaling → Entropy/OOD Gate → HSV Rough Area → Weather → Expected-Loss Policy → Official CSV Advisory → Water-Only Relay).
4. **Datasets & Leakage Control:** PlantVillage (`22,222` Tomato+Grape, `67` within-class pHash duplicates removed → `22,155` split `70/10/10/10` with `0` cross-split pHash leaks) + OOD (`2,000` unfamiliar `256×256` crops + `2,000` `32×32` non-leaf) + PlantDoc (`879` matched Tomato+Grape shift images across `11` classes).
5. **Backbone & Calibration Results:** `ResNet18` (`val_macro_f1=0.9944`, `test_acc=0.9977`, `test_f1=0.9975`, `42.66 MB` ONNX, `65.8 ms/img` CPU) vs `MobileNetV3-small` (`val_macro_f1=0.9911`, `5.86 MB` ONNX, `10.35 ms/img` CPU); reliability diagram (`Test ECE=0.0034`, `Brier=0.0042`).
6. **OOD, Risk-Coverage & PlantDoc Domain Shift:** OOD Energy `AUROC=0.9618` (crops, `FPR@95=0.1425`) & `0.9719` (non-leaf, `FPR@95=0.1460`), `Test AURC=0.00005`, and PlantDoc drop (`28.90%` accuracy on `resnet18`) proving lab-vs-field gap.
7. **Decision Policy, Cost Sweep & Ablations:** Unnecessary intervention drops `89.24% (A/B) → 22.21% (C) → 11.38% (D) → 8.17% (Full)` with lowest expected cost (`1.3768`), plus `wo_ood_check` (`14.98%`) and `wo_weather` (`11.21%`) ablations and cost-sweep plot.
8. **Live Streamlit Demo & Safety Checks:** Screenshots of the 4 preset cases (clear diseased, healthy, blurry reject, unfamiliar crop OOD) + water-only relay OFF on abstention + `28/28` pytest tests passing.
9. **Limitations, Citations & Future Work:** Lab-background gap, unvalidated HSV area, illustrative costs, unvalidated advisory scope, field-trial roadmap & IPR cell review note.
