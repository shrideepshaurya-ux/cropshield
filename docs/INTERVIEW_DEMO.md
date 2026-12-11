# CropShield interview demo

CropShield is a decision-support prototype for tomato and grape photos. It connects image screening, CPU ONNX inference, a crop gate, predictive uncertainty, weather and four management actions. The dashboard displays a water-only relay simulation.

## Walkthrough

| Page | Demo check |
|---|---|
| Overview | Introduce the four management actions and supported crops. |
| Diagnostics Lab | Choose the blurry preset and observe the retake request. Choose Apple Scab and show the crop or reliability stop. Choose a known tomato preset. Compare demo weather and rain, open the explanation panels and download the PDF. |
| Field Zone Map | Switch plot presets and explain what one sector represents. |
| Advisory & Safety | Open scan-linked guidance. Switch to reference browsing and enter a label rate in the calculator only if demonstrating arithmetic. |
| Ask CropShield | Ask why a scan was withheld. Ask for a relay override to demonstrate the refusal. |
| Voice Assistant | Try the English summary and playback controls if a voice backend is installed. Display the transcript. Hindi microphone recognition is experimental. |
| Research & Benchmarks | Show the PlantVillage to PlantDoc drop and the onion failure gallery. |

Start the app with `python -m streamlit run app/dashboard.py`. Keep the original bundled presets available for an offline demo. Preset weather is sample data. A real upload starts with unknown weather and the exploratory single-site adapter off.

## Measurements to quote

- Base ONNX raw accuracy on controlled PlantVillage photos was 99.82% across 2,224 images. The prior PyTorch run used a separate 2,216-image split and reported 99.77%.
- On 879 matched PlantDoc images, raw exact accuracy was 28.67% for the base model and 35.38% for the field adapter. Full Config D achieved 12.97% gated exact accuracy across those photos.
- The saved full Config D audit accepted 59 of 64 same-site healthy seedlings and abstained on five. The onion audit blocked or withheld 12 of 15 examples. Three false healthy labels passed, with zero recorded pulses. On PlantDoc, the adapter increased gated missed-disease-as-healthy errors from 0 to 9 of 747 diseased photos.
- Explain that these are saved results for specific benchmark configurations. Independent diseased field samples, crop look-alikes, physical hardware tests and human voice validation remain necessary for broader claims.

See [RESULTS.md](../RESULTS.md) for the underlying evaluation artifacts.
