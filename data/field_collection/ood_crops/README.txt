Out-of-Distribution (OOD) Non-Target Crop Drop Zone
==================================================

Drop images of crops outside CropShield's 14 trained Tomato/Grape classes here—for example:
  - Onion leaves
  - Chili / Capsicum / Brinjal / Weed leaves
  - Non-leaf farm ground / hand / soil photos

Organize by subfolder name (optional), e.g.:
  data/field_collection/ood_crops/onion/onion_01.jpeg
  data/field_collection/ood_crops/chili/chili_01.jpeg

Why this helps CropShield:
Because CropShield already enforces calibrated Entropy + Free-Energy OOD abstention,
real-world onion/chili photos let us verify and tune the exact False-Acceptance Rate
on crops outside Tomato & Grape (never blindly spraying unknown crops).
