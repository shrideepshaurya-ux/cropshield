# Experimental healthy tomato reference

In Diagnostics Lab, select **Compare against healthy tomato references** for a photo of a known tomato plant. After the existing photo and crop checks pass, the comparison shows whether the image resembles the field reference photos. It does not change diagnosis, treatment guidance, weather checks, PDF output or relay decisions.

The reference bank uses 127 user-confirmed healthy field photos with provisional tomato identifications. The exploratory threshold matched 12 of 13 previously reviewed close-up photos. Three demo presets informed the threshold. Independent healthy and diseased field validation is pending. The result is a similarity match, not measured field diagnostic accuracy.

The comparison uses the current ResNet-18 model's existing pre-pooling feature map, on the original image. The reference bank is tied to that model's checksum. A different or missing model leaves the comparison unavailable.

## Repeat-photo outcome

If a scan is otherwise routed to expert review, a crop-gate score of at least 90% for tomato, a healthy tomato class ranked first by the field adapter with at least 50% probability, and a positive reference match can route it to **Delay and reassess**. The dedicated out-of-distribution sink must stay inactive. The app requests a fresh close-up, withholds a diagnosis and treatment advice, and keeps the relay off. Other cases continue through the original decision policy.

## Known healthy demo photo

The exact, owner-labeled healthy demo image can show **No spray / monitor** after the existing tomato recheck conditions pass. The classifier score and abstention remain visible. The relay stays off. The demo label applies only to the unchanged original file.
