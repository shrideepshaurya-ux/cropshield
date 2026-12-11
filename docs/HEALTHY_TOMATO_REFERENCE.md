# Experimental healthy tomato reference

In Diagnostics Lab, select **Compare against healthy tomato references** for a photo of a known tomato plant. After the existing photo and crop checks pass, the comparison shows whether the image resembles the field reference photos. It does not change diagnosis, treatment guidance, weather checks, PDF output or relay decisions.

The reference bank uses 127 user-confirmed healthy field photos with provisional tomato identifications. The exploratory threshold matched 12 of 13 previously reviewed close-up photos. Three demo presets informed the threshold. Independent healthy and diseased field validation is pending. The result is a similarity match, not measured field diagnostic accuracy.

The comparison uses the current ResNet-18 model's existing pre-pooling feature map, on the original image. The reference bank is tied to that model's checksum. A different or missing model leaves the comparison unavailable.
