# Apparent skin color, estimator v2

The starting point is Thong, Joniak and Xiang, [Beyond Skin Tone](https://openaccess.thecvf.com/content/ICCV2023/html/Thong_Beyond_Skin_Tone_A_Multidimensional_Measure_of_Apparent_Skin_Color_ICCV_2023_paper.html), ICCV 2023. The [supplement, Figure S2](https://openaccess.thecvf.com/content/ICCV2023/supplemental/Thong_Beyond_Skin_Tone_ICCV_2023_supplemental.pdf) describes the extraction steps. The authors provide [reference code](https://github.com/SonyResearch/apparent_skincolor/blob/main/extract/predict.py).

The method estimates the color visible **in this image**. Camera color processing, illumination, makeup, pose and segmentation quality affect the measurement. Use comparable lighting and an sRGB input. No illuminant estimation, white balance or embedded ICC profile conversion is applied. Keep the estimator version and segmentation source with the result. Do not mix historical and v2 values in a single series without recalibration.

## Inputs

* The Python estimator accepts a uint8 RGB raster and one matching two-dimensional mask. Binary masks may use 0/1 or 0/255. In a CelebAMask-HQ label map, 1 denotes skin.
* The default `skin` profile uses dlib's chin, cheeks, forehead and nose polygons, labels 20 through 60 in steps of 10. Eyes are excluded. These polygons can include hair or other objects. The `apparent_skincolor_deeplab` feature uses class 1 from the 19-class DeepLab prediction. Each mask is attached to its own face crop. The longest segmentation side is capped at 512 pixels.
* For the legacy TorchServe skin handler, send base64-encoded image and mask files as JSON keys `image` and `mask`. Set `mask_schema` to `dlib81` for region labels. Recompute old colored DeepLab visualizations as label maps before passing them in.

## Method and changes

1. Smooth RGB with a Gaussian of sigma 1 pixel. Normalize by the smoothed mask weight. Outside pixels contribute zero, including along the boundary.
2. Convert to CIELAB. Compute hue with atan2(b*, a*) and unwrap around the circular mean. Reject chroma below 2. Remove angular outliers beyond the larger of 25 degrees and 3.5 scaled median absolute deviations around the sample median. There is no hardcoded target skin hue. Fewer than 32 remaining pixels yield `insufficient_data`.
3. Use a reproducible sample of at most 32,768 valid pixels. Cluster L* and unwrapped h* with K-Means, up to five groups. Initial centers use lightness quantiles and median hue. Ties use seeded K-Means++ with five starts. A flat patch needs only one group.
4. The paper uses histogram modes with Sturges bins. V2 uses per-group medians to reduce jumps when neighboring histogram peaks swap. Retain up to three groups with the highest representative lightness, then average using group size. Hue uses a circular mean and wrapped residuals.
5. Return `lum` (L*, 0–100), `hue` (degrees around the color circle), `lum_std`, `hue_std`, `skin_pixels`, `usable_pixels`, `sampled_pixels` and `clusters`. Standard deviations describe dispersion of retained group representatives. They do not quantify model confidence. Large spread or a small usable fraction warrants review. The local calculator and legacy handler can opt into `return_raw_values=True` for the original, unsmoothed a* and b* arrays. The public analysis API omits them.

The cutoffs and sampling budget are engineering defaults. This is an adaptation of the paper. The original authors' numbers require their reference implementation. ITA is a separate measurement using the median pixel angle on the dlib nose region with signed b*. It skips zero denominators.

## Regression checks

The repository contains one paired 1024×1024 fixture. Holding the mask fixed, re-encoding the original PNG as JPEG at quality 95, 90, 80 and 70 changed L* by at most 0.44 and h* by at most 1.06 degrees in a local Python 3.11 run. This fixture was used during development. These figures only describe this regression case. They do not establish accuracy across cameras, faces or lighting. The test also checks invariance to the background of a synthetic constant patch, the hue wraparound, flat masks, signed Lab and empty regions.

Run `uv run --locked python -m pytest tests/core/test_skin.py` to reproduce the tests.
