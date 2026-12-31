# Changelog

Notable Scalerack changes.

## 0.4.0 - 31.12.2026

* Added AMD FSR 1 (`fsr`): EASU edge-adaptive upscaling plus RCAS sharpening
* Added pixelated image abstraction (`pixelated_image_abstraction`): downscaling into reduced-palette pixel art
* Fixed near-black `uint8` images being brightened and `float` `[0, 255]` images coming back as `[0, 1]`
* Fixed `superxbr` differing from the reference due to double precision
* Fixed `depixelize` T-junctions detaching during curve optimization
* Fixed self-intersecting `depixelize` cell outlines
* `depixelize` now rejects non-integer `iterations` and `supersample` with a `ValueError`
* `xbrz` now rejects non-numeric factors with an `InvalidFactorError`
* `content_adaptive_downscale` now rejects invalid tuning options and raises `InvalidFactorError` on upscaling
* Fixed `float` `[0, 1]` images with slight overshoot being read as `[0, 255]`
* `channel_median` and `vector_median` now raise `InvalidFactorError` on upscaling

## 0.3.1 - 11.07.2026

* Better API, all resamplers now support any input.

## 0.3.0 - 11.07.2026

* Added median filters.

## 0.2.0 - 10.07.2026

- Added the hqx family (hq2x, hq3x, hq4x).
- Added xBRZ (factors 2-6).
- Added Super xBR.
- Added changelog.
- Changed license to MPL-2.0

## 0.1.2 - 08.07.2026

- Added depixelize.
- Improved preview generation.

## 0.1.1 - 04.07.2026

- Added preview images and README gallery.
- Added content-adaptive downscaling.

## 0.1.0 - 04.07.2026

- Initial PyPI-ready release.
- Added the Python API, CLI, resamplers, and pixel-art scalers.
