# CorrSurf

Feature tracking by image correlation: surface displacement and velocity of rock glaciers, landslides and other mass movements from two rasters.

CorrSurf measures surface displacement by area-based image matching between two co-registered rasters, an earlier and a later image. You draw an area of interest, test the settings on single points and run a regular grid. The filters update live, and the results export to GIS formats. CorrSurf comes as a **QGIS plugin** (recommended) and as a standalone desktop app with a command-line tool. Both share the same engine.

Created by Sebastián Vivero. DOI: [10.5281/zenodo.24318228](https://doi.org/10.5281/zenodo.24318228) (all versions). Source code and issue tracker: [github.com/SebastianVivero/corrsurf](https://github.com/SebastianVivero/corrsurf).

It follows the image-correlation workflow described for CIAS (Kääb & Vollmer, 2000; Heid & Kääb, 2012). It is an independent implementation written from the published methods. It does not contain or derive from CIAS code and is not affiliated with it.

![Demo result](docs/demo_result.png)

## Features

- **Three matching methods**
  - **NCC**: normalized cross-correlation in image space. This is the classic method.
  - **OC**: orientation correlation. It cross-correlates unit gradient-direction images, so it is robust to illumination, shadow and contrast changes (Fitch et al., 2002; Heid & Kääb, 2012).
  - **PC**: phase correlation. It uses an apodized window with a Gaussian-weighted cross-power spectrum (Kuglin & Hines, 1975).
- **Sub-pixel peak fitting**: parabolic, Gaussian or a 2-D quadratic surface.
- **Quality measures for every point**: correlation peak, peak ratio (highest / second-highest peak), and a flag when the peak lies on the border of the search window.
- **Live filters, no re-matching needed**: minimum peak, minimum peak ratio, minimum and maximum displacement, an azimuth range, and the normalized median test (Westerweel & Scarano, 2005).
- **Point inspector**: click anywhere to see the reference block, the search window and the correlation surface for the current settings. Use it to tune the window sizes before running the grid.
- **Blink comparator**: flips between the two images.
- **Velocity**: given the image dates, it computes velocity in m/yr. Dates are read from file names such as Sentinel-2 or Landsat product names, or `..._2020-08-15.tif`.
- **Different pixel grids**: image 2 is resampled automatically (cubic) onto the grid of image 1. This needs rasterio or GDAL; the QGIS plugin uses the GDAL that comes with QGIS.
- **Outputs**: CSV, GeoJSON points and vectors, a multi-band GeoTIFF on the point grid, and JSON metadata. Settings are saved as JSON so runs can be repeated from the command line.
- **Speed and large images**: images are read tile by tile. The tiles are matched by several CPU processes in parallel (all cores but two by default), or optionally on an NVIDIA GPU with CuPy.

## QGIS plugin: CorrSurf

The same engine is also available as the QGIS plugin **CorrSurf** (QGIS 3.28+ and QGIS 4). It has a dock panel, draws the area of interest and the stable ground on the map, includes the point inspector, the co-registration and back-matching, runs in the background, and adds styled result layers.

**Install from the QGIS plugin repository (recommended).** In QGIS, open **Plugins > Manage and Install Plugins**, search for **CorrSurf** and click **Install Plugin**. The plugin page is [plugins.qgis.org/plugins/corrsurf](https://plugins.qgis.org/plugins/corrsurf/); version 1.0.3 is the current stable release.

**Install from a ZIP file.** Download `corrsurf-qgis-plugin-1.0.3.zip` from [Zenodo](https://doi.org/10.5281/zenodo.25390935), or build the zip from this repository:

```bash
python tools/build_qgis_plugin.py          # -> dist/corrsurf.zip
```

Then install it in QGIS with **Plugins > Manage and Install Plugins > Install from ZIP**. See `qgis_plugin/corrsurf/README.md` for details.

## Installation

The easiest way is with conda, on Windows, macOS or Linux:

```bash
conda env create -f environment.yml
conda activate corrsurf
```

Or with pip (Python 3.10 or newer):

```bash
pip install -r requirements.txt
pip install opencv-python-headless   # optional, about 2x faster NCC
```

If you install OpenCV, use `opencv-python-headless` and not `opencv-python`. The regular build bundles its own Qt, which can conflict with PySide6.

## Quick start

```bash
python tools/make_demo_data.py demo_data      # synthetic glacier pair with known motion
python corrsurf_gui.py demo_data/demo_glacier_20200801.tif demo_data/demo_glacier_20210804.tif
```

The steps in the window:

1. **Images tab.** Load image 1 (earlier) and image 2 (later). Pick a band and check the dates.
2. Click **Draw polygon** or **Draw rectangle** on the map toolbar to limit the area. Without an area, the whole image is processed.
3. **Matching tab.** Set the method, reference block, search window and grid spacing. The info text shows the largest detectable displacement in px, m and m/yr.
4. Switch on **Inspect point** and click on the moving surface and on stable ground. A good match has one sharp, isolated peak.
5. Click **Run matching** (F5).
6. **Filters tab.** Tighten the thresholds while you watch the map. Show the rejected points in the **Display** tab.
7. Click **Export results...** (Ctrl+E). Use **File > Save settings** to keep the configuration.

Batch run from saved settings:

```bash
python -m corrsurf.cli settings.json results/run1 [--image1 other1.tif --image2 other2.tif] [--workers N] [--compute gpu]
```

## Co-registration and back-matching

The engine and the QGIS plugin also support two extra steps; the standalone window doesn't have controls for them yet.

- **Co-registration from stable ground.** Features on stable ground are matched and a *shift*, *Helmert* (shift, scale and rotation) or *affine* transformation from image 1 to image 2 is fitted by least squares. Outliers are rejected automatically (k × RMS) or by hand. The report follows the CIAS log: scale, rotation, shift, residual mean(abs) and RMS, and a per-point residual table. The points come from a grid inside stable-area polygons (`coreg_aoi`) or from a list of X Y points (`coreg_points`; see `corrsurf.coreg.read_xy_file`). When measuring, each search window is shifted by the predicted misregistration, and each found position is mapped back with the inverse transformation.
- **Back-matching.** Each point is matched again from image 2 back to image 1. The round-trip error is stored as `back_error_px`, and points exceeding `back_tolerance` are flagged `back-matching mismatch` (flag 8).

Both work from the command line through the settings file. With `coreg_enabled: true` and an empty `coreg_transform`, `python -m corrsurf.cli` computes the co-registration first and prints the report. `tools/make_demo_data.py` also writes `demo_glacier_20210804_misregistered.tif`, which is image 2 misregistered by a known Helmert transformation, for trying this out.

## Choosing parameters

| Parameter | Guidance |
|---|---|
| Reference block | Must contain distinctive texture. Use 15–25 px for sharp, high-resolution images and 31–64 px for satellite imagery. Larger blocks are more robust but give smoother results. |
| Search window | Equal to the block plus 2 × the largest expected displacement, plus a margin. If many points are flagged *peak on search border*, the window is too small. |
| Grid spacing | About half the block size gives nearly independent measurements. Smaller spacing only interpolates. |
| Sub-pixel | *Gaussian* is fast and robust. *Bi-cubic intensity interpolation* (`subpixel: "intensity"`, factor `upsample`, default 10) re-correlates resampled image chips (Debella-Gilo & Kääb 2011). It was the most accurate approach in that study on real mass-movement images, but it is slower. It is available for NCC and OC. |
| Method | OC or high-pass + NCC when lighting, shadows or snow differ between the dates. Plain NCC for similar acquisitions. PC is fast for small displacements; keep the shift under about ¼ of the window. |
| Min. peak | Values are not comparable between methods. Starting points: NCC 0.6, OC 0.15, PC 0.3. Check them with the inspector. |
| Peak ratio | 1.2–1.5 removes ambiguous matches with competing peaks. |
| Median test | Threshold 2–3 with a 3 × 3 window is standard. Use 5 × 5 for noisy fields. |
| Min. displacement | Hides points that move less than the threshold, e.g. stable ground or movement below the noise level (measure it on stable ground, see below). It is applied after the median test, so slow points still count as neighbours there. Off (0) by default. |
| Azimuth range | Keeps only vectors that point in the expected direction of movement, e.g. downslope. Azimuth is in degrees clockwise from grid north; a range such as 300° to 60° passes through north. Like the minimum displacement it is applied after the median test; combine the two so that stable ground, whose direction is random, is removed as *displacement too small* first. Off by default. |

Always check **stable ground**. The displacements there should scatter around zero. A systematic offset means the images are not perfectly co-registered.

## Outputs

| File | Content |
|---|---|
| `prefix.csv` | One row per processed point (valid and rejected) |
| `prefix_points.geojson` | Valid points with all attributes, in the CRS of image 1 |
| `prefix_vectors.geojson` | Valid displacement vectors as lines from start to end position |
| `prefix_grid.tif` | 9 bands on the point grid: east, north, displacement, velocity_per_year, azimuth_deg, peak, peak_ratio, flag, back_error_px |
| `prefix_metadata.json` | Settings, dates, CRS, flag counts, run time |

The columns are:

- `x`, `y`: map position of the point in image 1.
- `row`, `col`: pixel position of the point in image 1.
- `dx_px`, `dy_px`: displacement in pixels (columns to the right, rows downwards).
- `east`, `north`: displacement in map units (metres for UTM).
- `displacement`: length of the displacement vector.
- `velocity_per_year`: displacement divided by the time between the images (empty without dates).
- `azimuth_deg`: flow direction, clockwise from grid north.
- `peak`, `peak_ratio`: the correlation quality measures.
- `back_error_px`: round-trip error of the back-matching check (empty if it was not run).
- `flag`, `flag_name`: the point's status.

The flags are:

| Code | Meaning |
|---|---|
| 0 | valid |
| 1 | no data or image border |
| 2 | no texture |
| 3 | peak on search border |
| 4 | low correlation |
| 5 | low peak ratio |
| 6 | displacement too large |
| 7 | neighbourhood outlier |
| 8 | back-matching mismatch |
| 9 | displacement too small |
| 10 | azimuth outside range |

## Speed: CPU cores and GPU

| Setting | Values |
|---|---|
| `workers` | Number of CPU processes. `0` (auto) = all logical cores but two; `1` = one core in the main process. |
| `compute` | `"cpu"` or `"gpu"` (NVIDIA CUDA through CuPy). |

The GUI has the same settings in the Matching tab, and the command line has `--workers N` and `--compute gpu`. All paths give the same results up to rounding (about 1/10 000 px). Each run lists the path it used in the summary under "Computed with".

- **CPU processes.** Separate worker processes are used instead of threads, because most of the per-point work is Python code, which uses one core per process.
  - The processes start with the first run of 1000 points or more, which takes a few seconds. They are then reused.
  - Each process needs about 150 to 200 MB of RAM.
  - If they can't be started, matching falls back to one core and says why.
- **GPU.** All points of a tile are matched at once with batched FFTs, including the sub-pixel fit, intensity interpolation and back-matching. If CuPy is missing or the GPU fails, the CPU is used automatically.
  - Install CuPy into the same Python, and pin NumPy so pip can't replace it:
    - NumPy 2.x: `python -m pip install "cupy-cuda12x[ctk]" "numpy==<installed version>"`. This includes the CUDA libraries.
    - NumPy 1.x: `python -m pip install "cupy-cuda12x<14" "nvidia-cuda-nvrtc-cu12==12.6.*" "nvidia-cuda-runtime-cu12==12.6.*" "nvidia-cufft-cu12" "nvidia-cublas-cu12" "numpy==<installed version>"`. This is CuPy 13 plus the CUDA 12 libraries as pip packages, or use a CUDA Toolkit 12.x instead of the `nvidia-...` packages. This case covers QGIS 3.40, which ships NumPy 1.26.4 and whose GDAL needs NumPy 1.x. On Windows, CorrSurf finds the pip libraries and a CUDA 12 Toolkit itself, even when `CUDA_PATH` points to CUDA 13. `gpu.install_command()` prints the right command.
  - `python -m corrsurf.gpu` checks the GPU. It compares the results with the CPU and prints the speed of both.
  - The first GPU run compiles CUDA kernels, which can take a minute. CuPy caches them for later runs.

## Notes and limitations

- **Co-registered, orthorectified images.** The images must already be co-registered and orthorectified. CorrSurf measures relative shifts and does no orthorectification.
- **North-up images in a metric CRS.** The display assumes north-up images, and the units in the output assume a metric CRS such as UTM.
- **Translation only.** Matching only models a shift of each block, not rotation or scaling. Strong deformation within a block lowers the correlation.
- **Raster libraries.** Rasters are read with rasterio or GDAL, whichever is installed. If neither is available, a basic `tifffile` reader is used, and the images must then already share one pixel grid.
- **SciPy and OpenCV are optional.** NumPy fallbacks give the same results, only slower.

## Tests

```bash
python tests/test_corrsurf.py      # or: pytest tests
```

The tests check sub-pixel accuracy on known shifts and the full pipeline on the synthetic glacier. On that glacier, OC and PC reach about 0.2 px RMSE on moving ice and 0.05 px on stable ground.

## References

- Fitch, A. J., Kadyrov, A., Christmas, W. J., & Kittler, J. (2002). Orientation correlation. *Proc. British Machine Vision Conference*, 133–142.
- Heid, T., & Kääb, A. (2012). Evaluation of existing image matching methods for deriving glacier surface displacements globally from optical satellite imagery. *Remote Sensing of Environment*, 118, 339–355.
- Kääb, A., & Vollmer, M. (2000). Surface geometry, thickness changes and flow fields on creeping mountain permafrost: automatic extraction by digital image analysis. *Permafrost and Periglacial Processes*, 11(4), 315–326.
- Debella-Gilo, M., & Kääb, A. (2011). Sub-pixel precision image matching for measuring surface displacements on mass movements using normalized cross-correlation. *Remote Sensing of Environment*, 115(1), 130–142.
- Keys, R. G. (1981). Cubic convolution interpolation for digital image processing. *IEEE Transactions on Acoustics, Speech, and Signal Processing*, 29, 1153–1160.
- Kuglin, C. D., & Hines, D. C. (1975). The phase correlation image alignment method. *Proc. IEEE Int. Conf. on Cybernetics and Society*, 163–165.
- Westerweel, J., & Scarano, F. (2005). Universal outlier detection for PIV data. *Experiments in Fluids*, 39(6), 1096–1100.

## How to cite

If you use CorrSurf in your work, please cite the software (the metadata is in `CITATION.cff`):

> Vivero, S. (2026). *CorrSurf: feature tracking by image correlation for surface displacement and velocity* (Version 1.0.3) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25390935

This DOI is for version 1.0.3. To cite all versions (it always resolves to the latest one), use https://doi.org/10.5281/zenodo.24318228

Please also cite the methods you used (see References).

## License

Copyright (C) 2026 Sebastián Vivero.

CorrSurf is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version. It is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See `LICENSE.txt` for the full text.
