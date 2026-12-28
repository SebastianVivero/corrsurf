# CorrSurf for QGIS

Feature tracking by image correlation: surface displacement and velocity of rock glaciers, landslides and other mass movements from two rasters.

CorrSurf matches a regular grid of points between two co-registered rasters (an earlier and a later image) using normalized cross-correlation, orientation correlation or phase correlation with sub-pixel precision (peak fitting on the correlation surface, or bi-cubic interpolation of the image intensities prior to matching after Debella-Gilo and Kääb 2011). A point inspector shows the reference block, the search window and the correlation surface for any clicked point, so window sizes can be tuned before a run. Matching runs in the background; results are added as velocity arrows coloured by magnitude, rejected points and a velocity raster, and quality filters (correlation peak, peak ratio, minimum and maximum displacement, azimuth range, normalized median test) update the layers live. Optional co-registration from stable ground (shift, Helmert or affine transformation with a residual report) removes misregistration, and a back-matching check rejects inconsistent matches. Large grids are matched on all CPU cores in parallel, or optionally on an NVIDIA GPU. Results export to CSV, GeoJSON and GeoTIFF. Only NumPy and GDAL (shipped with QGIS) are required; SciPy and OpenCV are used for speed when installed. Independent implementation in Python of the published methods with extra features (e.g., Kääb and Vollmer 2000; Debella-Gilo and Kääb 2011; Heid and Kääb 2012).

Created by Sebastián Vivero. Source code and issue tracker: [github.com/SebastianVivero/corrsurf](https://github.com/SebastianVivero/corrsurf).

## Install

From the QGIS plugin repository (recommended):

1. In QGIS, open **Plugins > Manage and Install Plugins...**, search for **CorrSurf** and click **Install Plugin** ([plugin page](https://plugins.qgis.org/plugins/corrsurf/)).
2. Open CorrSurf with its toolbar button or **Raster > CorrSurf**. The panel docks on the right.

From a ZIP file:

1. In QGIS, open **Plugins > Manage and Install Plugins... > Install from ZIP**.
2. Choose `corrsurf.zip` (or `corrsurf-qgis-plugin-1.0.3.zip` from [Zenodo](https://doi.org/10.5281/zenodo.25390935)) and click **Install Plugin**.

It works on QGIS 3.28 and later, and on QGIS 4. It needs only NumPy and GDAL, which come with QGIS. If SciPy or OpenCV is installed, it uses them to run faster.

## Workflow

1. **Input**
   - Pick the earlier raster as *Image 1* and the later one as *Image 2*, from layers already loaded in QGIS.
   - Dates are read from layer or file names when possible, such as Sentinel-2 or Landsat product names. Tick *Use dates* to get velocities in m/yr.
   - If image 2 is on a different pixel grid, it is resampled automatically (cubic) onto the grid of image 1.
2. **Area of interest.** Choose one of:
   - the whole image;
   - a polygon drawn on the map (left click adds vertices, right click or Enter closes, Backspace undoes, Esc cancels);
   - a rectangle;
   - the features of a polygon layer, all or only the selected ones.
3. **Co-registration** (optional, *Co-registration* tab). This works like CIAS's "with co-registration" option.
   - **Stable ground.** Choose one source:
     - a stable area drawn on the map;
     - a polygon layer, with all features or only the selected ones;
     - a point layer;
     - an ASCII **XY file**. Only the first two columns (X Y, in the CRS of image 1) are read; other columns and header lines are ignored.
   - **Matching on stable ground** has its own method, block and search window. The search window must be at least the block size plus twice the expected misregistration.
   - **Model.** Choose *shift* (2 parameters), *Helmert* (shift, scale and rotation: 4 parameters) or *affine* (6 parameters).
   - **Compute co-registration** reports the scale, rotation and shift from the start system to the end system, the residual mean(abs) and RMS in x, y and xy, and a per-point residual table.
   - **Outliers.** They are removed automatically when their residual exceeds k × RMS or a maximum residual. You can also untick points in the table; the transformation is re-fitted immediately.
   - **Map layers.** The stable points and their residual vectors are added to the map, so you can spot systematic patterns.
   - **Save report** writes the residual report as a text file and the point table as CSV.
   - With **Apply co-registration** ticked, the search window of every point is shifted by the predicted misregistration. Each position found in image 2 is then mapped back into the start system with the inverse transformation, so the results contain only real surface motion. Image 2 is not resampled.
4. **Matching.** Choose the method (NCC, orientation correlation or phase correlation), the reference block, the search window, the grid spacing and the sub-pixel method.
   - **Sub-pixel methods.** *Parabolic*, *Gaussian* and *2-D quadratic* fit a curve or surface to the correlation values around the peak. *Bi-cubic intensity interpolation* follows Debella-Gilo and Kääb (2011) and CIAS's second iteration:
     - The point is first matched at pixel level.
     - The reference block and a ±1-pixel search area are resampled with bi-cubic convolution (Keys 1981) by the **interpolation factor** k and correlated again. This gives a precision of 1/k pixel. CIAS uses about k = 10; the paper found little gain beyond k = 16.
     - It works with NCC and orientation correlation. For phase correlation a Gaussian fit is used instead.
     - It is slower, roughly 5 to 20 times the pixel-level matching for k = 8 to 16.
     - The correlation peak and peak ratio shown and filtered on are those of the pixel-level match, so thresholds mean the same for every sub-pixel method.
   - **Back-matching check.** Each point is matched again from the position it was found at in image 2 back to image 1. Points whose round trip misses the start by more than *Max. back-match error* (Filters tab, live) are rejected as `back-matching mismatch`. This removes most false matches but doubles the matching time. Near the image border the reverse match cannot always be computed; those points are not rejected.
   - **Compute on** and **CPU processes** set where the grid is matched; see *Speed* below.
5. **Inspect point.** Click on the map to test the settings on one point. The panel shows the reference block, the search window with the matched position, and the correlation surface. A good match has one sharp peak.
6. **Run matching.** It runs in the background; the QGIS task manager shows progress and can cancel it. The results appear as a new layer group:
   - `vectors`: arrows coloured by velocity, with all attributes (east, north, displacement, velocity, azimuth, peak, peak ratio, back-matching error). The arrows are exaggerated by the factor shown in the layer name.
   - `rejected points`: rejected grid points with the reason in `flag_name`. Hidden by default.
   - a velocity (or displacement) raster on the point grid.
7. **Filters and display.** The minimum peak, peak ratio, minimum and maximum displacement, azimuth range, median test, colour ramp and arrow scale all update the layers immediately.
8. **Export.** Writes CSV, GeoJSON points, true-length GeoJSON vectors, a multi-band GeoTIFF grid and a metadata JSON. **Save settings** stores a JSON file that the standalone command line tool can also run.

Errors and run details go to **View > Panels > Log Messages**, in the *CorrSurf* tab.

## Speed: CPU cores and GPU

The grid is cut into tiles, and the tiles are matched in parallel. All methods and options give the same results on every path (up to rounding, about 1/10 000 px).

- **CPU processes** (Matching tab). *auto* uses all logical cores but two, which stay free for QGIS and the system. On a 20-core / 28-thread CPU, *auto* means 26 processes.
  - Separate processes are used, not threads, because most of the per-point work is Python code, which runs on one core at a time inside one process.
  - The processes start with the first run of 1000 points or more, which takes a few seconds. They then stay ready until QGIS closes or the plugin is unloaded.
  - **Cancel** stops them at once, so no work keeps running in the background. The next run starts them again.
  - Smaller runs and the point inspector use one core.
  - Each process uses about 150 to 200 MB of RAM, so 26 processes need about 5 GB. Images are read tile by tile, so large rasters don't need much memory.
- **GPU** (*Compute on: GPU (NVIDIA CUDA)*). All points of a tile are matched at once with batched FFTs on the graphics card. This includes the sub-pixel fit, bi-cubic intensity interpolation and back-matching.
  - It needs an NVIDIA card and the **CuPy** package in the Python of QGIS. AMD and Intel GPUs are not supported.
  - If CuPy is missing, or the GPU fails (for example, it runs out of memory), the CPU is used automatically. The message bar and the log say so.
  - **Test GPU** matches a synthetic image on the GPU and on one CPU core with the current settings. It shows the speed of both, whether the results agree, and which is likely faster for these settings. A fast many-core CPU can beat a small GPU for small windows; large windows and intensity interpolation profit most from the GPU.
  - The first GPU use compiles GPU code, which can take a minute. CuPy caches it on disk, so later runs start quickly.

### Installing CuPy (Windows)

QGIS 3.40 ships **NumPy 1.26.4**, and its GDAL is built for NumPy 1.x. Never let pip replace that NumPy: with NumPy 2, GDAL's NumPy support stops working, and QGIS raster tools fail with *"A module that was compiled using NumPy 1.x cannot be run in NumPy 2"*. CuPy 14 needs NumPy 2, so QGIS 3.40 needs **CuPy 13**. CuPy 13 in turn needs the **CUDA 12** libraries; CUDA 13 doesn't work with it.

1. Close QGIS.
2. Open the **OSGeo4W Shell** from the QGIS folder in the Start menu, right-clicking it and choosing *Run as administrator*.
3. Run this (one line):

   ```
   python -m pip install "cupy-cuda12x<14" "nvidia-cuda-nvrtc-cu12==12.6.*" "nvidia-cuda-runtime-cu12==12.6.*" "nvidia-cufft-cu12" "nvidia-cublas-cu12" "numpy==1.26.4"
   ```

   - This installs CuPy 13 and the CUDA 12 libraries it needs as pip packages. You don't need the CUDA Toolkit; CorrSurf finds the libraries itself.
   - The `numpy==` part keeps pip from touching the NumPy of QGIS.
4. Start QGIS, choose *Compute on: GPU* and click **Test GPU**. The first run compiles GPU code, which takes a minute.

Instead of the four `nvidia-...` packages, you can install a **CUDA Toolkit 12.x** from developer.nvidia.com/cuda-toolkit-archive. It can be installed next to CUDA 13, and CorrSurf uses the 12.x one even if `CUDA_PATH` points to 13.

When CuPy is missing, the CorrSurf panel shows the exact command for your QGIS. If your QGIS already ships NumPy 2.x, that command is `python -m pip install "cupy-cuda12x[ctk]" "numpy==<your version>"`.

If **Test GPU** reports that `nvrtc64_120_0.dll` can't be loaded, the CUDA 12 libraries are missing. Usually only CUDA 13 is installed. Run the command above, or install a CUDA Toolkit 12.x.

### If QGIS reports "compiled using NumPy 1.x cannot be run in NumPy 2"

This means pip has replaced the NumPy of QGIS, for example during a CuPy 14 install. CorrSurf detects this and shows the fix in the message bar and the log. To repair QGIS:

1. Close QGIS.
2. Open the OSGeo4W Shell as administrator and run:

   ```
   python -m pip uninstall -y cupy-cuda12x
   python -m pip install --force-reinstall --no-deps "numpy==1.26.4"
   python -c "import numpy; from osgeo import gdal_array; print(numpy.__version__, numpy.__file__)"
   ```

3. The last line must print `1.26.4` and a path inside the QGIS folder. If the path is in `AppData\Roaming\Python`, there is another NumPy in your user folder. Remove it with `python -m pip uninstall numpy` in a normal, non-administrator shell, then check again.

## Notes

- The images must be orthorectified and co-registered, preferably in a metric CRS such as UTM.
- Check stable ground. The displacements there should be close to zero. If they aren't, use the co-registration.
- The co-registration shift is reported at the centroid of the stable points, not at the coordinate origin. The rotation is counter-clockwise positive.
- Only file-based rasters (the GDAL provider) are supported. WMS or XYZ layers are not.
- The memory layers are temporary. Use **Export**, or *Export > Save Features As* in QGIS, to keep the results.

## References

- Debella-Gilo, M., & Kääb, A. (2011). Sub-pixel precision image matching for measuring surface displacements on mass movements using normalized cross-correlation. *Remote Sensing of Environment*, 115(1), 130–142.
- Heid, T., & Kääb, A. (2012). Evaluation of existing image matching methods for deriving glacier surface displacements globally from optical satellite imagery. *Remote Sensing of Environment*, 118, 339–355.
- Kääb, A., & Vollmer, M. (2000). Surface geometry, thickness changes and flow fields on creeping mountain permafrost: automatic extraction by digital image analysis. *Permafrost and Periglacial Processes*, 11(4), 315–326.

## How to cite

If you use CorrSurf in your work, please cite the software (the metadata is in `CITATION.cff`):

> Vivero, S. (2026). *CorrSurf: feature tracking by image correlation for surface displacement and velocity* (Version 1.0.3) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25390935

This DOI is for version 1.0.3. To cite all versions (it always resolves to the latest one), use https://doi.org/10.5281/zenodo.24318228

Please also cite the methods you used (see References).

## License

Copyright (C) 2026 Sebastián Vivero.

CorrSurf is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version. It is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See `LICENSE` for the full text.
