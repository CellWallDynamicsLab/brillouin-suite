# Brillouin Suite

Brillouin Suite is a graphical Python application for region-of-interest (ROI) analysis of Brillouin microscopy maps. It reads the Brillouin frequency shift and linewidth maps exported from BMicro as CSV files, together with a matching bright-field image. For every regional value, it records which acquired pixels were selected, how they were screened, and how the map was oriented and registered. Optional spectral quality control (QC) inspects the spectrum behind each selected pixel in the matching HDF5 acquisition file.

Version 1.4.4. Free software released under the GNU General Public License, version 3 or later (GPL-3.0-or-later). Developed in the Cell Wall Dynamics Lab, Umeå Plant Science Centre, Umeå University, Sweden.

## Citation

If you use Brillouin Suite, please cite the paper and the software:

- Sabooni N, Marcianò D, Künnemann J, Ordyniak K, Maharjan M, Kim S and Bacete L. From Brillouin maps to traceable regional measurements: an open tool for region-of-interest analysis. *Journal of Microscopy* (submitted).
- Brillouin Suite: https://doi.org/10.5281/zenodo.18461598

Source code and releases: https://github.com/CellWallDynamicsLab/brillouin-suite. Changes between versions are listed in `CHANGELOG.md`.

## Installation

Brillouin Suite is a single script, `brillouin_suite.py`. It needs Python 3 with Tkinter, which is included in the python.org installers for Windows and macOS. Brillouin Suite was developed and used with Python 3.13 on Windows.

```
python -m pip install numpy pandas matplotlib scipy statsmodels Pillow openpyxl h5py
```

`h5py` is needed to inspect pixels in HDF5 files and for spectral QC, `statsmodels` for the factorial model in the Stats Report, and `openpyxl` for the Excel workbooks. To display calibrated spectra and fits, or to run spectral QC, also install BMicro's `bmlab` package (`python -m pip install bmlab`). Without `bmlab`, ROI selection and CSV-based descriptive export still work.

## Starting the program

```
python brillouin_suite.py
python brillouin_suite.py --folder "C:\path\to\data"
python brillouin_suite.py --help
```

Without arguments, a launcher opens in which you select a folder (or individual CSV and image files), the normalisation and the session settings. `--folder` skips the folder selection; `--help` lists all command-line options. From the command line, the default orientation is one quarter-turn (`--rotate 1`) without left-right reflection, shift normalisation uses a water reference unless `--shift-normalization none` is given, linewidth is not normalised, and the numerical outlier filter is applied to each ROI (`--outlier-scope roi`).

## Input files

| File | Status | Name |
|---|---|---|
| Shift map (CSV, GHz) | Required | `<title>_BMrep0_brillouin_shift_f.csv`, or any CSV whose name contains `brillouin_shift` |
| Bright-field image | Required | `<title>_FLrep0_channelbrightfield_BMrep0.png`, `<title>_FLrep0_channelbrightfield.png` or `<title>_FLrep0_channelbrightfield_aligned.png`; alternatively the shift CSV name followed by `_BF.png`, `_brightfield.png` or `_channelbrightfield.png`, or an image with the same name as the shift CSV (.png, .jpg, .tif) |
| Linewidth map (CSV, GHz) | Optional | The shift CSV name with `brillouin_peak_fwhm` in place of `brillouin_shift` |
| Intensity map (CSV) | Optional, ROI drawing only | The shift CSV name with `brillouin_peak_intensity` in place of `brillouin_shift` |
| Acquisition (HDF5) | Optional, for spectra and spectral QC | `<title>.h5` or `<title>.hdf5` in the same folder or its parent folder, in a `RawData` subfolder of either, or in the folder above the parent |

Notes on file matching:

- A map is only loaded when a matching bright-field image is found.
- Files whose names contain `_ROI<number>`, `combined`, `summary`, `bni` or `water` are treated as outputs and skipped as inputs.
- A depth stack uses `_slice-N` before `.csv`. Each slice is analysed as a separate layer and shares the bright-field image of the stack.
- The HDF5 file is matched by exact title: the shift CSV name without the slice suffix, `_BMrepN…` and `_brillouin_shift…` must equal the HDF5 file name. Exports whose names carry an additional suffix (for example `_00`) are not matched to their acquisition, and spectral QC is then unavailable for that map. Give the files the same title before analysis.

## Workflow

1. **Orientation and registration.** Maps are rotated by one quarter-turn (`numpy.rot90`) by default, with optional left-right reflection. Optional landmark-based affine registration aligns the map with the bright-field image using nearest-neighbour sampling, so that every displayed pixel keeps the identity and value of its acquired pixel. Check the orientation and the overlay for each input; where alignment is uncertain, do not interpret pixel-level comparisons.
2. **ROIs.** Draw ROIs on the shift, linewidth, intensity or bright-field image (Brush, Pick, Polygon, Ellipse and Ring modes), and enter the ROI label, line, treatment, Sample ID and image ID. Pieces with the same label and specimen metadata form one ROI. Each acquired pixel counts once, even when it is enlarged on screen or covered by overlapping pieces. Pieces from different specimens or treatments are never pooled.
3. **Normalisation.** Shift and linewidth are normalised independently: none (values in GHz), water or buffer reference, or internal reference ROI. A water or buffer reference is drawn with the label `water` or `buffer` and the Water ROI button; an internal reference uses the label `internal_control`, `normalization_control` or `reference_roi`. Normalised values are (sample − reference) / reference, using the selected primary statistic (median or mean).
4. **Numerical filter.** An optional outlier filter (interquartile range, z-score, median absolute deviation or percentile) is applied to each ROI or to the whole map. It removes extreme values; it does not identify failed spectral fits.
5. **Spectral QC (optional).** In QC settings, set the fit thresholds, the minimum accepted coverage of each ROI, and, for reconstruction from the raw spectra, the optical setup, calibration temperature and fit windows. Spectrum [x] shows the raw spectrum, fits and map values of any pixel; Auto QC classifies the selected pixels of each ROI as accepted, review, rejected or unchecked, separately for shift and linewidth. Manual decisions are saved with a reason and a UTC timestamp. A saved BMicro evaluation is preferred. Without it, the suite reconstructs a diagnostic fit from the raw HDF5 data with `bmlab`; this fit does not replace the map values, and a difference from the CSV value is recorded as an advisory alert. The default thresholds are review triggers, not universal acceptance criteria: confirm them with representative spectra for each sample type.
6. **Export.** Choose QC-controlled analysis or CSV-only descriptive export. In QC-controlled analysis, pixels that were not accepted are removed before the outlier limits are calculated. The unfiltered pixel export keeps all selected values with their QC status.
7. **Statistics (optional).** The Stats Report asks for the independently assigned experimental unit (for example plant, animal or dish) and whether Sample ID or each map identifies it. Values are reduced in the order selected pixels → ROI → pieces within a map → maps within a unit → one value per unit, region and stratum. P values and inferential plots are withheld when the unit is not confirmed, a Sample ID is missing, normalisation modes are mixed, an ROI does not pass spectral QC, or spectral QC rests only on reconstructed fits without confirmed CSV provenance. The analysis status file records the reason. Pixels, ROI pieces and repeated maps of one specimen never count as independent replicates.

## Outputs

| Output | Content |
|---|---|
| `*_rois.json` | ROI sidecar: ROI outlines, orientation, registration landmarks, filter, normalisation and QC settings, and pixel decisions; reloading it restores the session |
| `*_ROI_manifest.json` | Pixel tables belonging to the current ROIs of each map |
| Per-ROI pixel CSVs | One row per acquired pixel, with its position in the original CSV (`source_csv_row`, `source_csv_col`, counted from 0), values and QC status; filtered and unfiltered versions |
| Shift and linewidth overlay PNGs | Selected pixels of each ROI on the map and the bright-field image |
| `*_spectral_qc_pixels.csv`, `*_spectral_qc_policy.csv` | Per-pixel QC measures and decisions, and the QC settings and files compared |
| ROI QC report | Excel workbook (or CSVs) with ROI_QC_Summary, Pixel_QC_Details, QC_Reason_Breakdown, Statistical_Eligibility and Analysis_Settings |
| `all_brillouin_roi_summary.csv`, `analysis_roi_summary.csv` | All ROI rows including references, and the analysis table without references |
| `analysis_readiness.csv`, `analysis_report.txt`, `analysis_status.csv` | Pixel counts, readiness and reasons for any withheld result; check these first |
| Stats Report files | `replicate_level_data.csv`, `independent_unit_group_summary.csv`, model and hypothesis tables, `analysis_audit.csv`, shift and linewidth workbooks, and publication plots when the design and QC allow them |

Use a separate output folder for each experiment and unit definition: the program cannot distinguish several experiments pooled in one folder, and files from an earlier run may otherwise be mistaken for current ones.

## Interpretation

Brillouin shift and linewidth are spectral parameters. Shift relates to the high-frequency longitudinal elastic response only when the refractive index, density and scattering geometry are known. Linewidth can reflect acoustic attenuation, but its interpretation as viscosity requires instrumental broadening and spectral fitting to be addressed. Neither is a direct measure of quasi-static stiffness or bulk viscosity. Report the measurement conditions, calibration, fit quality and physical assumptions; see Bouvet et al. (2025), *Nature Photonics* 19, 681–691 (https://doi.org/10.1038/s41566-025-01681-6).

## Example data

The example dataset analysed in the paper (Brillouin maps of the *Arabidopsis thaliana* root transition zone, with the ROI records, pixel tables and regional values) is deposited on Zenodo; see the Data availability statement of the paper. The ROI records in that dataset carry the pre-release identifier 1.4.3-dev. Version 1.4.3 differs from that build only in its version string and licence header, and version 1.4.4 only in the responsiveness of the analysis window and its keyboard shortcuts (see `CHANGELOG.md`); regional values are computed in the same way in all three.

## Related software

BMicro (https://github.com/BrillouinMicroscopy/BMicro) and bmlab (https://github.com/BrillouinMicroscopy/bmlab) are independent projects, also distributed under the GNU General Public License, version 3.

## Licence and contact

Brillouin Suite is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License or (at your option) any later version (see `LICENSE`). Any use is permitted, including commercial use; versions that are distributed, modified or not, must remain under the same licence and be accompanied by their source code. The software is provided without any warranty. Contact: Laura Bacete (laura.bacete@umu.se) and Nasrin Sabooni (nasrin.sabooni@umu.se), Cell Wall Dynamics Lab, Umeå Plant Science Centre, Umeå University, Sweden.
