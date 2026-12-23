# Changelog

All notable changes to Brillouin Suite are listed here. Version numbers follow semantic versioning: a patch release (1.4.x) changes neither the analysis nor the output files; a minor release (1.x.0) adds or changes functionality.

## [1.4.4] (2026-12-23)

This release makes the analysis window more responsive and corrects two keyboard-shortcut conflicts. Regional values, spectral QC decisions and output files are computed exactly as in 1.4.3; only the software version recorded in the outputs differs.

### Changed

- Drawing previews (Brush, Polygon, Ellipse and Ring) are redrawn locally (blitting) instead of redrawing the whole window, so that drawing keeps up with the cursor on large maps. Matplotlib backends that do not support blitting keep the previous behaviour.
- Typing in a text field (ROI label, line, treatment, Sample ID, root area, image ID, notes and the colour-scale limits) repaints only that field.
- The outlier-filter sliders preview a new threshold after a pause of 200 ms and apply it when the mouse button is released, instead of recalculating at every step of the slider. A pending threshold is always applied before an ROI is finalised, the ROI QC tables are built, or figures, data or the ROI sidecar are saved; it is discarded when another map is loaded.
- The Water ROI button and the status line are redrawn only when their content changes.

### Fixed

- The P, O and R keys also triggered Matplotlib's pan, zoom and home-view tools. In the analysis window they now select only the Pick, Polygon and Ring tools; the other Matplotlib toolbar shortcuts are unchanged.
- Keyboard shortcuts acted while text was being typed in a field: for example, typing "e" in an ROI label switched to Ellipse mode, and Enter applied the current ROI. Shortcuts are now ignored while a text field is being edited.

## [1.4.3] (2026-12-18)

First release under the name Brillouin Suite (previously BrillouinROI) and under the GNU General Public License, version 3 or later. Main changes since BrillouinROI 3.0:

- Per-pixel traceability: each exported pixel carries its position in the original BMicro CSV (`source_csv_row`, `source_csv_col`), its values and its QC status; filtered and unfiltered pixel tables are written for every ROI.
- ROI sidecar (`*_rois.json`) and ROI manifest: ROI outlines, orientation, registration landmarks, filter, normalisation and QC settings and pixel decisions are saved, and reloading the sidecar restores the session.
- Optional spectral QC from the matching HDF5 acquisition file (with BMicro's `bmlab`): inspection of the raw spectrum and fits of any pixel, automatic classification of the selected pixels of each ROI as accepted, review, rejected or unchecked, and a minimum accepted coverage per ROI.
- ROI QC report (Excel workbook or CSVs) and a full-field viewer of BMicro and QC maps.
- Independent normalisation of shift and linewidth (none, water or buffer reference, or internal reference ROI).
- Stats Report with explicit confirmation of the experimental unit before any inferential result is reported; values are reduced from selected pixels to one value per unit, region and stratum, and P values are withheld when the unit is not confirmed.
- Readiness and status files (`analysis_readiness.csv`, `analysis_report.txt`, `analysis_status.csv`) that state the pixel counts and the reason for any withheld result.
- Additional dependencies: `statsmodels`, `openpyxl` and `h5py`; `bmlab` is optional.

[1.4.4]: https://github.com/CellWallDynamicsLab/brillouin-suite/releases/tag/v1.4.4
