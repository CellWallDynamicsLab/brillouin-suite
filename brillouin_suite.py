#!/usr/bin/env python3
# Brillouin Suite 1.4.4
# Copyright (C) 2026 Nasrin Sabooni, Demetrio Marcianò, Johanna Künnemann and Laura Bacete
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version.
#
# This program is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
# PARTICULAR PURPOSE. See the GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License along with
# this program (the file LICENSE). If not, see <https://www.gnu.org/licenses/>.
#
# SPDX-License-Identifier: GPL-3.0-or-later
# See README.md for documentation and citation.
"""
brillouin_suite.py - Brillouin Suite v1.4.4
===========================================

Standalone, GUI-first analysis tool for Brillouin microscopy data.

Features
--------
• Graphical launcher  — folder/file selection, zone management, session config
• Free-text zone labels  — edit per session, never hardcoded
• Optional Water ROI + Brillouin Normalisation Index (BNI) with uncertainty
• Optional manual BF↔Brillouin alignment via landmark point pairs (affine warp)
• Five outlier-removal methods with live heatmap update
• Drawing modes: Brush, Pick, Polygon, Ellipse, Ellipse Ring
• Live false-colour heatmap with vmin/vmax TextBox controls
• Distribution plot: horizontal half-violin + jitter strip per ROI
• Per-ROI stats panel: n, mean, median, SD and optional normalization
• Source CSV pixel coordinates, saved alignment, and optional BMicro H5 inspection
• ROI QC report and full-field BMicro/QC map viewer
• Explicit experimental-unit confirmation before inferential reporting
• Batch export: {name}_ROI{n}_{zone}.csv per ROI
• Post-processing: combine CSVs by zone, optional BNI summary

Install requirements
--------------------
    pip install numpy pandas matplotlib scipy statsmodels Pillow openpyxl h5py

Usage
-----
    python brillouin_suite.py                     # graphical launcher
    python brillouin_suite.py --folder /path/to   # skip folder selection

Keyboard shortcuts (analysis window)
-------------------------------------
    B  Brush   P  Pick (click)   O  Polygon   E  Ellipse   R  Ring
    Enter          Apply current ROI
    Escape         Cancel / exit mode
    D              Toggle delete-pick mode
    W              Toggle Water-ROI mode
    Ctrl+Z         Undo last ROI
"""
from __future__ import annotations

import os
import json
import re
import sys
import itertools
import hashlib
from datetime import datetime, timezone
from dataclasses import dataclass, field
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")

import matplotlib
import matplotlib.lines
import matplotlib.path as mpath
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure as MplFigure
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse as MplEllipse
from matplotlib.widgets import Button, RadioButtons, Slider, TextBox
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import affine_transform as nd_affine
from scipy import stats as scipy_stats

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    _HAS_TK = True
except ImportError:
    _HAS_TK = False

# ═══════════════════════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════════════════════

_VERSION     = "1.4.4"
_BG          = "#f8f8f8"
_RULE        = "#cccccc"
_TXT         = "#333333"
_TXT_DIM     = "#666666"
WATER_COLOUR = "#0099bb"

# These are review triggers, not universal physical limits. Confirm them for
# each acquisition with representative controls before auto-accepting pixels.
SPECTRAL_QC_DEFAULTS = {
    "confirmed": False,
    "orientation_confirmed": False,
    "raw_csv_provenance_confirmed": False,
    "include_review_descriptive": False,
    "minimum_signal_to_residual": 5.0,
    "maximum_relative_rmse": 0.30,
    "maximum_map_disagreement_GHz": 0.001,
    "minimum_roi_coverage": 0.70,
    "raw_setup_key": "S0",
    "raw_brillouin_windows_GHz": "4,6;9,11",
    "raw_rayleigh_windows_GHz": "-2,2;13,17",
    "raw_rotation_quarters": 0,
    "raw_calibration_temperature_C": "",
    "raw_reflect_vertical": False,
    "raw_reflect_horizontal": True,
}
SPECTRAL_QC_RULE_VERSION = 6
COLOUR_CYCLE = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#bcbd22", "#17becf", "#7f7f7f",
]
DEFAULT_ZONES  = []   # blank by default; user types their own names in launcher
_BF_SUFFIX     = "_FLrep0_channelbrightfield_BMrep0"
_CSV_SUFFIX    = "_BMrep0_brillouin_shift_f"
_WIDTH_SUFFIX  = "_BMrep0_brillouin_peak_fwhm_f"
_INTENSITY_SUFFIX = "_BMrep0_brillouin_intensity_f"
_IMG_EXTS      = (".png", ".jpg", ".jpeg", ".tif", ".tiff")

_HELP_TEXT = f"""\
BRILLOUIN SUITE v{_VERSION} — Quick Reference
══════════════════════════════════════════

WORKFLOW
────────
1. Browse a folder (or "Add Files…" to add individual CSV + image pairs).
2. Choose normalization: None, Water, or Internal ROI.
3. Use Water only when the image contains pure water/buffer.
4. Click Start Analysis. Improve Alignment only if needed.

ALIGNMENT PHASE  (if enabled)
─────────────────────────────
1. Click a visible landmark on the BF image (left panel).
2. Click the SAME landmark on the Brillouin heatmap (right panel).
3. Repeat ≥3 times, then click  Apply Warp.
   Or click  Skip  to use the default resize-only alignment.

ANALYSIS PHASE
──────────────
1. Enter an ROI label and specimen metadata in the bottom strip.
2. Select a drawing mode  (B / P / O / E / R).
3. Draw on the selected map or brightfield. Press Enter or Apply ROI.
4. For a reference, label it water/buffer and click Water ROI first.
5. Save QC settings; Auto QC colors fit quality per source pixel.
   Green=accepted fit, amber=review, red=rejected, gray=unchecked.
   A new fit does not prove the historical CSV fit or allow p-values.
6. Distribution and stats update for each ROI label.
7. When done: click Export & Next (or Skip).

DRAWING MODES
─────────────
  B  Brush      — hold and drag to paint
  P  Pick       — click to stamp pixels (use Brush radius slider)
  O  Polygon    — click vertices; Enter or double-click to close
  E  Ellipse    — click two opposite corners of the bounding box
  R  Ring       — same as Ellipse but hollow; ring width = Brush radius

KEYBOARD SHORTCUTS
──────────────────
  B / P / O / E / R    switch drawing mode
  Enter                apply current ROI
  Escape               cancel / exit mode
  D                    toggle delete-pick mode
  W                    toggle Water-ROI mode
  Ctrl+Z               undo last action

OUTPUT FILES
────────────
  {{name}}_ROI{{n}}_{{zone}}.csv        raw GHz values per ROI
  {{name}}_water.csv                  water values (if water ROI used)
  {{name}}_ROIs_summary.csv           per-sample stats
  {{name}}_ROIs_overlay.png           overlay image
  combined_brillouin_{{zone}}.csv     all ROIs per zone combined
  BNI_summary.csv                     BNI per zone (if water enabled)
"""

_HELP_TEXT_DETAILED = f"""\
BRILLOUIN SUITE v{_VERSION} — Analysis Window Reference
════════════════════════════════════════════════════════

FILE TYPES NEEDED
─────────────────
  • Brillouin shift CSV — numeric matrix of GHz values.  Usually 2 header
    rows, then rows of comma-separated floats.  File names typically end in
    _BMrep0_brillouin_shift_f.csv.
  • Brightfield image (BF) — PNG/JPEG/TIFF of the same field of view.
    Matching convention: same file stem as the CSV, or stem + _BF.
  Tip: use "Browse Folder…" in the launcher to auto-detect matching pairs.

DRAWING MODES
─────────────
  Brush       — Hold left mouse button and paint freehand.  The "Brush/Ring px"
                slider controls the stroke width in pixels.
  Pick        — Click to stamp a filled disk.  Press D to
                toggle delete mode (removes the nearest stamped point).
  Polygon     — Click once per vertex; Enter or double-click to close.
  Ellipse     — Click two opposite corners of the bounding box; auto-applies.
  Ellipse Ring— Same as Ellipse but hollow.  Ring width = Brush/Ring px slider.

OUTLIER REMOVAL
───────────────
  None        — All raw values used as-is.
  IQR         — Clips values outside [Q1 − k·IQR, Q3 + k·IQR].  k=3 is gentle.
  Z-score     — Clips values more than T standard deviations from the mean.
  MAD         — Like Z-score but uses median absolute deviation; more robust.
  Percentile  — Clips the lowest L% and highest H% of values directly.

DRAW TARGET
───────────
  Brillouin map ★ (default) — ROIs drawn on the heatmap (right panel).
    The Brillouin image is never warped.
  Brightfield — ROIs drawn on the BF image (left panel).
    Enables affine warp alignment to precisely match BF pixel coordinates.

BNI (Brillouin Normalisation Index)
────────────────────────────────────
  BNI = (sample primary statistic - water primary statistic) / water primary statistic
  Requires a Water ROI drawn on a region of pure water.  Makes results
  comparable across sessions.  σ_BNI propagates SD from both ROIs.

ALIGNMENT
─────────
  Click "Improve Alignment ↻" if BF and Brillouin look mis-registered.
  1. Click a visible landmark on the BF image.
  2. Click the SAME landmark on the heatmap.  Repeat ≥3 times.
  3. Click "Apply Warp" (only active in Draw-on-Brightfield mode).

KEYBOARD SHORTCUTS
──────────────────
  B / P / O / E / R    switch mode: Brush / Pick / Polygon / Ellipse / Ring
  Enter                apply current ROI
  Escape               cancel drawing
  D                    toggle delete-pick mode
  W                    toggle Water-ROI mode
  Ctrl+Z               undo last ROI
"""


# ═══════════════════════════════════════════════════════════════════════════════
# Distribution visualisation helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _draw_violin_strip(ax, vals, y_pos, colour,
                       alpha_violin=0.28, alpha_pts=0.50,
                       max_pts=800, rng=None, preview=False):
    if rng is None:
        rng = np.random.default_rng(0)
    vals = np.asarray(vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return None
    n, std = vals.size, float(np.std(vals))
    x_bounds = (float(vals.min()), float(vals.max()))
    if n >= 3 and std > 0:
        bw = 1.06 * std * n ** (-0.2)
        x_kde = np.linspace(vals.min() - 3 * bw, vals.max() + 3 * bw, 256)
        x_bounds = (float(x_kde[0]), float(x_kde[-1]))
        diff = (x_kde[:, None] - vals[None, :]) / bw
        kde = np.exp(-0.5 * diff ** 2).sum(axis=1) / (n * bw * np.sqrt(2 * np.pi))
        kde_norm = kde / (kde.max() + 1e-12) * 0.38
        if not preview:
            ax.fill_between(x_kde, y_pos, y_pos + kde_norm,
                            color=colour, alpha=alpha_violin, linewidth=0)
        ax.plot(x_kde, y_pos + kde_norm,
                color=colour, alpha=0.65 if preview else min(alpha_violin * 2, 0.6),
                linewidth=0.9, linestyle="--" if preview else "-")
    n_pts  = min(vals.size, max_pts)
    idx    = rng.choice(vals.size, size=n_pts, replace=False)
    jitter = rng.uniform(-0.28, 0.0, size=n_pts)
    ax.scatter(vals[idx], y_pos + jitter,
               s=20 if n <= 2 else (12 if preview else 4),
               facecolors="none" if preview else colour,
               edgecolors=colour if preview else "none",
               alpha=0.65 if preview else (0.9 if n <= 2 else alpha_pts),
               linewidths=0.7 if preview else 0,
               zorder=3, rasterized=True)
    return x_bounds


# ═══════════════════════════════════════════════════════════════════════════════
# Outlier removal methods
# ═══════════════════════════════════════════════════════════════════════════════

def _flat_valid(M):
    return np.sort(M[np.isfinite(M) & ~np.isnan(M)])


def remove_outliers_none(M, **_):
    out = M.astype(float).copy()
    out[~np.isfinite(out)] = np.nan
    return out, {}


def remove_outliers_iqr(M, factor=3.0):
    flat = _flat_valid(M)
    if flat.size == 0:
        return M.copy(), {}
    Q1, Q3  = np.percentile(flat, 25), np.percentile(flat, 75)
    lo, hi  = Q1 - factor * (Q3 - Q1), Q3 + factor * (Q3 - Q1)
    out     = M.astype(float).copy()
    out[(out < lo) | (out > hi)] = np.nan
    n_rem   = int(np.sum(np.isfinite(M)) - np.sum(np.isfinite(out)))
    return out, {"lo": lo, "hi": hi, "n_removed": n_rem,
                 "pct_removed": 100.0 * n_rem / max(flat.size, 1)}


def remove_outliers_zscore(M, threshold=3.0):
    flat = _flat_valid(M)
    if flat.size == 0:
        return M.copy(), {}
    mu, sd  = float(np.mean(flat)), float(np.std(flat))
    if sd == 0:
        return M.copy(), {}
    lo, hi  = mu - threshold * sd, mu + threshold * sd
    out     = M.astype(float).copy()
    out[(out < lo) | (out > hi)] = np.nan
    n_rem   = int(np.sum(np.isfinite(M)) - np.sum(np.isfinite(out)))
    return out, {"lo": lo, "hi": hi, "n_removed": n_rem,
                 "pct_removed": 100.0 * n_rem / max(flat.size, 1)}


def remove_outliers_mad(M, threshold=3.5):
    flat   = _flat_valid(M)
    if flat.size == 0:
        return M.copy(), {}
    med    = float(np.median(flat))
    mad    = float(np.median(np.abs(flat - med)))
    scaled = 1.4826 * mad if mad > 0 else 1e-9
    lo, hi = med - threshold * scaled, med + threshold * scaled
    out    = M.astype(float).copy()
    out[(out < lo) | (out > hi)] = np.nan
    n_rem  = int(np.sum(np.isfinite(M)) - np.sum(np.isfinite(out)))
    return out, {"lo": lo, "hi": hi, "n_removed": n_rem,
                 "pct_removed": 100.0 * n_rem / max(flat.size, 1)}


def remove_outliers_percentile(M, lower_pct=1.0, upper_pct=1.0):
    flat  = _flat_valid(M)
    if flat.size == 0:
        return M.copy(), {}
    lo    = float(np.percentile(flat, lower_pct))
    hi    = float(np.percentile(flat, 100.0 - upper_pct))
    out   = M.astype(float).copy()
    out[(out < lo) | (out > hi)] = np.nan
    n_rem = int(np.sum(np.isfinite(M)) - np.sum(np.isfinite(out)))
    return out, {"lo": lo, "hi": hi, "n_removed": n_rem,
                 "pct_removed": 100.0 * n_rem / max(flat.size, 1)}


_METHOD_FN = {
    "None":       remove_outliers_none,
    "IQR":        remove_outliers_iqr,
    "Z-score":    remove_outliers_zscore,
    "MAD σ":      remove_outliers_mad,
    "Percentile": remove_outliers_percentile,
}

_SLIDER_SPECS = {
    "None":       [],
    "IQR":        [("IQR factor k",    0.5, 8.0,  3.0, 0.1, "factor")],
    "Z-score":    [("Std-dev thresh",  1.0, 6.0,  3.0, 0.1, "threshold")],
    "MAD σ":      [("MAD threshold",   1.0, 8.0,  3.5, 0.1, "threshold")],
    "Percentile": [("Lower clip %",    0.0, 10.0, 1.0, 0.1, "lower_pct"),
                   ("Upper clip %",    0.0, 10.0, 1.0, 0.1, "upper_pct")],
}

_METHOD_DESC = {
    "None":       "No removal — non-finite values become NaN.",
    "IQR":        "Outside Q1−k·IQR / Q3+k·IQR.  Robust to skew.",
    "Z-score":    "|x−μ|/σ > thresh.  Assumes normal data.",
    "MAD σ":      "Robust z-score via median/MAD.  Handles heavy tails.",
    "Percentile": "Clip lowest and highest N% of pixels directly.",
}


# ═══════════════════════════════════════════════════════════════════════════════
# BNI (Brillouin Normalisation Index) calculation
# ═══════════════════════════════════════════════════════════════════════════════

def compute_bni_stats(roi_mean, roi_sd, roi_n,
                      water_mean, water_sd, water_n):
    out = dict(bni=np.nan, bni_sem=np.nan, bni_snr=np.nan,
               cv_roi=np.nan, cv_water=np.nan)
    if water_mean is None or water_mean == 0:
        return out
    bni           = (roi_mean - water_mean) / water_mean
    out["bni"]    = float(bni)
    sem_roi       = roi_sd / np.sqrt(max(roi_n, 1))
    sem_water     = (water_sd / np.sqrt(max(water_n, 1))
                     if water_sd else 0.0)
    bni_sem       = np.sqrt(
        (sem_roi   / water_mean) ** 2 +
        (roi_mean * sem_water / water_mean ** 2) ** 2)
    out["bni_sem"]  = float(bni_sem)
    out["bni_snr"]  = float(abs(bni) / bni_sem) if bni_sem > 0 else np.nan
    out["cv_roi"]   = float(roi_sd  / roi_mean)   if roi_mean  != 0 else np.nan
    out["cv_water"] = (float(water_sd / water_mean)
                       if water_sd and water_mean != 0 else np.nan)
    return out


def compute_water_normalised_shift(roi_value, water_value):
    """Return (sample shift - water shift) / water shift."""
    if water_value is None or not np.isfinite(water_value) or water_value == 0:
        return np.nan
    return float((roi_value - water_value) / water_value)


def compute_normalised_value(roi_value, reference_value):
    """Return (sample value - reference value) / reference value."""
    if reference_value is None or not np.isfinite(reference_value) or reference_value == 0:
        return np.nan
    return float((roi_value - reference_value) / reference_value)


def _normalization_mode_label(mode: str) -> str:
    mode = str(mode or "none").strip().lower()
    if mode in ("water", "water roi"):
        return "water"
    if mode in ("internal", "internal roi", "other roi", "other region"):
        return "internal_roi"
    return "none"


def _is_internal_control_label(label: str) -> bool:
    text = re.sub(r"[\s\-]+", "_", str(label or "").strip().lower())
    return text in {
        "internal_control",
        "normalization_control",
        "normalisation_control",
        "reference_roi",
        "reference_region",
    }


def _row_is_internal_reference(row) -> bool:
    return any(_is_internal_control_label(row.get(col, ""))
               for col in ("zone", "roi_name", "region"))


def _is_water_reference_label(label: str) -> bool:
    text = re.sub(r"[\s\-]+", "_", str(label or "").strip().lower())
    return text in {"water", "water_roi", "water_reference", "water_ref",
                    "buffer", "buffer_roi", "buffer_reference", "buffer_ref"}


def _explicit_water_roi_label(label: str) -> str:
    """Only a deliberately entered medium name can activate Water ROI mode."""
    value = str(label or "").strip().casefold()
    return value if value in {"water", "buffer"} else ""


def _row_is_water_reference(row) -> bool:
    return any(_is_water_reference_label(row.get(col, ""))
               for col in ("zone", "roi_name", "region"))


def _drop_reference_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Reference measurements remain in audit exports, not in inference or plots."""
    if df.empty:
        return df.copy()
    return df.loc[~df.apply(lambda row: _row_is_internal_reference(row)
                           or _row_is_water_reference(row), axis=1)].copy()


def _fill_missing_water_normalised_shift(df: pd.DataFrame,
                                         primary_stat: str = "median") -> pd.DataFrame:
    """Recover older exports in which the water reference was an ordinary labelled ROI."""
    if df.empty or "shift_primary_GHz" not in df.columns:
        return df
    water_mask = df.apply(_row_is_water_reference, axis=1)
    if not water_mask.any():
        return df
    out = df.copy()
    group_cols = [c for c in ("sample", "data_export", "z_slice", "z_layer")
                  if c in out.columns]
    for _, sub in _group_iterator(out, group_cols):
        refs = pd.to_numeric(sub.loc[water_mask.reindex(sub.index),
                                     "shift_primary_GHz"], errors="coerce").dropna()
        if refs.empty:
            continue
        ref = float(refs.mean() if primary_stat == "mean" else refs.median())
        if not np.isfinite(ref) or ref == 0:
            continue
        for idx in sub.index:
            row = out.loc[idx]
            mode = row.get("shift_normalization_mode", "water")
            if pd.isna(mode):
                mode = "water"
            if _row_is_water_reference(row) or _normalization_mode_label(mode) != "water":
                continue
            raw = pd.to_numeric(pd.Series([row.get("shift_primary_GHz")]),
                                errors="coerce").iloc[0]
            if not np.isfinite(raw):
                continue
            value = (raw - ref) / ref
            for col in ("water_normalized_shift", "shift_normalized_value",
                        "shift_analysis_value"):
                if col in out.columns and pd.isna(out.at[idx, col]):
                    out.at[idx, col] = value
            for col in ("water_shift_primary_GHz", "water_shift_median_GHz",
                        "shift_normalization_factor_GHz"):
                if col in out.columns and pd.isna(out.at[idx, col]):
                    out.at[idx, col] = ref
            for col in ("shift_normalization_factor_region",
                        "shift_normalization_factor_roi"):
                if col in out.columns and str(out.at[idx, col]).strip().lower() in ("", "nan"):
                    out.at[idx, col] = "water"
    return out


def _collapse_repeated_roi_rows(df: pd.DataFrame,
                                primary_stat: str = "median") -> pd.DataFrame:
    """Combine same-label pieces within a map; pieces are not independent units."""
    if df.empty or "zone" not in df.columns:
        return df.copy()
    keys = [c for c in ("sample", "data_export", "line_name", "treatment",
            "sample_id", "image_id", "root_area", "z_slice", "z_layer", "zone",
            "primary_statistic", "shift_normalization_mode", "width_normalization_mode")
            if c in df.columns]
    rows = []
    for _, sub in df.groupby(keys, dropna=False, sort=False):
        row = sub.iloc[0].to_dict()
        pieces = (pd.to_numeric(sub["roi_pieces"], errors="coerce").fillna(1)
                  if "roi_pieces" in sub else pd.Series(1, index=sub.index))
        row["roi_pieces_collapsed"] = int(pieces.sum())
        row["roi_pieces"] = int(pieces.sum())
        source_ids = []
        for _, piece in sub.iterrows():
            text = piece.get("source_roi_ids", "")
            if str(text).strip().lower() in ("", "nan"):
                text = piece.get("ROI", "")
            source_ids.extend(value.strip() for value in str(text).split(";")
                              if value.strip() and value.strip().lower() != "nan")
        row["source_roi_ids"] = ";".join(dict.fromkeys(source_ids))
        for col in sub.columns:
            if col in keys or col in ("source_roi_ids", "roi_pieces",
                                     "roi_pieces_collapsed"):
                continue
            numeric = pd.to_numeric(sub[col], errors="coerce")
            if numeric.notna().any() and pd.api.types.is_numeric_dtype(sub[col]):
                if col.startswith("n_") or col == "n_pixels_selected":
                    row[col] = numeric.sum()
                elif col not in ("ROI",):
                    row[col] = numeric.mean() if primary_stat == "mean" else numeric.median()
        rows.append(row)
    return pd.DataFrame(rows)


def _valid_values(M, mask):
    mask = np.asarray(mask, dtype=bool)
    if M is None or mask.shape != M.shape:
        return np.array([], dtype=float)
    vals = M[mask]
    vals = vals[np.isfinite(vals)]
    return vals


def _canonical_roi_mask(mask, reference_map):
    """Return a boolean ROI with each map pixel represented once."""
    if reference_map is None:
        return np.zeros_like(mask, dtype=bool)
    out = np.asarray(mask, dtype=bool).copy()
    if out.shape != reference_map.shape:
        return np.zeros(reference_map.shape, dtype=bool)
    return out


def _collapse_mask_to_source_pixels(mask, source_shape):
    """
    Collapse a resampled display mask to one marker per original map pixel.

    When a low-resolution Brillouin map is expanded to match the brightfield
    panel, many display pixels can represent the same original map pixel.  This
    keeps only one display coordinate, at the center of that source-pixel block.
    """
    mask = np.asarray(mask, dtype=bool)
    if not source_shape or len(source_shape) != 2:
        return mask
    H, W = mask.shape
    sh, sw = int(source_shape[0]), int(source_shape[1])
    if sh <= 0 or sw <= 0 or (H, W) == (sh, sw):
        return mask

    y_src = np.linspace(0, sh - 1, H).astype(int)
    x_src = np.linspace(0, sw - 1, W).astype(int)
    y_center = {
        sr: int(round(float(np.mean(np.where(y_src == sr)[0]))))
        for sr in np.unique(y_src)
    }
    x_center = {
        sc: int(round(float(np.mean(np.where(x_src == sc)[0]))))
        for sc in np.unique(x_src)
    }

    rows, cols = np.where(mask)
    out = np.zeros_like(mask, dtype=bool)
    for sr, sc in set(zip(y_src[rows], x_src[cols])):
        out[y_center[int(sr)], x_center[int(sc)]] = True
    return out


def build_source_id_map(source_ids_raw, img_shape, flip_lr, pairs=None):
    """
    Return an int map on the display grid giving, for every display pixel, the
    flat index of the original Brillouin measurement (CSV cell) it shows
    (-1 = outside the acquired field).

    ``source_ids_raw`` is ``np.arange(n).reshape(csv_shape)`` after the same
    rotation that is applied to the data matrices, so the ids always refer to
    the cell in the original CSV.  The ids go through exactly the same
    flip / resize / affine-warp pipeline as the data, with nearest-neighbour
    sampling, so the map stays valid after a landmark warp.
    """
    ids = np.asarray(source_ids_raw, dtype=float)
    if pairs and len(pairs) >= 3:
        out = warp_matrix_to_bf(pairs, img_shape, ids, flip_lr, order=0)
    else:
        out, _ = align_matrix_to_image(np.fliplr(ids) if flip_lr else ids, img_shape)
    return np.where(np.isfinite(out), np.rint(out), -1).astype(np.int64)


def source_pixel_marker_centers(mask, id_map):
    """One marker at the display-footprint center of each selected source pixel."""
    selected = np.asarray(mask, dtype=bool)
    if id_map is None or np.asarray(id_map).shape != selected.shape:
        return np.nonzero(selected)
    ids = np.asarray(id_map, dtype=np.int64)
    source_ids = np.unique(ids[selected & (ids >= 0)])
    if not source_ids.size:
        return np.array([], dtype=float), np.array([], dtype=float)
    rows, cols = np.nonzero(ids >= 0)
    all_ids = ids[rows, cols]
    n = int(all_ids.max()) + 1
    counts = np.bincount(all_ids, minlength=n)
    row_centers = np.bincount(all_ids, weights=rows, minlength=n) / np.maximum(counts, 1)
    col_centers = np.bincount(all_ids, weights=cols, minlength=n) / np.maximum(counts, 1)
    return row_centers[source_ids], col_centers[source_ids]


def plot_source_pixel_markers(axis, mask, id_map, colour, size=13):
    rows, cols = source_pixel_marker_centers(mask, id_map)
    if not rows.size:
        return None
    return axis.scatter(cols, rows, s=size, marker="o", c=[colour],
                        edgecolors="none", linewidths=0, alpha=0.95, zorder=8)


def bmicro_csv_indices(csv_shape, resolution, csv_row, csv_col):
    """Map a CSV cell to BMicro's (x, y) acquisition indices.

    BMicro's native export is x-by-y. Some externally reoriented CSVs are
    y-by-x; only a shape-distinguishable transpose can be inferred safely.
    """
    nx, ny = resolution[:2]
    if tuple(csv_shape) == (nx, ny):
        x, y, layout = csv_row, csv_col, "native x-by-y"
    elif tuple(csv_shape) == (ny, nx):
        x, y, layout = csv_col, csv_row, "transposed y-by-x (inferred)"
    else:
        raise ValueError(
            f"CSV shape {csv_shape} does not match H5 x/y resolution {(nx, ny)} "
            "in either orientation. Select the matching acquisition.")
    if not (0 <= x < nx and 0 <= y < ny):
        raise IndexError("Selected CSV cell is outside the H5 acquisition.")
    return x, y, layout


def read_bmicro_pixel(h5_path: Path, csv_shape: tuple[int, int],
                      csv_row: int, csv_col: int, z_slice: int | None,
                      repetition: str = "0"):
    """Read the detector frame corresponding to one vendor-exported CSV cell.

    BMicro/bmlab image keys use z*(nx*ny) + y*nx + x.
    """
    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError("Pixel inspection needs h5py (pip install h5py).") from exc
    with h5py.File(h5_path, "r") as handle:
        payload = handle[f"Brillouin/{repetition}/payload"]
        nx = int(np.ravel(payload.attrs["resolution-x"])[0])
        ny = int(np.ravel(payload.attrs["resolution-y"])[0])
        nz = int(np.ravel(payload.attrs["resolution-z"])[0])
        x, y, _ = bmicro_csv_indices(csv_shape, (nx, ny), csv_row, csv_col)
        if z_slice is None and nz != 1:
            raise ValueError("H5 has multiple depth slices but this CSV has no slice index.")
        z = 0 if z_slice is None else int(z_slice)
        if not 0 <= z < nz:
            raise IndexError("Selected depth is outside the H5 acquisition.")
        key = str(z * nx * ny + y * nx + x)
        if key not in payload["data"]:
            raise KeyError(f"H5 has no detector frame for acquisition key {key}.")
        frame = np.asarray(payload["data"][key][0], dtype=float)
    return key, frame


def bmicro_session_path(h5_path: Path) -> Path:
    """Use the two session locations implemented by bmlab.Session.save()."""
    if h5_path.parent.name == "RawData":
        return h5_path.parent.parent / "EvalData" / h5_path.name
    return h5_path.with_name(h5_path.stem + ".session.h5")


def verify_saved_map_orientation(csv_map, saved_map, tolerance):
    """Verify the existing CSV index convention against alternative orientations."""
    csv_map = np.asarray(csv_map, dtype=float)
    native = bmicro_csv_indices(csv_map.shape, saved_map.shape, 0, 0)[2]
    expected = saved_map.T if "inferred" in native else saved_map
    finite = np.flatnonzero(np.isfinite(csv_map))
    if finite.size < 8:
        return "insufficient finite pixels"
    indices = finite[np.linspace(0, finite.size - 1, min(256, finite.size), dtype=int)]
    observed = csv_map.flat[indices]

    def agrees(candidate):
        values = candidate.flat[indices]
        return np.all(np.isfinite(values) & (np.abs(values - observed) <= tolerance))

    if not agrees(expected):
        return "saved map disagrees with CSV"
    if np.ptp(observed) <= 2 * tolerance:
        return "insufficient spatial variation"
    for base in (saved_map, saved_map.T):
        if base.shape != csv_map.shape:
            continue
        for candidate in (base, base[::-1, :], base[:, ::-1], base[::-1, ::-1]):
            if (candidate.__array_interface__["data"][0] == expected.__array_interface__["data"][0]
                    and candidate.strides == expected.strides):
                continue
            if agrees(candidate):
                return "multiple orientations match"
    return "verified against saved BMicro shift map"


def saved_bmicro_shift_map(h5_path, repetition, z):
    from bmlab import Session

    # Use the same session loader as pixel inspection, including its cache reset.
    load_saved_bmicro_session(h5_path, repetition)
    model = Session.get_instance().evaluation_model()
    values = np.asarray(model.results["brillouin_shift_f"][:, :, z, ..., 0], dtype=float)
    values = values.reshape(*values.shape[:2], -1)
    finite = np.isfinite(values)
    counts = finite.sum(axis=-1)
    return np.divide(np.where(finite, values, 0).sum(axis=-1), counts * 1e9,
                     out=np.full(counts.shape, np.nan), where=counts > 0)


def load_saved_bmicro_session(h5_path, repetition):
    from bmlab import Session

    session = Session.get_instance()
    paths = (Path(h5_path), bmicro_session_path(Path(h5_path)))
    signature = tuple((str(path.resolve()), path.stat().st_mtime_ns, path.stat().st_size)
                      for path in paths)
    if getattr(evaluated_bmicro_spectrum, "_loaded_path", None) != signature:
        session.set_file(h5_path)
        evaluated_bmicro_spectrum._loaded_path = signature
        raw_bmicro_spectrum._signature = None
    session.set_current_repetition(str(repetition))
    return session


def evaluated_bmicro_spectrum(h5_path: Path, image_key: str,
                              repetition: str = "0", include_detector: bool = True):
    """Return BMicro's saved calibrated spectrum, fitted curves and map values.

    A raw acquisition alone cannot supply a calibrated frequency axis or fits.
    Errors are surfaced to the popup instead of silently becoming empty plots.
    """
    sidecar = bmicro_session_path(h5_path)
    if not sidecar.is_file():
        raise RuntimeError(
            f"No saved BMicro evaluation at {sidecar}. Save the evaluated "
            "session in BMicro to inspect a calibrated spectrum here.")
    try:
        from bmlab.controllers import EvaluationController
        from bmlab.fits import lorentz
    except ImportError as exc:
        raise RuntimeError("Install bmlab to display saved calibrated BMicro spectra.") from exc
    try:
        session = load_saved_bmicro_session(h5_path, repetition)
        model = session.evaluation_model()
        calib = session.calibration_model()
        if model is None or calib is None:
            raise RuntimeError("The saved BMicro session has no evaluation or calibration model.")
        spectra = model.get_spectra(image_key)
        if spectra is None or not len(spectra):
            raise RuntimeError("This pixel has no extracted spectrum in the saved BMicro session.")
        time = session.get_payload_time(image_key)
        frame_times = time if len(spectra) == 1 else (
            time + session.get_payload_exposure(image_key) * np.arange(len(spectra)))
        frequency = calib.get_frequencies_by_time(frame_times)
        if frequency is None or len(frequency) == 0:
            raise RuntimeError("This pixel has no calibrated frequency axis in the saved BMicro session.")
        spectrum = np.nanmean(spectra, axis=0)
        freq = np.asarray(frequency[0], dtype=float) / 1e9
        if freq.shape != np.asarray(spectrum).shape:
            raise RuntimeError("Saved BMicro frequency and spectrum lengths differ.")
        curves = []
        fit_regions = []
        frame_fit_regions = []
        rayleigh_frame_regions = []
        rayleigh_fit_count = 0
        rayleigh_region_count = 0
        brillouin_region_count = 0
        br_fits, ray_fits = EvaluationController().get_fits(image_key)
        regions = session.peak_selection_model()
        if regions is not None and br_fits is not None and ray_fits is not None:
            br_windows = list(regions.get_brillouin_regions())
            brillouin_region_count = len(br_windows)
            for region, window in enumerate(br_windows):
                x = np.linspace(window[0], window[1], 200)
                for frame_index in range(br_fits[0].shape[0]):
                    params = [np.asarray(f)[frame_index, region, 0] for f in br_fits]
                    center, width, amplitude, background = map(float, params)
                    frame_fit_regions.append({
                        "window_Hz": window, "center_Hz": center, "fwhm_Hz": width,
                        "amplitude": amplitude, "background": background,
                        "frame_index": frame_index,
                        "multi_peaks": [(float(br_fits[0][frame_index, region, peak]),
                                         float(br_fits[1][frame_index, region, peak]))
                                        for peak in range(1, br_fits[0].shape[2])],
                    })
                multi = None
                multi_peaks = []
                for peak in range(br_fits[0].shape[2]):
                    idx = (0, region, peak)
                    center, width, amplitude, background = (np.asarray(f)[idx] for f in br_fits)
                    if not np.all(np.isfinite((center, width, amplitude, background))):
                        continue
                    current = lorentz(x, center, width, amplitude)
                    if peak == 0:
                        fit_regions.append({
                            "window_Hz": tuple(float(v) for v in window),
                            "center_Hz": float(center), "fwhm_Hz": float(width),
                            "amplitude": float(amplitude), "background": float(background),
                            "multi_peaks": multi_peaks,
                        })
                        curves.append((x / 1e9, current + background,
                                       "Brillouin single-peak fit", "tab:red"))
                    else:
                        multi_peaks.append((float(center), float(width)))
                        multi = current if multi is None else multi + current
                        if peak == br_fits[0].shape[2] - 1:
                            curves.append((x / 1e9, multi + background,
                                           "Brillouin multi-peak fit", "tab:orange"))
            rayleigh_windows = list(regions.get_rayleigh_regions())
            rayleigh_region_count = len(rayleigh_windows)
            for region, window in enumerate(rayleigh_windows):
                for frame_index in range(ray_fits[0].shape[0]):
                    idx = (frame_index, region, 0)
                    center, width, amplitude, background = (np.asarray(f)[idx] for f in ray_fits)
                    if not np.all(np.isfinite((center, width, amplitude, background))):
                        continue
                    rayleigh_frame_regions.append({
                        "window_Hz": tuple(float(v) for v in window),
                        "center_Hz": float(center), "fwhm_Hz": float(width),
                        "amplitude": float(amplitude), "background": float(background),
                        "frame_index": frame_index})
                    if frame_index == 0:
                        rayleigh_fit_count += 1
                        x = np.linspace(window[0], window[1], 200)
                        curves.append((x / 1e9,
                                       lorentz(x, center, width, amplitude) + background,
                                       "Rayleigh fit", "tab:purple"))
        nx, ny, _ = session.get_payload_resolution()
        z, rem = divmod(int(image_key), nx * ny)
        y, x = divmod(rem, nx)
        values = {}
        for name, parameter in (("shift", "brillouin_shift_f"),
                                ("width", "brillouin_peak_fwhm_f")):
            data = model.results.get(parameter)
            if data is not None and np.asarray(data).size:
                selected = np.asarray(data[x, y, z, ..., 0], dtype=float)
                finite = selected[np.isfinite(selected)]
                if finite.size:
                    values[name] = float(np.mean(finite) / 1e9)
        return {"frequency_GHz": freq, "spectrum": np.asarray(spectrum, dtype=float),
                "curves": curves, "values_GHz": values,
                "fit_source": "saved_evaluation",
                "fit_regions": fit_regions,
                "qc_frame_fits": frame_fit_regions,
                "qc_spectra": np.asarray(spectra, dtype=float),
                "qc_frequencies_GHz": np.asarray(frequency, dtype=float) / 1e9,
                "brillouin_region_count": brillouin_region_count,
                "rayleigh_fit_count": rayleigh_fit_count,
                "rayleigh_region_count": rayleigh_region_count,
                "qc_rayleigh_fits": rayleigh_frame_regions,
                "detector_frame": (session.get_payload_image(image_key, 0)
                                   if include_detector else None)}
    except Exception as exc:
        raise RuntimeError(f"Could not read saved BMicro evaluation: {exc}") from exc


def _raw_fit_windows(value):
    """Parse semicolon-separated GHz intervals for a new raw-H5 fit."""
    windows = []
    for item in str(value).split(";"):
        if not item.strip():
            continue
        ends = item.split(",")
        if len(ends) != 2:
            raise ValueError("Fit windows must look like 4,6;9,11 (GHz).")
        low, high = (float(end.strip()) for end in ends)
        if not np.isfinite(low) or not np.isfinite(high) or low >= high:
            raise ValueError("Each fit window needs finite increasing GHz bounds.")
        windows.append((low * 1e9, high * 1e9))
    if not windows:
        raise ValueError("At least one fit window is required.")
    return windows


def _reconstructed_map_values(br_fits, ray_fits):
    """Reduce regions as BMicro get_data does for single-peak CSV exports."""
    values = {}
    if br_fits:
        values["width"] = float(np.mean([fit["fwhm_Hz"] for fit in br_fits]) / 1e9)
        if ray_fits:
            shifts = []
            for fit in br_fits:
                ray_centers = [ray["center_Hz"] for ray in ray_fits
                               if ray.get("frame_index", 0) == fit.get("frame_index", 0)]
                if ray_centers:
                    shifts.append(min(abs(fit["center_Hz"] - center)
                                      for center in ray_centers))
            if shifts:
                values["shift"] = float(np.mean(shifts) / 1e9)
    return values


def raw_bmicro_spectrum(h5_path: Path, image_key: str, repetition="0",
                        policy=None, include_detector=True):
    """Independently reconstruct a diagnostic fit; never claim it is the CSV fit."""
    try:
        from bmlab import Session
        from bmlab.controllers import (ExtractionController, CalibrationController,
                                       EvaluationController)
        from bmlab.fits import lorentz
        from bmlab.models.setup import AVAILABLE_SETUPS
    except ImportError as exc:
        raise RuntimeError("Install bmlab to reconstruct spectra from raw H5.") from exc
    import copy
    import warnings
    policy = {**SPECTRAL_QC_DEFAULTS, **(policy or {})}
    br_windows = _raw_fit_windows(policy["raw_brillouin_windows_GHz"])
    ray_windows = _raw_fit_windows(policy["raw_rayleigh_windows_GHz"])
    base_setup = next((item for item in AVAILABLE_SETUPS
                       if item.key == policy["raw_setup_key"]), None)
    if base_setup is None:
        raise ValueError("Unknown BMicro optical setup for raw reconstruction.")
    setup = copy.deepcopy(base_setup)
    temperature_text = str(policy["raw_calibration_temperature_C"]).strip()
    temperature = None if not temperature_text else float(temperature_text)
    if temperature is not None:
        if not np.isfinite(temperature) or not 1.6 <= temperature <= 59.8:
            raise ValueError("Calibration temperature is outside BMicro's methanol calibration range (1.6-59.8 C).")
        setup.set_temperature(temperature)
    rotation = int(policy["raw_rotation_quarters"])
    if rotation not in (0, 1, 2, 3):
        raise ValueError("Raw detector rotation must be 0, 1, 2, or 3.")
    path = Path(h5_path).resolve()
    stat = path.stat()
    signature = (str(path), stat.st_size, stat.st_mtime_ns, str(repetition),
                 setup.key, rotation, bool(policy["raw_reflect_vertical"]),
                 bool(policy["raw_reflect_horizontal"]), temperature)
    session = Session.get_instance()
    if (getattr(raw_bmicro_spectrum, "_signature", None) != signature or
        Path(getattr(getattr(session, "file", None), "path", "")).resolve() != path):
        session.set_file(path)
        evaluated_bmicro_spectrum._loaded_path = None
        session.set_current_repetition(str(repetition))
        session.set_setup(setup)
        session.set_rotation(rotation)
        session.set_reflection(vertically=bool(policy["raw_reflect_vertical"]),
                               horizontally=bool(policy["raw_reflect_horizontal"]))
        ExtractionController().find_points_all()
        controller = CalibrationController()
        for key in session.get_calib_keys():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                controller.find_peaks(key)
                controller.calibrate(key)
        raw_bmicro_spectrum._signature = signature
    else:
        session.set_current_repetition(str(repetition))
    controller = EvaluationController()
    spectra, times, _ = controller.extract_spectra(str(image_key))
    if spectra is None or not np.asarray(spectra).size:
        raise RuntimeError("BMicro could not extract a spectrum for this raw H5 pixel.")
    frequencies = session.calibration_model().get_frequencies_by_time(times)
    if frequencies is None or not np.asarray(frequencies).size:
        raise RuntimeError("Raw H5 calibration did not produce a frequency axis.")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
        signal = np.nanmean(np.asarray(spectra, dtype=float), axis=0)
    freq = np.asarray(frequencies[0], dtype=float) / 1e9
    if freq.shape != signal.shape:
        raise RuntimeError("Reconstructed frequency and spectrum lengths differ.")
    curves, br_fits, ray_fits = [], [], []
    all_br_fits, all_ray_fits = [], []
    def fit_windows(windows, label, color, target, all_target):
        for window in windows:
            in_window = ((freq >= window[0] / 1e9) &
                         (freq <= window[1] / 1e9) & np.isfinite(signal))
            if np.count_nonzero(in_window) < 5:
                continue
            try:
                frame_fits = controller.fit_spectra(spectra, frequencies, window)
            except (ValueError, RuntimeError, TypeError, IndexError):
                continue
            representative = None
            for frame_index, fit in enumerate(frame_fits):
                if fit is None or not np.all(np.isfinite(fit)):
                    continue
                center, width, amplitude, background = map(float, fit)
                if width <= 0 or amplitude <= 0:
                    continue
                fitted = {"window_Hz": tuple(float(v) for v in window),
                          "center_Hz": center, "fwhm_Hz": width,
                          "amplitude": amplitude, "background": background,
                          "frame_index": frame_index, "multi_peaks": []}
                all_target.append(fitted)
                if representative is None:
                    representative = fitted
            if representative is not None:
                target.append(representative)
                x = np.linspace(*window, 200)
                curves.append((x / 1e9,
                               lorentz(x, representative["center_Hz"],
                                       representative["fwhm_Hz"],
                                       representative["amplitude"]) + representative["background"],
                               label, color))
    fit_windows(br_windows, "Reconstructed Brillouin fit", "tab:red", br_fits, all_br_fits)
    fit_windows(ray_windows, "Reconstructed Rayleigh fit", "tab:purple", ray_fits, all_ray_fits)
    values = _reconstructed_map_values(all_br_fits, all_ray_fits)
    return {"frequency_GHz": freq, "spectrum": signal, "curves": curves,
            "values_GHz": values, "fit_regions": br_fits,
            "qc_frame_fits": all_br_fits,
            "qc_spectra": np.asarray(spectra, dtype=float),
            "qc_frequencies_GHz": np.asarray(frequencies, dtype=float) / 1e9,
            "brillouin_region_count": len(br_windows),
            "rayleigh_fit_count": len(ray_fits),
            "rayleigh_region_count": len(ray_windows),
            "qc_rayleigh_fits": all_ray_fits,
            "frame_count": len(spectra),
            "detector_frame": (session.get_payload_image(str(image_key), 0)
                               if include_detector else None),
            "fit_source": "raw_reconstruction",
            "reconstruction_setup": setup.name,
            "reconstruction_calibration_temperature_C": (
                temperature if temperature is not None else "setup default"),
            "reconstruction_rotation_quarters": rotation,
            "reconstruction_reflect_vertical": bool(policy["raw_reflect_vertical"]),
            "reconstruction_reflect_horizontal": bool(policy["raw_reflect_horizontal"]),
            "reconstruction_brillouin_windows_GHz": policy["raw_brillouin_windows_GHz"],
            "reconstruction_rayleigh_windows_GHz": policy["raw_rayleigh_windows_GHz"]}


def inspect_bmicro_spectrum(h5_path, image_key, repetition="0", policy=None,
                            include_detector=True):
    """Prefer the historical saved evaluation; reconstruct only if absent."""
    if bmicro_session_path(Path(h5_path)).is_file():
        return evaluated_bmicro_spectrum(h5_path, image_key, repetition,
                                         include_detector)
    return raw_bmicro_spectrum(h5_path, image_key, repetition, policy,
                              include_detector)


def spectral_qc_from_evaluation(evaluated, csv_shift, csv_width, policy,
                                mapping_inferred=False):
    """Classify a saved or reconstructed fit; soft criteria request review.

    The single-peak fit is tested because the suite's *_shift_f and
    *_peak_fwhm_f CSVs are BMicro's single-peak exports.
    """
    common, shift_only, width_only = [], [], []
    hard = []
    freq = np.asarray(evaluated["frequency_GHz"], dtype=float)
    signal = np.asarray(evaluated["spectrum"], dtype=float)
    fit_regions = evaluated.get("qc_frame_fits", evaluated.get("fit_regions", []))
    spectra = evaluated.get("qc_spectra")
    axes = evaluated.get("qc_frequencies_GHz")
    residual_ratios = []
    signal_to_residual = []
    local_snr = []
    local_sbr = []
    if not fit_regions:
        hard.append("No finite Brillouin single-peak fit")
    elif len(fit_regions) < evaluated.get("brillouin_region_count", len(fit_regions)):
        hard.append("At least one selected Brillouin fit is missing")
    if spectra is not None and len(fit_regions) < (
            len(spectra) * evaluated.get("brillouin_region_count", 0)):
        common.append("At least one frame lacks a Brillouin fit")
    for fit in fit_regions:
        if spectra is not None:
            frame_index = fit["frame_index"]
            if frame_index >= len(spectra) or len(axes) not in (1, len(spectra)):
                common.append("Frame spectrum and fit cannot be paired")
                continue
            signal = spectra[frame_index]
            freq = axes[0 if len(axes) == 1 else frame_index]
            if signal.shape != freq.shape:
                common.append("Frame spectrum and frequency axis lengths differ")
                continue
        lo, hi = sorted(np.asarray(fit["window_Hz"], dtype=float) / 1e9)
        center = fit["center_Hz"] / 1e9
        fwhm = fit["fwhm_Hz"] / 1e9
        amp = fit["amplitude"]
        bg = fit["background"]
        if not np.all(np.isfinite((lo, hi, center, fwhm, amp, bg))):
            hard.append("Non-finite Brillouin fit parameter")
            continue
        if fwhm <= 0 or amp <= 0 or not lo < center < hi:
            hard.append("Brillouin fit has nonpositive width/amplitude or center outside its window")
            continue
        in_region = (freq >= lo) & (freq <= hi) & np.isfinite(signal)
        if in_region.sum() < 5:
            common.append("Too few measured points in the fit window")
            continue
        from bmlab.fits import lorentz
        predicted = lorentz(freq[in_region] * 1e9, fit["center_Hz"],
                            fit["fwhm_Hz"], amp) + bg
        rms = float(np.sqrt(np.mean((signal[in_region] - predicted) ** 2)))
        if not np.isfinite(rms):
            common.append("Fit residual cannot be evaluated")
            continue
        residual_ratios.append(rms / amp)
        signal_to_residual.append(amp / max(rms, np.finfo(float).eps))
        spacing = float(np.median(np.diff(np.sort(freq[in_region]))))
        residual = signal[in_region] - predicted
        sideband = np.abs(freq[in_region] - center) > max(fwhm, 2 * spacing)
        if np.count_nonzero(sideband) >= 5:
            side = residual[sideband]
            noise = float(1.4826 * np.median(np.abs(side - np.median(side))))
            if np.isfinite(noise) and noise > 0:
                local_snr.append(amp / noise)
        if bg > 0:
            local_sbr.append(amp / bg)
        if min(center - lo, hi - center) <= max(fwhm / 2, 2 * spacing):
            common.append("Brillouin fit center is near a fit-window boundary")
        if fwhm >= 0.8 * (hi - lo):
            width_only.append("Fitted linewidth approaches the fit-window width")
        multi = [(fit["center_Hz"], fit["fwhm_Hz"])] + [
            (c, w) for c, w in fit.get("multi_peaks", [])
            if np.isfinite(c) and np.isfinite(w) and w > 0]
        if len(multi) >= 2:
            ordered = sorted(multi)
            if any((right[0] - left[0]) < max(left[1], right[1])
                   for left, right in zip(ordered, ordered[1:])):
                common.append("Multi-peak components overlap within their FWHM")
    rayleigh_fits = evaluated.get("qc_rayleigh_fits", [])
    expected_rayleigh = int(evaluated.get("rayleigh_region_count", 0))
    frame_count = len(spectra) if spectra is not None else 1
    rayleigh_residual_ratios = []
    rayleigh_signal_to_residual = []
    if evaluated.get("rayleigh_fit_count", 0) == 0:
        shift_only.append("No finite Rayleigh fit for shift reference")
    if expected_rayleigh and len(rayleigh_fits) < expected_rayleigh * frame_count:
        shift_only.append("One or more selected Rayleigh peaks lack a fit")
    if not rayleigh_fits:
        shift_only.append("Rayleigh fit quality cannot be checked")
    for fit in rayleigh_fits:
        ray_signal = np.asarray(evaluated["spectrum"], dtype=float)
        ray_freq = np.asarray(evaluated["frequency_GHz"], dtype=float)
        if spectra is not None:
            frame_index = fit.get("frame_index", 0)
            if frame_index >= len(spectra) or len(axes) not in (1, len(spectra)):
                shift_only.append("Rayleigh frame spectrum and fit cannot be paired")
                continue
            ray_signal = np.asarray(spectra[frame_index], dtype=float)
            ray_freq = np.asarray(axes[0 if len(axes) == 1 else frame_index], dtype=float)
        if ray_signal.shape != ray_freq.shape:
            shift_only.append("Rayleigh spectrum and frequency axis lengths differ")
            continue
        lo, hi = sorted(np.asarray(fit["window_Hz"], dtype=float) / 1e9)
        center = float(fit["center_Hz"]) / 1e9
        fwhm = float(fit["fwhm_Hz"]) / 1e9
        amp = float(fit["amplitude"])
        bg = float(fit["background"])
        if not np.all(np.isfinite((lo, hi, center, fwhm, amp, bg))) or (
                fwhm <= 0 or amp <= 0 or not lo < center < hi):
            shift_only.append("Rayleigh fit is nonphysical or outside its fit window")
            continue
        in_region = (ray_freq >= lo) & (ray_freq <= hi) & np.isfinite(ray_signal)
        if in_region.sum() < 5:
            shift_only.append("Too few measured Rayleigh points in the fit window")
            continue
        from bmlab.fits import lorentz
        predicted = lorentz(ray_freq[in_region] * 1e9, fit["center_Hz"],
                            fit["fwhm_Hz"], amp) + bg
        rms = float(np.sqrt(np.mean((ray_signal[in_region] - predicted) ** 2)))
        if not np.isfinite(rms):
            shift_only.append("Rayleigh fit residual cannot be evaluated")
            continue
        rayleigh_residual_ratios.append(rms / amp)
        rayleigh_signal_to_residual.append(amp / max(rms, np.finfo(float).eps))
        spacing = float(np.median(np.diff(np.sort(ray_freq[in_region]))))
        if min(center - lo, hi - center) <= max(fwhm / 2, 2 * spacing):
            shift_only.append("Rayleigh fit center is near a window boundary")
        if fwhm >= 0.8 * (hi - lo):
            shift_only.append("Rayleigh fit width approaches its window width")
    if rayleigh_residual_ratios and max(rayleigh_residual_ratios) > policy["maximum_relative_rmse"]:
        shift_only.append("Large Rayleigh fit residual relative to peak amplitude")
    if rayleigh_signal_to_residual and min(rayleigh_signal_to_residual) < policy["minimum_signal_to_residual"]:
        shift_only.append("Low Rayleigh peak-to-residual ratio")
    if residual_ratios and max(residual_ratios) > policy["maximum_relative_rmse"]:
        common.append("Large Brillouin fit residual relative to peak amplitude")
    if signal_to_residual and min(signal_to_residual) < policy["minimum_signal_to_residual"]:
        common.append("Low peak-to-residual ratio")
    if not residual_ratios:
        common.append("Brillouin fit residual was not measured")
    if mapping_inferred:
        common.append("CSV-to-H5 pixel mapping is inferred, not verified")
    reconstructed = evaluated.get("fit_source") == "raw_reconstruction"
    provenance_note = ("Diagnostic fit reconstructed from raw H5; original BMicro fit settings "
                       "are unavailable" if reconstructed else "Saved BMicro evaluation")
    missing_shift = reconstructed and "shift" not in evaluated.get("values_GHz", {})
    missing_width = reconstructed and "width" not in evaluated.get("values_GHz", {})
    invalid_shift_csv = (csv_shift is None or not np.isfinite(csv_shift) or csv_shift <= 0)
    invalid_width_csv = (csv_width is not None and
                         (not np.isfinite(csv_width) or csv_width <= 0))
    csv_fit_differences = {}
    csv_fit_alerts = {}
    for metric, csv_value, reasons in (("shift", csv_shift, shift_only),
                                       ("width", csv_width, width_only)):
        if csv_value is None:
            if metric == "shift":
                reasons.append("CSV shift value is missing")
            continue
        fitted = evaluated.get("values_GHz", {}).get(metric)
        if fitted is None or not np.isfinite(fitted):
            reasons.append(f"Fitted {metric} value is missing")
        elif np.isfinite(csv_value):
            difference = float(csv_value) - fitted
            alert = abs(difference) > policy["maximum_map_disagreement_GHz"]
            csv_fit_differences[metric] = difference
            csv_fit_alerts[metric] = alert
            if alert and not reconstructed:
                reasons.append(f"CSV and saved BMicro {metric} values disagree")
        if not np.isfinite(csv_value) or csv_value <= 0:
            reasons.append(f"CSV {metric} value must be finite and positive")
    record = {
        "shift_auto_status": ("rejected" if hard or missing_shift or invalid_shift_csv else
                              "review" if common or shift_only else "accepted"),
        "width_auto_status": ("not_applicable" if csv_width is None else
                              "rejected" if hard or missing_width or invalid_width_csv else
                              "review" if common or width_only else "accepted"),
        "shift_reasons": "; ".join(dict.fromkeys(
            hard + (["No reconstructed Brillouin/Rayleigh shift"] if missing_shift else [])
            + common + shift_only)),
        "width_reasons": "; ".join(dict.fromkeys(
            hard + (["No reconstructed Brillouin linewidth"] if missing_width else [])
            + common + width_only)),
        "relative_rmse_max": max(residual_ratios) if residual_ratios else None,
        "peak_to_residual_min": min(signal_to_residual) if signal_to_residual else None,
        "brillouin_local_snr_min": min(local_snr) if local_snr else None,
        "brillouin_fit_amplitude_to_background_min": (
            min(local_sbr) if local_sbr else None),
        "hard_invalid": bool(hard or missing_shift or missing_width or
                             invalid_shift_csv or invalid_width_csv),
        "shift_hard_invalid": bool(hard or missing_shift or invalid_shift_csv),
        "width_hard_invalid": bool(hard or missing_width or invalid_width_csv),
        "rayleigh_fit_count": evaluated.get("rayleigh_fit_count", 0),
        "rayleigh_expected_count": expected_rayleigh,
        "rayleigh_relative_rmse_max": (max(rayleigh_residual_ratios)
                                       if rayleigh_residual_ratios else None),
        "rayleigh_peak_to_residual_min": (min(rayleigh_signal_to_residual)
                                          if rayleigh_signal_to_residual else None),
        "fit_source": evaluated.get("fit_source", "saved_evaluation"),
        "fit_provenance_note": provenance_note,
        "source_correspondence_verified": bool(not mapping_inferred and not reconstructed),
        "qc_rule_version": SPECTRAL_QC_RULE_VERSION,
        "csv_shift_minus_fit_GHz": csv_fit_differences.get("shift"),
        "csv_width_minus_fit_GHz": csv_fit_differences.get("width"),
        "csv_shift_difference_alert": csv_fit_alerts.get("shift", False),
        "csv_width_difference_alert": csv_fit_alerts.get("width", False),
        "reconstructed_shift_GHz": (evaluated.get("values_GHz", {}).get("shift")
                                    if reconstructed else None),
        "reconstructed_width_GHz": (evaluated.get("values_GHz", {}).get("width")
                                    if reconstructed else None),
    }
    record["shift_status"] = record["shift_auto_status"]
    record["width_status"] = record["width_auto_status"]
    return record


def raw_csv_inference_ready(policy, fit_source):
    """A new fit can screen quality without authenticating historical CSV values."""
    return (fit_source != "raw_reconstruction" or
            (bool(policy.get("raw_csv_provenance_confirmed", False)) and
             bool(policy.get("orientation_confirmed", False))))


def raw_csv_alert_rows(records):
    """List raw-fit/CSV alerts, largest numerical difference first."""
    alerts = []
    for record in records.values():
        if record.get("fit_source") != "raw_reconstruction":
            continue
        if not (record.get("csv_shift_difference_alert") or
                record.get("csv_width_difference_alert")):
            continue
        alerts.append(record)
    def magnitude(record):
        values = (record.get("csv_shift_minus_fit_GHz"),
                  record.get("csv_width_minus_fit_GHz"))
        return max((abs(float(value)) for value in values
                    if value is not None and np.isfinite(value)), default=0.0)
    return sorted(alerts, key=magnitude, reverse=True)


def raw_csv_report_provenance_ready(rows, pixel_audit, policy_audit):
    """Recheck raw-H5 CSV provenance when reports read previously exported files."""
    if rows.empty or "sample" not in rows:
        return True, ""
    report_samples = set(rows["sample"].astype(str))
    raw_samples = set()
    for table, source_col in ((rows, "qc_fit_source"),
                              (pixel_audit, "fit_source")):
        if not table.empty and {"sample", source_col} <= set(table):
            raw_samples.update(table.loc[
                table[source_col].astype(str).eq("raw_reconstruction"),
                "sample"].astype(str))
    raw_samples &= report_samples
    if not raw_samples:
        return True, ""
    unconfirmed = []
    outdated = []
    for sample in sorted(raw_samples):
        summary = (rows.loc[rows["sample"].astype(str).eq(sample)]
                   if "sample" in rows else pd.DataFrame())
        if not summary.empty and "qc_raw_csv_provenance_confirmed" in summary:
            confirmed = summary["qc_raw_csv_provenance_confirmed"].astype(
                str).str.lower().eq("true").all()
        else:
            policy = (policy_audit.loc[policy_audit["sample"].astype(str).eq(sample)]
                      if {"sample", "raw_csv_provenance_confirmed"} <= set(policy_audit)
                      else pd.DataFrame())
            confirmed = (not policy.empty and
                         policy["raw_csv_provenance_confirmed"].astype(
                             str).str.lower().eq("true").all())
        if not confirmed:
            unconfirmed.append(sample)
        audit = (pixel_audit.loc[pixel_audit["sample"].astype(str).eq(sample)]
                 if not pixel_audit.empty and "sample" in pixel_audit
                 else pd.DataFrame())
        versions = (pd.to_numeric(audit["qc_rule_version"], errors="coerce")
                    if "qc_rule_version" in audit else pd.Series(dtype=float))
        if (audit.empty or versions.empty or
                not versions.eq(SPECTRAL_QC_RULE_VERSION).all()):
            outdated.append(sample)
    if unconfirmed:
        return False, ("Raw-H5 fit QC does not verify historical CSV values; "
                       "CSV provenance is unconfirmed for: " + ", ".join(unconfirmed))
    if outdated:
        return False, ("Raw-H5 QC results use older or missing fit checks; "
                       "rerun Auto QC and export again for: " + ", ".join(outdated))
    return True, ""


def qc_policy_requires_rescan(old_policy, new_policy):
    """Provenance confirmation changes inference, not pixel-level fit decisions."""
    return any(new_policy.get(key) != old_policy.get(key)
               for key in set(new_policy) | set(old_policy)
               if key not in ("raw_csv_provenance_confirmed", "orientation_evidence",
                              "include_review_descriptive", "minimum_roi_coverage"))


def manual_spectral_qc_decision(record, metric, decision, reason):
    """Store a reversible, reasoned decision; hard-invalid fits cannot pass."""
    from datetime import datetime, timezone
    if metric not in ("shift", "width") or decision not in ("accepted", "review", "rejected"):
        raise ValueError("Choose shift/width and accepted/review/rejected.")
    if record.get(f"{metric}_auto_status") == "not_applicable":
        raise ValueError(f"No {metric} measurement is available.")
    if decision == "accepted" and record.get(f"{metric}_auto_status") in ("rejected", "unverified"):
        raise ValueError("A missing or invalid fit cannot be accepted manually.")
    if decision == "accepted" and record.get("source_correspondence_verified") is False:
        raise ValueError("Verify CSV/H5 source-pixel correspondence before accepting a pixel.")
    updated = dict(record)
    updated[f"{metric}_status"] = decision
    updated[f"{metric}_manual_reason"] = str(reason).strip()
    updated[f"{metric}_manual_at_utc"] = datetime.now(timezone.utc).isoformat()
    return updated


def spectral_qc_effective_status(record, metric, policy=None):
    """Report fit QC; CSV provenance is audited separately for inference."""
    status = record.get(f"{metric}_status", "unverified")
    if policy is None:
        return status
    if record.get("qc_rule_version") != SPECTRAL_QC_RULE_VERSION:
        return "unverified"
    if record.get(f"{metric}_hard_invalid"):
        return "rejected"
    return status


def spectral_qc_mask(id_map, records, metric, policy=None):
    """Return fit-screened pixels, optionally including review for description."""
    ids = np.asarray(id_map, dtype=np.int64)
    if ids.size == 0:
        return np.zeros(ids.shape, dtype=bool)
    lookup = np.zeros(max(int(ids.max()) + 1, 1), dtype=bool)
    for key, record in records.items():
        source_id = int(key)
        status = spectral_qc_effective_status(record, metric, policy)
        include_review = bool((policy or {}).get("include_review_descriptive"))
        if (0 <= source_id < lookup.size and
                (status == "accepted" or (status == "review" and include_review))):
            lookup[source_id] = True
    return (ids >= 0) & lookup[np.clip(ids, 0, max(lookup.size - 1, 0))]


def spectral_qc_then_outliers(matrix, id_map, records, metric, filter_fn,
                              filter_params, *, required=False, roi_mask=None,
                              policy=None):
    """Apply spectral eligibility before computing numerical outlier limits."""
    if matrix is None:
        return None
    values = np.asarray(matrix, dtype=float).copy()
    if required:
        if id_map is None or np.asarray(id_map).shape != values.shape:
            values[:] = np.nan
        else:
            values[~spectral_qc_mask(id_map, records, metric, policy)] = np.nan
    if roi_mask is None:
        return filter_fn(values, **filter_params)[0]
    selected = np.asarray(roi_mask, dtype=bool)
    if selected.shape != values.shape:
        raise ValueError("ROI mask and source map must have the same shape.")
    filtered = np.full(values.shape, np.nan)
    if selected.any():
        filtered[selected] = filter_fn(values[selected], **filter_params)[0]
    return filtered


def spectral_qc_counts(mask, id_map, records, metric, policy=None):
    """Count source pixels once, including uninspected/reviewed pixels."""
    ids = np.asarray(id_map, dtype=np.int64)
    selected = np.asarray(mask, dtype=bool)
    if ids.shape != selected.shape:
        return {key: 0 for key in ("selected", "accepted", "review", "rejected", "unverified")}
    unique = np.unique(ids[selected & (ids >= 0)])
    counts = {key: 0 for key in ("accepted", "review", "rejected", "unverified")}
    for source_id in unique:
        status = spectral_qc_effective_status(
            records.get(str(int(source_id)), {}), metric, policy)
        counts[status if status in counts else "unverified"] += 1
    return {"selected": int(unique.size), **counts}


def build_roi_qc_tables(rois, id_map, records, policy, source_maps,
                        displayed_maps, filtered_maps, *, qc_required,
                        sample, outlier_method):
    """Audit one acquired source pixel per ROI and outcome, using export masks."""
    ids = np.asarray(id_map, dtype=np.int64)
    columns = ("accepted", "review", "rejected", "unverified")
    details, summaries, reasons = [], [], []
    for roi in rois:
        label = str(roi.get("roi_name") or roi.get("zone") or "unlabelled")
        roi_id = ";".join(map(str, roi.get("source_roi_ids", [roi.get("id", "")])))
        selected = collapse_mask_by_source_id(roi["mask"], ids)
        rr, cc = np.nonzero(selected & (ids >= 0))
        source_ids = ids[rr, cc]
        total = len(source_ids)
        for outcome in ("shift", "width"):
            source = source_maps.get(outcome)
            display = displayed_maps.get(outcome)
            filtered = filtered_maps.get(outcome, {}).get(roi_id)
            if source is None or display is None or filtered is None:
                continue
            counts = {key: 0 for key in columns}
            before_iqr = accepted_before_iqr = outliers = retained = missing = 0
            retained_values = []
            reason_counts = {}
            for row, col, source_id in zip(rr, cc, source_ids):
                record = records.get(str(int(source_id)), {})
                status = spectral_qc_effective_status(record, outcome, policy)
                status = status if status in counts else "unverified"
                counts[status] += 1
                source_row, source_col = divmod(int(source_id), source.shape[1])
                csv_value = float(source[source_row, source_col])
                display_value = float(display[row, col])
                final_value = float(filtered[row, col])
                eligible_pixel = (status == "accepted" or
                                  (status == "review" and policy.get("include_review_descriptive"))) \
                    if qc_required else True
                pre = eligible_pixel and np.isfinite(display_value)
                keep = pre and np.isfinite(final_value)
                if pre:
                    before_iqr += 1
                    if status == "accepted":
                        accepted_before_iqr += 1
                if pre and not keep:
                    outliers += 1
                if keep:
                    retained += 1
                    retained_values.append(final_value)
                if eligible_pixel and not np.isfinite(display_value):
                    missing += 1
                reason_text = str(record.get(f"{outcome}_reasons", ""))
                if status in ("review", "rejected", "unverified"):
                    for reason in {piece.strip() for piece in reason_text.split(";") if piece.strip()} or {
                            "Not processed" if status == "unverified" else "No reason recorded"}:
                        reason_counts[(status, reason)] = reason_counts.get((status, reason), 0) + 1
                details.append({
                    "sample": sample, "ROI": roi_id, "roi_name": label, "outcome": outcome,
                    "source_id": int(source_id), "source_csv_row": source_row,
                    "source_csv_col": source_col, "qc_status": status,
                    "qc_reason": reason_text, "original_csv_GHz": csv_value,
                    "display_value_GHz": display_value,
                    "before_IQR": bool(pre), "IQR_excluded": bool(pre and not keep),
                    "final_included": bool(keep),
                    "final_value_GHz": final_value if keep else np.nan,
                    "manual_reason": record.get(f"{outcome}_manual_reason", ""),
                    "peak_to_fit_residual": record.get("peak_to_residual_min", np.nan),
                    "local_brillouin_snr": record.get("brillouin_local_snr_min", np.nan),
                    "fit_amplitude_to_background": record.get(
                        "brillouin_fit_amplitude_to_background_min", np.nan),
                    "diagnostic_fit_minus_csv_GHz": (
                        -record.get(f"csv_{outcome}_minus_fit_GHz")
                        if record.get(f"csv_{outcome}_minus_fit_GHz") is not None else np.nan),
                    "diagnostic_fit_difference_alert": record.get(
                        f"csv_{outcome}_difference_alert", False),
                    "source_correspondence_verified": record.get(
                        "source_correspondence_verified", False),
                })
            for (status, reason), count in sorted(reason_counts.items()):
                reasons.append({"sample": sample, "ROI": roi_id, "roi_name": label,
                                "outcome": outcome, "qc_status": status,
                                "reason": reason, "pixel_count": count})
            coverage = 100.0 * counts["accepted"] / total if total else 0.0
            minimum = 100.0 * float(policy.get("minimum_roi_coverage", 0.70))
            ineligible = []
            if not qc_required:
                ineligible.append("CSV-only descriptive preview; spectral QC not required")
            if policy.get("include_review_descriptive"):
                ineligible.append("Suspect pixels included for exploratory description")
            if not policy.get("confirmed"):
                ineligible.append("QC settings not confirmed")
            if not policy.get("orientation_confirmed"):
                ineligible.append("CSV/H5 source-pixel correspondence not verified")
            if records and any(record.get("fit_source") == "raw_reconstruction"
                               for record in records.values()) and not policy.get(
                                   "raw_csv_provenance_confirmed"):
                ineligible.append("Original CSV fit provenance not confirmed")
            if not counts["accepted"]:
                ineligible.append("No accepted source pixels")
            if coverage < minimum:
                ineligible.append("Accepted QC coverage below selected threshold")
            if not retained:
                ineligible.append("No finite retained measurements")
            stats = _summary_values(retained_values)
            summaries.append({
                "sample": sample, "ROI": roi_id, "roi_name": label, "outcome": outcome,
                "selected_unique_source_pixels": total,
                "processed_pixels": total - counts["unverified"],
                "processed_pct": 100.0 * (total - counts["unverified"]) / total if total else 0.0,
                **{f"{key}_pixels": counts[key] for key in columns},
                **{f"{key}_pct": 100.0 * counts[key] / total if total else 0.0
                   for key in columns},
                "accepted_qc_coverage_pct": coverage,
                "spectral_qc_excluded_pixels": total - counts["accepted"] if qc_required else 0,
                "accepted_finite_before_IQR": accepted_before_iqr,
                "qc_eligible_finite_before_IQR": before_iqr,
                "missing_measurement_after_QC": missing,
                "IQR_excluded_pixels": outliers,
                "final_retained_pixels": retained,
                "final_retained_pct": 100.0 * retained / total if total else 0.0,
                "mean_GHz": stats["mean"], "median_GHz": stats["median"],
                "SD_GHz": stats["sd"], "IQR_GHz": stats["iqr"],
                "minimum_roi_qc_coverage_pct": minimum,
                "roi_qc_eligible": not ineligible,
                "ineligibility_reasons": "; ".join(ineligible),
                "outlier_method": outlier_method,
            })
    return (pd.DataFrame(summaries), pd.DataFrame(details), pd.DataFrame(reasons))


def write_roi_qc_report(path, summary, pixels, reasons, settings):
    """Write the same auditable tables from GUI or non-interactive checks."""
    path = Path(path)
    eligibility = (summary[["sample", "ROI", "roi_name", "outcome",
                            "roi_qc_eligible", "ineligibility_reasons"]]
                   if not summary.empty else pd.DataFrame())
    tables = {"ROI_QC_Summary": summary, "Pixel_QC_Details": pixels,
              "QC_Reason_Breakdown": reasons,
              "Statistical_Eligibility": eligibility,
              "Analysis_Settings": pd.DataFrame([settings])}
    if path.suffix.lower() == ".csv":
        outputs = []
        stem = path.with_suffix("")
        for sheet, frame in tables.items():
            target = stem.with_name(f"{stem.name}_{sheet}.csv")
            frame.to_csv(target, index=False)
            outputs.append(target)
        return outputs
    if path.suffix.lower() != ".xlsx":
        raise ValueError("ROI QC report path must end in .xlsx or .csv")
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for sheet, frame in tables.items():
            frame.to_excel(writer, sheet_name=sheet, index=False)
    return [path]


def spectral_qc_inference_ready(rows, metric):
    """Require an explicit QC pass for every measured non-reference ROI."""
    value_col = f"{metric}_analysis_value"
    if value_col not in rows or not pd.to_numeric(rows[value_col], errors="coerce").notna().any():
        return False, f"No finite {metric} analysis values are available after QC and normalization."
    required = ("spectral_qc_mode", f"qc_{metric}_ready",
                f"qc_{metric}_selected", f"qc_{metric}_accepted")
    if any(col not in rows for col in required):
        return False, "Legacy or CSV-only summary has no auditable spectral QC."
    relevant = rows
    passed = (pd.to_numeric(relevant[value_col], errors="coerce").notna() &
              relevant["spectral_qc_mode"].astype(str).eq("require") &
              relevant[f"qc_{metric}_ready"].astype(str).str.lower().eq("true") &
              pd.to_numeric(relevant[f"qc_{metric}_selected"], errors="coerce").gt(0) &
              pd.to_numeric(relevant[f"qc_{metric}_accepted"], errors="coerce").gt(0))
    if not passed.all():
        return False, (f"{int((~passed).sum())} {metric} ROI row(s) lack confirmed "
                       "spectral QC or minimum accepted-pixel coverage.")
    return True, "All contributing ROIs passed confirmed spectral QC."


def collapse_mask_by_source_id(mask, id_map):
    """
    Keep exactly one selected display pixel per original Brillouin measurement.

    For every measurement touched by the ROI, the selected display pixel that
    is closest to the centre of that measurement's display block is kept.
    Works for plain resizing and after an affine warp.
    """
    mask = np.asarray(mask, dtype=bool)
    if id_map is None or np.asarray(id_map).shape != mask.shape:
        return mask
    id_map = np.asarray(id_map)
    sel = mask & (id_map >= 0)
    out = np.zeros_like(mask, dtype=bool)
    if not sel.any():
        return out
    rr, cc = np.nonzero(id_map >= 0)
    ids_all = id_map[rr, cc]
    n = int(ids_all.max()) + 1
    cnt = np.maximum(np.bincount(ids_all, minlength=n), 1).astype(float)
    cy = np.bincount(ids_all, weights=rr, minlength=n) / cnt
    cx = np.bincount(ids_all, weights=cc, minlength=n) / cnt
    sr, sc = np.nonzero(sel)
    sid = id_map[sr, sc]
    d2 = (sr - cy[sid]) ** 2 + (sc - cx[sid]) ** 2
    order = np.lexsort((d2, sid))
    sid_sorted = sid[order]
    first = np.ones(order.size, dtype=bool)
    first[1:] = sid_sorted[1:] != sid_sorted[:-1]
    keep = order[first]
    out[sr[keep], sc[keep]] = True
    return out


def _roi_group_key(roi):
    metadata = ("line_name", "treatment", "sample_id", "image_id", "root_area")
    label = str(roi.get("roi_name") or roi.get("zone") or "unlabelled").strip()
    label = " ".join(label.split()) or "unlabelled"
    key = (label.casefold(), *(str(roi.get(field, "")).strip().casefold()
                              for field in metadata))
    if label.casefold() == "unlabelled":
        key += (roi.get("id"),)
    return key, label


def group_rois_by_label(rois, source_id_map=None):
    """Treat same-labeled pieces of one specimen as one source-pixel ROI."""
    groups = []
    positions = {}
    for roi in rois:
        key, label = _roi_group_key(roi)
        mask = np.asarray(roi["mask"], dtype=bool)
        if key not in positions:
            positions[key] = len(groups)
            groups.append({**roi, "zone": label, "roi_name": label,
                           "mask": mask.copy(), "source_roi_ids": [roi["id"]],
                           "roi_pieces": 1})
        else:
            group = groups[positions[key]]
            if group["mask"].shape != mask.shape:
                raise ValueError("Same-label ROI pieces have different image grids.")
            group["mask"] |= mask
            group["source_roi_ids"].append(roi["id"])
            group["roi_pieces"] += 1
    for group in groups:
        group["mask"] = collapse_mask_by_source_id(group["mask"], source_id_map)
        group["n_pixels"] = int(group["mask"].sum())
    return groups


def roi_distribution_values(display_map, analysis_map, mask, id_map=None,
                            qc_required=False):
    """One plotted value per source pixel, separating analysis from display-only data."""
    selected = collapse_mask_by_source_id(mask, id_map)
    if (np.asarray(display_map).shape != selected.shape or
            np.asarray(analysis_map).shape != selected.shape):
        raise ValueError("ROI and distribution maps must share a display grid.")
    displayed = np.asarray(display_map, dtype=float)[selected]
    analyzed = np.asarray(analysis_map, dtype=float)[selected]
    if not qc_required:
        return np.array([], dtype=float), analyzed[np.isfinite(analyzed)]
    included = analyzed[np.isfinite(analyzed)]
    excluded = (displayed[np.isfinite(displayed) & ~np.isfinite(analyzed)]
                if qc_required else np.array([], dtype=float))
    return included, excluded


def roi_distribution_summary(used, excluded, primary_stat, qc_required,
                             selected_count=None):
    """Label the plotted median/mean without promoting excluded pixels to analysis."""
    used = np.asarray(used, dtype=float)
    excluded = np.asarray(excluded, dtype=float)
    values = used if used.size else excluded
    if not values.size:
        return (f"No finite plotted values  n=0/{selected_count}"
                if selected_count is not None else "No finite plotted values")
    summary = _summary_values(values)
    center = _primary_from_summary(summary, primary_stat)
    sd_text = f"{summary['sd']:.4f}" if values.size > 1 else "n/a"
    basis = "QC" if used.size and qc_required else "display only"
    count_text = (str(values.size) if selected_count is None else
                  f"{values.size}/{selected_count}")
    label = (f"{basis} {primary_stat}={center:.4f}  "
             f"SD={sd_text}  n={count_text}")
    if used.size and excluded.size:
        label += f"  ({excluded.size} preview)"
    if selected_count is not None:
        hidden = max(0, selected_count - used.size - excluded.size)
        if hidden:
            label += f"  ({hidden} unplotted)"
    return label


def _roi_pixel_table(mask, shift_map, width_map=None, id_map=None, csv_shape=None):
    """
    Build one export row per ROI pixel.

    The row/col entries are integer pixel indices.  x_center_px and y_center_px
    are the pixel-center coordinates used by imshow/ROI drawing.
    """
    clean = _canonical_roi_mask(mask, shift_map)
    rows, cols = np.where(clean)
    data = {
        "row": rows.astype(int),
        "col": cols.astype(int),
        "x_center_px": cols.astype(float),
        "y_center_px": rows.astype(float),
        "Brillouin_shift_GHz": shift_map[rows, cols].astype(float),
    }
    if (id_map is not None and csv_shape is not None
            and np.asarray(id_map).shape == clean.shape):
        sid = np.asarray(id_map)[rows, cols]
        n_csv_cols = int(csv_shape[1])
        data["source_csv_row"] = np.where(sid >= 0, sid // n_csv_cols, -1).astype(int)
        data["source_csv_col"] = np.where(sid >= 0, sid % n_csv_cols, -1).astype(int)
    if width_map is not None and width_map.shape == shift_map.shape:
        width_vals = width_map[rows, cols].astype(float)
        data["Brillouin_width_GHz"] = width_vals
    return pd.DataFrame(data)


def _summary_values(vals):
    vals = np.asarray(vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return {
            "n": 0, "mean": np.nan, "median": np.nan, "sd": np.nan,
            "iqr": np.nan, "sem": np.nan,
        }
    q1, q3 = np.percentile(vals, [25, 75])
    sd = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
    return {
        "n": int(vals.size),
        "mean": float(np.mean(vals)),
        "median": float(np.median(vals)),
        "sd": sd,
        "iqr": float(q3 - q1),
        "sem": float(sd / np.sqrt(vals.size)) if vals.size else np.nan,
    }


def _primary_from_summary(summary: dict, primary_stat: str):
    key = "mean" if str(primary_stat).lower() == "mean" else "median"
    return summary.get(key, np.nan)


def _parse_order_text(text) -> list[str]:
    """Parse comma/semicolon/pipe separated plot order text."""
    if text is None:
        return []
    parts = re.split(r"[,;|]\s*|\n+", str(text))
    out = []
    for part in parts:
        item = part.strip()
        if item and item not in out:
            out.append(item)
    return out


def _order_values(values, preferred=None, control_first=False) -> list[str]:
    """Return unique string values, respecting user order and keeping controls first."""
    seen = []
    for val in values:
        if pd.isna(val):
            continue
        item = str(val).strip()
        if item and item not in seen:
            seen.append(item)
    preferred = _parse_order_text(preferred)
    ordered = []
    lower_to_value = {v.lower(): v for v in seen}
    control_words = ("control", "ctrl", "cont")
    for pref in preferred:
        match = lower_to_value.get(pref.lower())
        if match is None and pref.lower() in control_words:
            for candidate in seen:
                if candidate not in ordered and any(word in candidate.lower() for word in control_words):
                    match = candidate
                    break
        if match is not None and match not in ordered:
            ordered.append(match)
    remaining = [v for v in seen if v not in ordered]
    if control_first:
        controls = [
            v for v in remaining
            if any(word in v.lower() for word in control_words)
        ]
        others = [v for v in remaining if v not in controls]
        remaining = controls + others
    return ordered + remaining


def _normality_result(vals):
    vals = np.asarray(vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size < 3:
        return "too_small", np.nan, False
    if np.ptp(vals) == 0:
        return "constant_values", np.nan, False
    try:
        if vals.size <= 5000:
            stat, p = scipy_stats.shapiro(vals)
            method = "Shapiro-Wilk"
        else:
            stat, p = scipy_stats.normaltest(vals)
            method = "D'Agostino K2"
        return method, float(p), bool(p >= 0.05)
    except Exception:
        return "failed", np.nan, False


def _p_to_stars(p):
    if not np.isfinite(p):
        return "n/a"
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


# ═══════════════════════════════════════════════════════════════════════════════
# Data loading and geometry utilities
# ═══════════════════════════════════════════════════════════════════════════════

def load_numeric_matrix(csv_file, skiprows=2):
    """Load a numeric matrix from a CSV-like file (TAB or comma/auto)."""
    meta = {"path": str(csv_file)}
    try:
        df = pd.read_csv(csv_file, sep="\t", header=None, skiprows=skiprows)
        if df.shape[1] > 1:
            df2 = df.dropna(how="all", axis=0).dropna(how="all", axis=1)
            print(f"[INFO] TAB matrix {df2.shape}")
            return df2.to_numpy(dtype=float), meta
    except Exception:
        pass
    df  = pd.read_csv(csv_file, sep=None, engine="python",
                      header=None, skiprows=skiprows)
    df2 = df.dropna(how="all", axis=0).dropna(how="all", axis=1)
    print(f"[INFO] Matrix {df2.shape}")
    return df2.to_numpy(dtype=float), meta


def align_matrix_to_image(m, img_shape):
    """Resize / transpose matrix so it matches img_shape[:2] = (H, W)."""
    h, w   = img_shape[:2]
    mh, mw = m.shape
    info   = {"transposed": False, "resampled": False}
    if (mh, mw) != (h, w) and (mw, mh) == (h, w):
        m = m.T; mh, mw = m.shape; info["transposed"] = True
    if (mh, mw) != (h, w):
        y_idx = np.linspace(0, mh - 1, h).astype(int)
        x_idx = np.linspace(0, mw - 1, w).astype(int)
        m     = m[np.ix_(y_idx, x_idx)]
        info["resampled"] = True
        print(f"[WARN] Resampled matrix to {h}×{w}")
    return m.astype(float), info


def warp_matrix_to_bf(pairs, img_shape, M_raw, flip_lr, order=0):
    """
    Compute an affine warp from ≥3 landmark pairs and apply to M_raw.
    pairs = [((x_bf, y_bf), (x_m, y_m)), ...]
    Returns a warped matrix with shape == img_shape[:2].
    order=0 (default) uses nearest-neighbour sampling, so every warped display
    pixel carries an unmodified original measurement; order=1 (bilinear) is
    kept only for display experiments.
    """
    M_base, _ = align_matrix_to_image(
        np.fliplr(M_raw) if flip_lr else M_raw, img_shape)
    if len(pairs) < 3:
        return M_base
    H, W = img_shape[:2]
    # Solve: [row_bf, col_bf, 1] @ A = [row_m, col_m]
    src = np.array([[y_bf, x_bf, 1.0] for (x_bf, y_bf), _ in pairs],
                   dtype=float)
    dst = np.array([[y_m, x_m] for _, (x_m, y_m) in pairs], dtype=float)
    A, _, _, _ = np.linalg.lstsq(src, dst, rcond=None)
    matrix = A[:2, :].T   # shape (2, 2)
    offset = A[2, :]       # shape (2,)
    matrix = np.where(np.isclose(matrix, np.rint(matrix), atol=1e-10),
                      np.rint(matrix), matrix)
    offset = np.where(np.isclose(offset, np.rint(offset), atol=1e-10),
                      np.rint(offset), offset)
    warped = nd_affine(M_base, matrix, offset=offset,
                       output_shape=(H, W), order=int(order),
                       mode="constant", cval=np.nan)
    return warped.astype(float)


def stamp_disk(mask, xc, yc, r):
    h, w = mask.shape
    if r <= 0:
        if 0 <= xc < w and 0 <= yc < h:
            mask[yc, xc] = True
        return
    x0, x1 = max(0, xc - r), min(w - 1, xc + r)
    y0, y1 = max(0, yc - r), min(h - 1, yc + r)
    yy, xx = np.ogrid[y0:y1 + 1, x0:x1 + 1]
    mask[y0:y1 + 1, x0:x1 + 1][
        (xx - xc) ** 2 + (yy - yc) ** 2 <= r ** 2] = True


def stamp_brush_path(mask, verts, radius):
    """Stamp every pixel touched by a brush path, including between mouse events."""
    if not verts:
        return
    h, w = mask.shape
    def _walk_pixels(x0, y0, x1, y1):
        dx = abs(x1 - x0)
        dy = -abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx + dy
        while True:
            yield x0, y0
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x0 += sx
            if e2 <= dx:
                err += dx
                y0 += sy

    prev = None
    for x, y in verts:
        pix = nearest_pixel(x, y, h, w)
        if pix is None:
            continue
        if prev is None:
            stamp_disk(mask, *pix, radius)
        else:
            x0, y0 = prev
            x1, y1 = pix
            for xi, yi in _walk_pixels(x0, y0, x1, y1):
                stamp_disk(mask, xi, yi, radius)
        prev = pix


def polygon_to_mask(verts, H, W):
    if len(verts) < 3:
        return np.zeros((H, W), dtype=bool)
    poly = np.array(verts, dtype=float)
    if not np.allclose(poly[0], poly[-1]):
        poly = np.vstack([poly, poly[0]])
    xx, yy = np.meshgrid(np.arange(W), np.arange(H))
    pts    = np.column_stack((xx.ravel(), yy.ravel()))
    return mpath.Path(poly).contains_points(pts).reshape(H, W)


def ellipse_to_mask(cx, cy, rx, ry, H, W, expand_px=0):
    if rx <= 0 or ry <= 0:
        return np.zeros((H, W), dtype=bool)
    rxe, rye = rx + expand_px, ry + expand_px
    yy, xx   = np.ogrid[:H, :W]
    return ((xx - cx) ** 2 / rxe ** 2 +
            (yy - cy) ** 2 / rye ** 2) <= 1.0


def ellipse_ring_to_mask(cx, cy, rx, ry, H, W, thickness=1, expand_px=0):
    if rx <= 0 or ry <= 0:
        return np.zeros((H, W), dtype=bool)
    outer = ellipse_to_mask(cx, cy, rx + expand_px, ry + expand_px, H, W)
    rxi   = rx + expand_px - max(1, int(thickness))
    ryi   = ry + expand_px - max(1, int(thickness))
    if rxi <= 0 or ryi <= 0:
        return outer
    return outer & ~ellipse_to_mask(cx, cy, rxi, ryi, H, W)


def nearest_pixel(xdata, ydata, H, W):
    if xdata is None or ydata is None:
        return None
    xi = int(np.floor(float(xdata) + 0.5))
    yi = int(np.floor(float(ydata) + 0.5))
    if xi < 0 or yi < 0 or xi >= W or yi >= H:
        return None
    return xi, yi


# ═══════════════════════════════════════════════════════════════════════════════
# File discovery
# ═══════════════════════════════════════════════════════════════════════════════

def matching_h5_for_shift(csv_path: Path) -> Path | None:
    """Find only an acquisition with the same sample title as a shift CSV."""
    csv_path = Path(csv_path)
    stem = re.sub(r"_slice-\d+$", "", csv_path.stem, flags=re.IGNORECASE)
    stem = re.sub(r"_BMrep\d+.*$", "", stem, flags=re.IGNORECASE)
    stem = re.sub(r"_brillouin_shift.*$", "", stem, flags=re.IGNORECASE)
    folders = (csv_path.parent, csv_path.parent / "RawData",
               csv_path.parent.parent, csv_path.parent.parent / "RawData",
               csv_path.parent.parent.parent)
    for folder in dict.fromkeys(folders):
        for extension in (".h5", ".hdf5"):
            candidate = folder / (stem + extension)
            if candidate.is_file():
                return candidate
    return None


matching_bmicro_h5 = matching_h5_for_shift


def find_sample_triplets(folder: Path) -> list[dict]:
    """
    Scan *folder* and return sample dicts.  Slice/Z-stack CSVs named
    *_slice-N.csv are treated as separate Z layers and share the matching
    brightfield image for the stack.
    """
    samples: list[dict] = []
    seen:    set[str]   = set()

    def _skip(name: str) -> bool:
        return (re.search(r"_ROI\d+", name, re.IGNORECASE) is not None
                or any(x in name.lower()
                       for x in ("combined", "summary", "bni", "water")))

    def _is_shift_csv(p: Path) -> bool:
        stem = p.stem.lower()
        return "brillouin_shift" in stem or stem.endswith(_CSV_SUFFIX.lower())

    def _slice_index(stem: str) -> int | None:
        m = re.search(r"_slice-(\d+)$", stem, re.IGNORECASE)
        return int(m.group(1)) if m else None

    def _strip_slice(stem: str) -> str:
        return re.sub(r"_slice-\d+$", "", stem, flags=re.IGNORECASE)

    def _base_prefix_from_shift(csv_path: Path) -> str:
        stem = _strip_slice(csv_path.stem)
        if stem.endswith(_CSV_SUFFIX):
            return stem[:-len(_CSV_SUFFIX)]
        if "brillouin_shift" in stem:
            return re.sub(r"_?brillouin_shift.*$", "", stem)
        return stem

    def _width_for_shift(shift_csv: Path) -> Path | None:
        stem = shift_csv.stem
        candidates = []
        if "brillouin_shift" in stem:
            candidates.append(
                shift_csv.with_name(stem.replace("brillouin_shift",
                                                 "brillouin_peak_fwhm") + shift_csv.suffix))
        stem_no_slice = _strip_slice(stem)
        slice_part = stem[len(stem_no_slice):]
        if stem_no_slice.endswith(_CSV_SUFFIX):
            candidates.append(
                shift_csv.with_name(stem_no_slice[:-len(_CSV_SUFFIX)] + _WIDTH_SUFFIX + slice_part + shift_csv.suffix))
        for candidate in candidates:
            if candidate.exists():
                return candidate
        return None

    def _intensity_for_shift(shift_csv: Path) -> Path | None:
        stem = shift_csv.stem
        candidates = []
        if "brillouin_shift" in stem:
            candidates.extend([
                shift_csv.with_name(stem.replace("brillouin_shift",
                                                 "brillouin_intensity") + shift_csv.suffix),
                shift_csv.with_name(stem.replace("brillouin_shift_f",
                                                 "brillouin_peak_intensity") + shift_csv.suffix),
                shift_csv.with_name(stem.replace("brillouin_shift",
                                                 "brillouin_peak_intensity") + shift_csv.suffix),
                shift_csv.with_name(stem.replace("brillouin_shift",
                                                 "intensity") + shift_csv.suffix),
            ])
        stem_no_slice = _strip_slice(stem)
        slice_part = stem[len(stem_no_slice):]
        if stem_no_slice.endswith(_CSV_SUFFIX):
            base = stem_no_slice[:-len(_CSV_SUFFIX)]
            candidates.extend([
                shift_csv.with_name(base + _INTENSITY_SUFFIX + slice_part + shift_csv.suffix),
                shift_csv.with_name(base + "_BMrep0_brillouin_peak_intensity" + slice_part + shift_csv.suffix),
                shift_csv.with_name(base + "_BMrep0_intensity_f" + slice_part + shift_csv.suffix),
            ])
        for candidate in candidates:
            if candidate.exists():
                return candidate
        prefix = _base_prefix_from_shift(shift_csv).lower()
        z = _slice_index(stem)
        for candidate in sorted(shift_csv.parent.glob("*.csv")):
            cstem = candidate.stem.lower()
            if candidate == shift_csv or "intensity" not in cstem or prefix not in cstem:
                continue
            cz = _slice_index(candidate.stem)
            if z is None:
                if cz is None:
                    return candidate
            elif cz == z:
                return candidate
        return None

    def _bf_for_shift(csv_path: Path) -> Path | None:
        prefix = _base_prefix_from_shift(csv_path)
        candidates = [
            csv_path.with_name(f"{csv_path.stem}_BF.png"),
            csv_path.with_name(f"{csv_path.stem}_brightfield.png"),
            csv_path.with_name(f"{csv_path.stem}_channelbrightfield.png"),
            csv_path.with_name(f"{prefix}{_BF_SUFFIX}.png"),
            csv_path.with_name(f"{prefix}_FLrep0_channelbrightfield_BMrep0.png"),
            csv_path.with_name(f"{prefix}_FLrep0_channelbrightfield_aligned.png"),
            csv_path.with_name(f"{prefix}_FLrep0_channelbrightfield.png"),
        ]
        if _slice_index(csv_path.stem) is None:
            for ext in _IMG_EXTS:
                candidates.append(csv_path.with_name(f"{csv_path.stem}{ext}"))
        for candidate in candidates:
            if candidate.exists():
                return candidate
        return None

    def _sample_name_from_shift(csv_path: Path) -> str:
        prefix = _base_prefix_from_shift(csv_path)
        z = _slice_index(csv_path.stem)
        return f"{prefix}_slice-{z}" if z is not None else prefix

    def _h5_for_shift(csv_path: Path) -> Path | None:
        return matching_h5_for_shift(csv_path)

    def _append_sample(csv_path: Path, bf_path: Path):
        seen.add(str(csv_path))
        z = _slice_index(csv_path.stem)
        samples.append({
            "name": _sample_name_from_shift(csv_path),
            "csv_path": csv_path,
            "width_csv_path": _width_for_shift(csv_path),
            "intensity_csv_path": _intensity_for_shift(csv_path),
            "h5_path": _h5_for_shift(csv_path),
            "bf_img": bf_path,
            "z_slice": z,
            "z_layer": f"slice-{z}" if z is not None else "",
        })

    for csv_path in sorted(folder.glob("*.csv")):
        if str(csv_path) in seen or _skip(csv_path.stem) or not _is_shift_csv(csv_path):
            continue
        bf = _bf_for_shift(csv_path)
        if bf is not None:
            _append_sample(csv_path, bf)

    samples.sort(key=lambda s: (str(s.get("csv_path", "")),
                                10**9 if s.get("z_slice") is None else s.get("z_slice")))
    return samples


# ═══════════════════════════════════════════════════════════════════════════════
# Post-processing helpers
# ═══════════════════════════════════════════════════════════════════════════════

def combine_by_zone(output_dir: Path) -> list[str]:
    """Combine per-ROI CSVs into one combined_brillouin_{zone}.csv per zone."""
    import json

    active_by_sample = {}
    for manifest_path in output_dir.glob("*_ROI_manifest.json"):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            active_by_sample[str(manifest["sample"])] = set(
                manifest["active_roi_csv_files"])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"[WARN] Cannot read {manifest_path.name}: {exc}")
    roi_re   = re.compile(r"^.+_ROI\d+_(.+)\.csv$", re.IGNORECASE)
    by_zone: dict[str, list[Path]] = {}
    for p in sorted(output_dir.glob("*_ROI*_*.csv")):
        if "_all_data" in p.stem.lower():
            continue
        sample = next((sample for sample in sorted(active_by_sample, key=len, reverse=True)
                       if p.name.startswith(sample + "_ROI")), None)
        if sample is not None and p.name not in active_by_sample[sample]:
            continue
        m = roi_re.match(p.name)
        if m:
            by_zone.setdefault(m.group(1).lower(), []).append(p)

    found: list[str] = []
    for zone, files in sorted(by_zone.items()):
        rows: list[dict] = []
        for p in files:
            try:
                df  = pd.read_csv(p)
                shift_col = next(
                    (c for c in df.columns
                     if "shift" in c.lower()),
                    df.columns[0])
                width_col = next((c for c in df.columns
                                  if "width" in c.lower() or "fwhm" in c.lower()),
                                 None)
                shift_vals = pd.to_numeric(df[shift_col], errors="coerce")
                width_vals = (pd.to_numeric(df[width_col], errors="coerce")
                              if width_col else pd.Series([np.nan] * len(df)))
                for sv, wv in zip(shift_vals, width_vals):
                    if pd.notna(sv):
                        rows.append({
                            "file": p.stem,
                            "Brillouin_shift_GHz": sv,
                            "Brillouin_width_GHz": wv,
                        })
            except Exception as exc:
                print(f"[WARN] {p.name}: {exc}")
        if rows:
            out = output_dir / f"combined_brillouin_{zone}.csv"
            pd.DataFrame(rows).to_csv(out, index=False)
            print(f"[COMBINE] {zone}: {len(rows)} values → {out.name}")
            found.append(zone)
    return found


def compute_bni_summary(output_dir: Path) -> None:
    water_csv = output_dir / "combined_brillouin_water.csv"
    if not water_csv.exists():
        return
    try:
        wdf   = pd.read_csv(water_csv)
        wcol = next((c for c in wdf.columns if "shift" in c.lower()), wdf.columns[-1])
        wvals = pd.to_numeric(wdf[wcol], errors="coerce").dropna().values
        if wvals.size == 0:
            return
        w_mean = float(np.median(wvals))
        w_sd   = float(np.std(wvals, ddof=1)) if wvals.size > 1 else 0.0
        w_n    = int(wvals.size)
    except Exception as exc:
        print(f"[WARN] Cannot read water CSV: {exc}")
        return

    rows: list[dict] = []
    for zone_csv in sorted(output_dir.glob("combined_brillouin_*.csv")):
        if "water" in zone_csv.stem.lower():
            continue
        zone = zone_csv.stem.replace("combined_brillouin_", "")
        try:
            df   = pd.read_csv(zone_csv)
            zcol = next((c for c in df.columns if "shift" in c.lower()), df.columns[-1])
            vals = pd.to_numeric(df[zcol], errors="coerce").dropna().values
            if vals.size == 0:
                continue
            mu  = float(np.median(vals))
            sd  = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
            bn  = compute_bni_stats(mu, sd, int(vals.size), w_mean, w_sd, w_n)
            rows.append({
                "zone": zone, "n": int(vals.size),
                "shift_median_GHz": mu, "sd_GHz": sd,
                "water_shift_median_GHz": w_mean, "water_n": w_n,
                "water_normalized_shift": bn["bni"], "BNI_sem": bn["bni_sem"],
                "BNI_snr": bn["bni_snr"],
                "CV_roi": bn["cv_roi"], "CV_water": bn["cv_water"],
            })
        except Exception as exc:
            print(f"[WARN] {zone_csv.name}: {exc}")
    if rows:
        out = output_dir / "BNI_summary.csv"
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"[SAVED] BNI summary → {out.name}")



def _parse_factor_notes(notes: str) -> list[str]:
    notes = str(notes or "").strip()
    if not notes:
        return []
    parts = [p.strip() for p in re.split(r"[,;|]+", notes) if p.strip()]
    return parts[:3]


def _choose_two_group_test(a, b, paired=False):
    """Two-sided two-group test.  For paired=True, a[i] and b[i] must belong to
    the same replicate (arrays aligned by the caller); incomplete pairs are
    dropped jointly, never by truncation."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if paired:
        if a.shape != b.shape:
            raise ValueError("paired test needs two aligned arrays of equal length")
        ok = np.isfinite(a) & np.isfinite(b)
        a, b = a[ok], b[ok]
    else:
        a = a[np.isfinite(a)]
        b = b[np.isfinite(b)]
    if a.size < 2 or b.size < 2:
        return "too_small", np.nan, "n/a", False
    if paired:
        if np.allclose(a - b, 0.0):
            return "paired (all differences zero)", 1.0, "ns", False
        _method, _p_norm, normal = _normality_result(a - b)
        if normal:
            _stat, p = scipy_stats.ttest_rel(a, b, nan_policy="omit")
            return "paired t-test", float(p), _p_to_stars(float(p)), True
        _stat, p = scipy_stats.wilcoxon(a, b)
        return "Wilcoxon signed-rank", float(p), _p_to_stars(float(p)), False
    _ma, _pa, norma = _normality_result(a)
    _mb, _pb, normb = _normality_result(b)
    if norma and normb:
        _stat, p = scipy_stats.ttest_ind(a, b, equal_var=False, nan_policy="omit")
        return "Welch t-test", float(p), _p_to_stars(float(p)), True
    _stat, p = scipy_stats.mannwhitneyu(a, b, alternative="two-sided")
    return "Mann-Whitney U", float(p), _p_to_stars(float(p)), False


def _holm(pvals):
    """Holm step-down adjusted p-values; non-finite entries stay NaN."""
    p = np.asarray(pvals, dtype=float)
    out = np.full(p.shape, np.nan)
    idx = np.where(np.isfinite(p))[0]
    if idx.size == 0:
        return out
    order = idx[np.argsort(p[idx], kind="mergesort")]
    m = idx.size
    adj = np.minimum(1.0, (m - np.arange(m)) * p[order])
    out[order] = np.maximum.accumulate(adj)
    return out


def _effect_size(a, b, paired=False, n_boot=2000, seed=0):
    """Median difference (a - b) with a 95 % percentile bootstrap CI.
    Paired: median of within-replicate differences.  Unpaired: difference of medians."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    if paired:
        ok = np.isfinite(a) & np.isfinite(b)
        d = a[ok] - b[ok]
        if d.size == 0:
            return np.nan, np.nan, np.nan
        est = float(np.median(d))
        if d.size < 2:
            return est, np.nan, np.nan
        bs = np.median(d[rng.integers(0, d.size, (n_boot, d.size))], axis=1)
    else:
        a = a[np.isfinite(a)]
        b = b[np.isfinite(b)]
        if a.size == 0 or b.size == 0:
            return np.nan, np.nan, np.nan
        est = float(np.median(a) - np.median(b))
        if a.size < 2 or b.size < 2:
            return est, np.nan, np.nan
        bs = (np.median(a[rng.integers(0, a.size, (n_boot, a.size))], axis=1)
              - np.median(b[rng.integers(0, b.size, (n_boot, b.size))], axis=1))
    return est, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def _replicate_key(df: pd.DataFrame) -> pd.Series:
    """Identifier for the user's declared independent specimen, normally Sample ID."""
    if "sample_id" in df.columns:
        sid = df["sample_id"].fillna("").astype(str).str.strip()
        sid = sid.str.replace(r"\.0$", "", regex=True)   # numeric IDs read back as floats
    else:
        sid = pd.Series([""] * len(df), index=df.index)
    if "sample" in df.columns:
        fallback = "file:" + df["sample"].astype(str)
    else:
        fallback = "row:" + pd.Series(df.index.astype(str), index=df.index)
    return sid.where(sid != "", fallback)


def _aggregate_replicates(d: pd.DataFrame, metric: str, keys: list[str],
                          primary_stat: str = "median") -> pd.DataFrame:
    """One value per independent unit and region, weighting each map equally."""
    keys = [k for k in dict.fromkeys(keys) if k in d.columns]
    reducer = "mean" if primary_stat == "mean" else "median"
    map_keys = keys + (["sample"] if "sample" in d.columns and "sample" not in keys else [])
    maps = d.groupby(map_keys, dropna=False)[metric].agg(reducer).reset_index()
    g = maps.groupby(keys, dropna=False)
    out = g[metric].agg(reducer).reset_index()
    if "roi_pieces_collapsed" in d.columns:
        pieces = pd.to_numeric(d["roi_pieces_collapsed"], errors="coerce").fillna(1)
        out["n_rois"] = d.assign(_pieces=pieces).groupby(keys, dropna=False)["_pieces"].sum().values
    else:
        out["n_rois"] = d.groupby(keys, dropna=False)[metric].size().values
    if "sample" in maps.columns:
        out["n_maps"] = g["sample"].nunique().values
        out["source_maps"] = g["sample"].agg(
            lambda s: ";".join(sorted({str(x) for x in s}))).values
    return out


def _zone_contrasts(sub: pd.DataFrame, metric: str, zones=None) -> list[dict]:
    """All pairwise zone contrasts inside one group/stratum of replicate-level data.

    Paired by replicate (complete cases) when >= 2 replicates carry both zones,
    otherwise unpaired.  Holm adjustment over the pairs of this family.
    Used by both the statistics tables and the publication figures.
    """
    zser = sub["zone"].astype(str)
    if zones is None:
        zones = [z for z in pd.unique(zser) if str(z).strip()]
    else:
        zones = [str(z) for z in zones if (zser == str(z)).any()]
    out = []
    for left, right in itertools.combinations([str(z) for z in zones], 2):
        a_all = pd.to_numeric(sub.loc[zser == left, metric], errors="coerce").values
        b_all = pd.to_numeric(sub.loc[zser == right, metric], errors="coerce").values
        pair_sub = sub[zser.isin([left, right])].copy()
        pair_sub["_z"] = pair_sub["zone"].astype(str)
        piv = pair_sub.pivot_table(index="replicate_id", columns="_z",
                                   values=metric, aggfunc="median")
        cc = piv[[left, right]].dropna() if (left in piv and right in piv) else pd.DataFrame()
        paired = cc.shape[0] >= 2
        if paired:
            test, p, _s, normal = _choose_two_group_test(
                cc[left].values, cc[right].values, paired=True)
            est, lo, hi = _effect_size(cc[left].values, cc[right].values, paired=True)
        elif cc.shape[0]:
            test, p, normal = "too_few_complete_pairs", np.nan, False
            est, lo, hi = np.nan, np.nan, np.nan
        else:
            test, p, _s, normal = _choose_two_group_test(a_all, b_all, paired=False)
            est, lo, hi = _effect_size(a_all, b_all, paired=False)
        out.append({
            "comparison": f"zone: {left} vs {right}",
            "zone_left": left, "zone_right": right,
            "test": test, "p_value": p,
            "normality_used_parametric": normal,
            "paired": paired,
            "n_left": int(np.isfinite(a_all).sum()),
            "n_right": int(np.isfinite(b_all).sum()),
            "n_pairs": int(cc.shape[0]) if paired else 0,
            "effect_median_diff_left_minus_right": est,
            "effect_ci95_low": lo, "effect_ci95_high": hi,
            "design": "replicate level; paired by replicate (complete cases) when >=2 replicates have both zones, otherwise unpaired",
        })
    adj = _holm([r["p_value"] for r in out])
    n_fam = int(np.isfinite([r["p_value"] for r in out]).sum()) if out else 0
    for r, pa in zip(out, adj):
        r["p_holm"] = pa
        r["significance"] = _p_to_stars(pa)
        r["significance_unadjusted"] = _p_to_stars(r["p_value"])
        r["family_size"] = n_fam
    return out


def _factor_has_values(df: pd.DataFrame, col: str) -> bool:
    return col in df.columns and df[col].astype(str).str.strip().astype(bool).any()


def _first_available_factor(df: pd.DataFrame, preferred: str, fallback: str) -> str | None:
    if _factor_has_values(df, preferred):
        return preferred
    if _factor_has_values(df, fallback):
        return fallback
    return None


def _prepare_experiment_design(df: pd.DataFrame, design_mode: str = "factorial"):
    """Add analysis grouping columns based on GUI metadata, not sample filenames."""
    d = df.copy()
    mode = str(design_mode or "factorial").strip().lower()
    if mode not in ("factorial", "crd"):
        mode = "factorial"
    line_col = _first_available_factor(d, "line_name", "factor1")
    treatment_col = _first_available_factor(d, "treatment", "factor2")

    if line_col:
        d["analysis_line"] = d[line_col].fillna("").astype(str).str.strip()
    else:
        d["analysis_line"] = ""
    if treatment_col:
        d["analysis_treatment"] = d[treatment_col].fillna("").astype(str).str.strip()
    else:
        d["analysis_treatment"] = ""

    def _join_group(row):
        parts = [row.get("analysis_line", ""), row.get("analysis_treatment", "")]
        parts = [str(x).strip() for x in parts if str(x).strip()]
        return " | ".join(parts) if parts else str(row.get("sample", "")).strip()

    d["analysis_group"] = d.apply(_join_group, axis=1)
    has_line = d["analysis_line"].astype(bool).any()
    has_treatment = d["analysis_treatment"].astype(bool).any()

    if mode == "crd":
        design_cols = ["analysis_group"]
        plot_x = "analysis_group"
        facet = None
        description = (
            "Completely randomized design: observations are compared between the "
            "line-treatment groups recorded in ROI metadata."
        )
    else:
        design_cols = []
        if has_line:
            design_cols.append("analysis_line")
        if has_treatment:
            design_cols.append("analysis_treatment")
        if not design_cols:
            design_cols = ["analysis_group"]
        plot_x = "analysis_treatment" if has_treatment else ("analysis_line" if has_line else "analysis_group")
        facet = "analysis_line" if has_line and has_treatment else None
        description = (
            "Factorial line, treatment, and interaction effects are fitted per ROI and "
            "depth stratum when the independent-unit design supports them; stratified "
            "pairwise comparisons are reported separately."
        )

    return d, {
        "mode": mode,
        "line_col": line_col or "",
        "treatment_col": treatment_col or "",
        "has_line": has_line,
        "has_treatment": has_treatment,
        "design_cols": design_cols,
        "plot_x": plot_x,
        "facet": facet,
        "description": description,
    }


def _group_iterator(df: pd.DataFrame, groupers: list[str]):
    if groupers:
        yield from df.groupby(groupers, dropna=False)
    else:
        yield (), df


def _planned_treatment_pairs(value: str) -> list[tuple[str, str]]:
    pairs = []
    for token in re.split(r"[;,]", str(value or "")):
        parts = re.split(r"\s+(?:vs|versus)\s+|\s*:\s*", token.strip(),
                         maxsplit=1, flags=re.IGNORECASE)
        if len(parts) == 2 and all(parts) and parts[0] != parts[1]:
            pairs.append((parts[0], parts[1]))
    return list(dict.fromkeys(pairs))


def _add_pairwise_level_tests(rows: list[dict], dmetric: pd.DataFrame, metric: str, label: str,
                              factor: str, compare_groupers: list[str], design_label: str,
                              planned_pairs: list[tuple[str, str]] | None = None):
    levels = [x for x in dmetric[factor].dropna().unique() if str(x).strip()]
    if len(levels) < 2:
        return
    for keys, sub in _group_iterator(dmetric, compare_groupers):
        key_vals = keys if isinstance(keys, tuple) else ((keys,) if compare_groupers else ())
        family = []
        candidates = (planned_pairs if planned_pairs is not None else
                      list(itertools.combinations(levels, 2)))
        for left, right in candidates:
            if left not in levels or right not in levels:
                continue
            a = pd.to_numeric(sub.loc[sub[factor] == left, metric], errors="coerce").values
            b = pd.to_numeric(sub.loc[sub[factor] == right, metric], errors="coerce").values
            test, p, stars, normal = _choose_two_group_test(a, b, paired=False)
            est, lo, hi = _effect_size(a, b, paired=False)
            row = {
                "metric": label,
                "comparison": f"{factor}: {left} vs {right}",
                "test": test,
                "p_value": p,
                "significance_unadjusted": stars,
                "normality_used_parametric": normal,
                "paired": False,
                "n_left": int(np.isfinite(a).sum()),
                "n_right": int(np.isfinite(b).sum()),
                "effect_median_diff_left_minus_right": est,
                "effect_ci95_low": lo, "effect_ci95_high": hi,
                "design": design_label + "; replicate level",
                "comparison_status": ("user-declared before this report"
                                      if planned_pairs is not None else "exploratory all-pairs"),
            }
            for col, val in zip(compare_groupers, key_vals):
                row[col] = val
            family.append(row)
        adj = _holm([r["p_value"] for r in family])
        n_fam = int(np.isfinite([r["p_value"] for r in family]).sum()) if family else 0
        for r, pa in zip(family, adj):
            r["p_holm"] = pa
            r["significance"] = _p_to_stars(pa)
            r["family_size"] = n_fam
            rows.append(r)


def _fit_design_models(replicates: pd.DataFrame, design_mode: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit estimable unit-level models; never infer from ROI pixels or map repeats."""
    assumptions, terms, coefficients = [], [], []
    assumption_columns = ["metric", "zone", "n_units", "factors", "status", "reason",
                          "residual_normality_p", "brown_forsythe_p", "condition_number",
                          "max_cooks_distance", "influence_review", "unit_id_reuse_review"]
    term_columns = ["metric", "zone", "term", "test", "df", "df_residual", "F",
                    "p_value", "p_holm", "partial_eta_squared", "n_units", "significance"]
    coefficient_columns = ["metric", "zone", "coefficient", "estimate", "ci95_low",
                           "ci95_high", "scale"]
    if replicates.empty:
        return (pd.DataFrame(columns=assumption_columns),
                pd.DataFrame(columns=term_columns),
                pd.DataFrame(columns=coefficient_columns))
    try:
        import statsmodels.api as sm
        import statsmodels.formula.api as smf
    except ImportError:
        return (pd.DataFrame([{"status": "WITHHELD", "reason": "statsmodels is not installed"}]),
                pd.DataFrame(columns=term_columns), pd.DataFrame(columns=coefficient_columns))
    strata = [c for c in ("metric", "zone", "root_area", "z_layer", "z_slice")
              if c in replicates and (c in ("metric", "zone") or
              replicates[c].fillna("").astype(str).str.strip().ne("").any())]
    for key, group in replicates.groupby(strata, dropna=False, sort=False):
        context = dict(zip(strata, key if isinstance(key, tuple) else (key,)))
        data = group.copy()
        data["replicate_value"] = pd.to_numeric(data["replicate_value"], errors="coerce")
        data = data[np.isfinite(data["replicate_value"])].copy()
        factors = (["analysis_group"] if design_mode == "crd" else
                   [c for c in ("analysis_line", "analysis_treatment") if c in data and
                    data[c].fillna("").astype(str).str.strip().nunique() > 1])
        note = {**context, "n_units": len(data), "factors": "+".join(factors),
                "status": "WITHHELD", "reason": "", "residual_normality_p": np.nan,
                "brown_forsythe_p": np.nan, "condition_number": np.nan,
                "max_cooks_distance": np.nan, "influence_review": False,
                "unit_id_reuse_review": False}
        if "replicate_id" in data and factors:
            id_groups = data.groupby("replicate_id", dropna=False)[factors].nunique()
            note["unit_id_reuse_review"] = bool(id_groups.gt(1).any(axis=None))
        if not factors or any(data[c].isna().any() or
                              data[c].astype(str).str.strip().eq("").any() for c in factors):
            note["reason"] = "Missing factor levels or fewer than two levels"
            assumptions.append(note)
            continue
        cells = data.groupby(factors, dropna=False).size()
        if len(factors) == 2:
            n_expected = data[factors[0]].nunique() * data[factors[1]].nunique()
            if len(cells) != n_expected:
                note["reason"] = "Incomplete factorial cells; main effects and interaction are confounded"
                assumptions.append(note)
                continue
        if cells.min() < 3:
            note["reason"] = "Fewer than three independent units in at least one design cell"
            assumptions.append(note)
            continue
        if not np.isfinite(data["replicate_value"].std()) or data["replicate_value"].std() == 0:
            note["reason"] = "No outcome variation"
            assumptions.append(note)
            continue
        formula_terms = [f"C({factor}, Sum)" for factor in factors]
        formula = "replicate_value ~ " + " * ".join(formula_terms)
        try:
            fitted = smf.ols(formula, data=data).fit()
            note["condition_number"] = float(fitted.condition_number)
            if fitted.df_resid < 3 or not np.isfinite(fitted.condition_number) or fitted.condition_number > 1e8:
                note["reason"] = "Rank-deficient or unstable model / too few residual degrees of freedom"
                assumptions.append(note)
                continue
            residuals = np.asarray(fitted.resid, dtype=float)
            if np.std(residuals) > 0 and 3 <= len(residuals) <= 5000:
                note["residual_normality_p"] = float(scipy_stats.shapiro(residuals).pvalue)
            groups = [part["replicate_value"].to_numpy(dtype=float)
                      for _, part in data.groupby(factors, dropna=False)]
            note["brown_forsythe_p"] = float(scipy_stats.levene(*groups, center="median").pvalue)
            cook = np.asarray(fitted.get_influence().cooks_distance[0], dtype=float)
            note["max_cooks_distance"] = float(np.nanmax(cook)) if cook.size else np.nan
            note["influence_review"] = bool(np.isfinite(note["max_cooks_distance"]) and
                                             note["max_cooks_distance"] > 4 / len(data))
            failed = []
            if not np.isfinite(note["residual_normality_p"]) or note["residual_normality_p"] < .05:
                failed.append("residual normality not supported")
            if not np.isfinite(note["brown_forsythe_p"]) or note["brown_forsythe_p"] < .05:
                failed.append("heterogeneous cell variances")
            if np.isfinite(note["max_cooks_distance"]) and note["max_cooks_distance"] > 1:
                failed.append("strongly influential unit; inspect sensitivity")
            if failed:
                note["reason"] = "; ".join(failed) + "; model p-values withheld"
                assumptions.append(note)
                continue
            anova = sm.stats.anova_lm(fitted, typ=3)
            resid_ss = float(anova.loc["Residual", "sum_sq"])
            for term, row in anova.drop(index=["Intercept", "Residual"], errors="ignore").iterrows():
                ss = float(row["sum_sq"])
                terms.append({**context, "term": term, "test": "Type III sum-contrast F",
                              "df": float(row["df"]), "df_residual": float(fitted.df_resid),
                              "F": float(row["F"]), "p_value": float(row["PR(>F)"]),
                              "partial_eta_squared": ss / (ss + resid_ss) if ss + resid_ss > 0 else np.nan,
                              "n_units": len(data)})
            ci = fitted.conf_int(alpha=.05)
            for name in fitted.params.index:
                coefficients.append({**context, "coefficient": name,
                                     "estimate": float(fitted.params[name]),
                                     "ci95_low": float(ci.loc[name].iloc[0]),
                                     "ci95_high": float(ci.loc[name].iloc[1]),
                                     "scale": "independent-unit analysis value"})
            note["status"] = "MODEL_INFERENCE"
            note["reason"] = ("Assumption screens passed; inspect influential unit"
                              if note["influence_review"] else
                              "Assumption screens passed; low power cannot prove assumptions")
            if note["unit_id_reuse_review"]:
                note["reason"] += "; reused unit IDs across factor cells need identity review"
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            note["reason"] = f"Model could not be estimated: {exc}"
        assumptions.append(note)
    model_df = pd.DataFrame(terms) if terms else pd.DataFrame(columns=term_columns)
    if not model_df.empty:
        model_df["p_holm"] = np.nan
        for _, idx in model_df.groupby("metric", dropna=False).groups.items():
            model_df.loc[idx, "p_holm"] = _holm(model_df.loc[idx, "p_value"].to_numpy())
        model_df["significance"] = model_df["p_holm"].map(_p_to_stars)
    return (pd.DataFrame(assumptions) if assumptions else pd.DataFrame(columns=assumption_columns),
            model_df,
            pd.DataFrame(coefficients) if coefficients else pd.DataFrame(columns=coefficient_columns))


def _analysis_readiness_table(rows: pd.DataFrame,
                              policies: pd.DataFrame | None = None,
                              report_block_reason: str = "") -> pd.DataFrame:
    """Keep measured ROI summaries visible even when inference is withheld."""
    report_rows = []
    orientation_by_sample = {}
    if policies is not None and not policies.empty and {"sample", "orientation_confirmed"} <= set(policies):
        orientation_by_sample = dict(zip(policies["sample"].astype(str),
                                         policies["orientation_confirmed"].astype(str).str.lower().eq("true")))
    for _, row in rows.iterrows():
        for metric in ("shift", "width"):
            def number(column):
                return pd.to_numeric(pd.Series([row.get(column)]), errors="coerce").iloc[0]

            selected = number(f"qc_{metric}_selected")
            accepted = number(f"qc_{metric}_accepted")
            coverage = number(f"qc_{metric}_coverage")
            reference_coverage = number(f"qc_{metric}_reference_coverage")
            minimum = number("spectral_qc_minimum_coverage")
            n_final = number(f"n_{metric}")
            primary = number(f"{metric}_primary_GHz")
            analysis = number(f"{metric}_analysis_value")
            reference = number(f"{metric}_normalization_factor_GHz")
            mode = _normalization_mode_label(row.get(f"{metric}_normalization_mode", "none"))
            qc_ready = str(row.get(f"qc_{metric}_ready", "False")).lower() == "true"
            orientation_confirmed = orientation_by_sample.get(str(row.get("sample", "")))
            reasons = []
            if str(row.get("spectral_qc_mode", "")) != "require":
                reasons.append("CSV-only or unaudited spectral QC")
            if orientation_confirmed is False:
                reasons.append("CSV-to-H5 pixel identity not confirmed")
            if (str(row.get("qc_fit_source", "")) == "raw_reconstruction" and
                    str(row.get("qc_raw_csv_provenance_confirmed", "False")).lower() != "true"):
                reasons.append("Raw-H5 fit screens quality, but CSV provenance is not confirmed for inference")
            if np.isfinite(selected) and np.isfinite(accepted) and accepted == 0:
                reasons.append("No accepted source pixels")
            elif np.isfinite(coverage) and np.isfinite(minimum) and coverage < minimum:
                reasons.append("ROI spectral-QC coverage below minimum")
            if mode != "none":
                if np.isfinite(reference_coverage) and np.isfinite(minimum) and reference_coverage < minimum:
                    reasons.append(f"{mode} reference spectral-QC coverage below minimum")
                if not np.isfinite(reference):
                    reasons.append(f"{mode} reference value unavailable")
            if not np.isfinite(n_final) or n_final == 0:
                reasons.append("No pixels remain after QC and numerical filtering")
            if not np.isfinite(analysis):
                reasons.append("Analysis value unavailable")
            if not qc_ready and not reasons:
                reasons.append("Spectral QC is not ready")
            if report_block_reason:
                reasons.append(report_block_reason)
            report_rows.append({
                "sample": row.get("sample", ""),
                "line_name": row.get("line_name", ""),
                "treatment": row.get("treatment", ""),
                "sample_id": row.get("sample_id", ""),
                "image_id": row.get("image_id", ""),
                "ROI": row.get("ROI", ""),
                "zone": row.get("zone", ""),
                "metric": metric,
                "normalization_mode": mode,
                "n_pixels_selected": row.get("n_pixels_selected", np.nan),
                "n_qc_selected": selected,
                "n_qc_accepted": accepted,
                "qc_coverage": coverage,
                "reference_qc_coverage": reference_coverage,
                "n_final_after_qc_and_outlier": n_final,
                "mean_GHz": number(f"{metric}_mean_GHz"),
                "median_GHz": number(f"{metric}_median_GHz"),
                "primary_GHz": primary,
                "reference_GHz": reference,
                "analysis_value": analysis,
                "qc_ready": qc_ready,
                "qc_fit_source": row.get("qc_fit_source", ""),
                "raw_csv_provenance_confirmed": row.get(
                    "qc_raw_csv_provenance_confirmed", False),
                "orientation_confirmed": orientation_confirmed,
                "inference_eligible": bool(qc_ready and np.isfinite(analysis)
                                           and not report_block_reason),
                "reason": "; ".join(reasons),
            })
    return pd.DataFrame(report_rows)


def _write_analysis_report(output_dir: Path, status: dict,
                           readiness: pd.DataFrame,
                           comparisons: pd.DataFrame | None = None,
                           model_assumptions: pd.DataFrame | None = None,
                           model_terms: pd.DataFrame | None = None,
                           group_summary: pd.DataFrame | None = None) -> None:
    """Explain absent results without turning pixels into independent replicates."""
    lines = ["Brillouin analysis report", "=========================", "",
             f"Status: {status['status']}",
             f"Design: {status.get('design', '')}",
             f"Experimental unit: {status.get('experimental_unit') or 'not confirmed'}",
             f"Reason: {status.get('reason') or status.get('warning') or 'None'}", "",
             "ROI measurements", "----------------"]
    if not readiness.empty:
        sample_groups = readiness[["line_name", "treatment", "sample", "sample_id"]].drop_duplicates()
        lines.append("Recorded groups and maps (Sample IDs are not confirmed independent units unless declared):")
        for (line, treatment), group in sample_groups.groupby(
                ["line_name", "treatment"], dropna=False, sort=False):
            lines.append(f"  {line} | {treatment}: {group['sample'].nunique()} map(s), "
                         f"{group['sample_id'].nunique()} recorded Sample ID(s).")
        lines.append("")
    for _, row in readiness.iterrows():
        def fmt(value):
            return f"{value:.5g}" if pd.notna(value) and np.isfinite(value) else "unavailable"

        reference_text = (f"reference {fmt(row['reference_GHz'])} GHz"
                          if row["normalization_mode"] != "none" else "no normalization reference")
        lines.append(
            f"{row['sample']} | {row['zone']} ROI {row['ROI']} | {row['metric']}: "
            f"selected {row['n_pixels_selected']}, QC accepted {fmt(row['n_qc_accepted'])}, "
            f"final pixels {fmt(row['n_final_after_qc_and_outlier'])}, "
            f"mean {fmt(row['mean_GHz'])} GHz, median {fmt(row['median_GHz'])} GHz, "
            f"{reference_text}, "
            f"analysis value {fmt(row['analysis_value'])}."
        )
        if row["reason"]:
            lines.append(f"  Not inference-ready: {row['reason']}.")
    lines.extend(["", "Comparisons", "-----------"])
    valid = (comparisons is not None and not comparisons.empty and
             "p_value" in comparisons and
             pd.to_numeric(comparisons["p_value"], errors="coerce").notna().any())
    if valid:
        for _, row in comparisons.iterrows():
            p = pd.to_numeric(pd.Series([row.get("p_holm")]), errors="coerce").iloc[0]
            if np.isfinite(p):
                lines.append(f"{row.get('metric', '')} | {row.get('comparison', '')}: "
                             f"{row.get('test', '')}, Holm-adjusted p={p:.4g}, "
                             f"{row.get('significance', 'n/a')}.")
    elif model_terms is not None and not model_terms.empty:
        lines.append("No pairwise p-value is available; see the factorial model effects below.")
    else:
        lines.append("No defensible p-value is available from the current data and QC decisions.")
    lines.extend(["", "Factorial / linear model", "------------------------"])
    if model_assumptions is not None and not model_assumptions.empty:
        for _, row in model_assumptions.iterrows():
            lines.append(f"{row.get('metric', '')} | {row.get('zone', '')}: "
                         f"{row.get('status', 'WITHHELD')}; {row.get('reason', '')} "
                         f"(independent units n={row.get('n_units', 0)}).")
    else:
        lines.append("No factorial model was estimable or approved for inference.")
    if model_terms is not None and not model_terms.empty:
        for _, row in model_terms.iterrows():
            lines.append(f"{row['metric']} | {row['zone']} | {row['term']}: "
                         f"F({row['df']:.0f},{row['df_residual']:.0f})={row['F']:.3g}, "
                         f"Holm-adjusted p={row['p_holm']:.4g}, "
                         f"partial eta-squared={row['partial_eta_squared']:.3g}.")
    lines.extend(["", "Results by independent unit", "---------------------------"])
    if group_summary is not None and not group_summary.empty:
        for _, row in group_summary.iterrows():
            lines.append(f"{row.get('metric', '')} | {row.get('zone', '')} | "
                         f"{row.get('analysis_line', '')} | {row.get('analysis_treatment', '')}: "
                         f"n={row['n_units']}, mean={row['mean']:.5g}, "
                         f"median={row['median']:.5g}, SD={row['sd']:.5g}.")
    else:
        lines.append("No QC-approved independent-unit group summaries are available.")
    lines.extend(["", "Methods", "-------",
                  "Each same-label ROI is pooled within map; maps from the same declared specimen are summarized before inference.",
                  "For factorial data, sum-to-zero coded OLS and Type III F tests assess line, treatment, and their interaction separately for each ROI/depth stratum. Main effects average across the other factor's levels; inspect interaction first.",
                  "Residual Shapiro-Wilk, Brown-Forsythe cell-variance, rank/condition, and Cook's distance are screening diagnostics; a passing test does not prove assumptions.",
                  "Model p-values are withheld for incomplete or sparse cells, failed diagnostics, or unconfirmed spectral QC. No transformation is selected post hoc.",
                  "All-pair comparisons are exploratory, use independent-unit summaries, and have Holm correction within the indicated family.",
                  "Coefficient 95% confidence intervals and bootstrap median-difference intervals are in the model/contrast tables.",
                  "For independent groups, inference also depends on the user's confirmation that specimens were assigned independently; software cannot establish this."])
    lines.extend(["", "Interpretation", "--------------",
                  "Pixel counts describe measurement coverage, not independent biological replication.",
                  "Normality and group tests, when possible, use independent-unit summaries.",
                  "Shift and linewidth are measured Brillouin parameters, not unconditional stiffness or viscosity.",
                  "CSV-only or rejected/review pixels must not be treated as QC-accepted measurements.", ""])
    (output_dir / "analysis_report.txt").write_text("\n".join(lines), encoding="utf-8")


def run_session_statistics(output_dir: Path, design_mode: str = "factorial",
                           plot_order: dict | None = None,
                           experimental_unit: str = "",
                           unit_column: str = "sample_id",
                           unit_confirmed: bool = False,
                           planned_comparisons: str = "") -> bool:
    """Create pooled ROI report, statistical tests, and boxplot figures."""
    files = sorted(output_dir.glob("*_ROIs_summary.csv"))
    if not files:
        output_dir.mkdir(parents=True, exist_ok=True)
        status = {"status": "WITHHELD", "design": design_mode,
                  "experimental_unit": experimental_unit,
                  "reason": "No per-sample *_ROIs_summary.csv files are available in this output folder.",
                  "warning": "No new statistical tables or figures were generated."}
        pd.DataFrame([status]).to_csv(output_dir / "analysis_status.csv", index=False)
        _write_analysis_report(output_dir, status, pd.DataFrame())
        return False
    audit_rows = []
    run_at = datetime.now(timezone.utc).isoformat()
    for path in files:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        audit_rows.append({"run_utc": run_at, "input_file": path.name,
                           "sha256": digest.hexdigest(), "bytes": path.stat().st_size,
                           "design": design_mode, "experimental_unit": experimental_unit,
                           "unit_column": unit_column, "unit_confirmed": unit_confirmed,
                           "planned_treatment_contrasts": planned_comparisons,
                           "suite_version": _VERSION,
                           "qc_rule_version": SPECTRAL_QC_RULE_VERSION})
    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(output_dir / "analysis_audit.csv", index=False)
    frames = []
    for p in files:
        try:
            frames.append(pd.read_csv(p))
        except Exception as exc:
            print(f"[WARN] Cannot read {p.name}: {exc}")
    if not frames:
        return False
    df = pd.concat(frames, ignore_index=True)
    if df.empty:
        return False

    def _read_audit_files(pattern):
        parts = []
        for path in sorted(output_dir.glob(pattern)):
            try:
                part = pd.read_csv(path)
                if not part.empty:
                    parts.append(part)
            except (OSError, pd.errors.EmptyDataError) as exc:
                print(f"[WARN] Cannot read {path.name}: {exc}")
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    qc_pixels_df = _read_audit_files("*_spectral_qc_pixels.csv")
    qc_policy_df = _read_audit_files("*_spectral_qc_policy.csv")

    primary_stat = (str(df["primary_statistic"].dropna().iloc[0]).lower()
                    if "primary_statistic" in df and df["primary_statistic"].notna().any()
                    else "median")
    df = _fill_missing_water_normalised_shift(df, primary_stat)
    raw_df = df.copy()
    raw_df.to_csv(output_dir / "all_brillouin_roi_summary.csv", index=False)
    qc_input = _drop_reference_rows(raw_df)
    provenance_ready, provenance_reason = raw_csv_report_provenance_ready(
        qc_input, qc_pixels_df, qc_policy_df)
    readiness = _analysis_readiness_table(
        qc_input, qc_policy_df, provenance_reason if not provenance_ready else "")
    readiness.to_csv(output_dir / "analysis_readiness.csv", index=False)
    qc_ready = {}
    qc_reasons = {}
    for metric_name in ("shift", "width"):
        qc_ready[metric_name], qc_reasons[metric_name] = (
            spectral_qc_inference_ready(qc_input, metric_name))
        if not provenance_ready:
            qc_ready[metric_name] = False
            qc_reasons[metric_name] += " " + provenance_reason
    width_expected = ("width_analysis_value" in qc_input and
                      (pd.to_numeric(qc_input["width_analysis_value"], errors="coerce")
                       .notna().any() or
                       ("qc_width_selected" in qc_input and
                        pd.to_numeric(qc_input["qc_width_selected"], errors="coerce")
                        .fillna(0).gt(0).any())))
    df = _drop_reference_rows(_collapse_repeated_roi_rows(df, primary_stat))
    if df.empty:
        print("[STATS] No non-reference ROIs are available for inference.")
        return False
    df.to_csv(output_dir / "analysis_roi_summary.csv", index=False)
    modes = {tuple(row) for row in df[[c for c in
        ("primary_statistic", "shift_normalization_mode", "width_normalization_mode")
        if c in df]].fillna("").drop_duplicates().itertuples(index=False, name=None)}
    unit_column = "sample" if unit_column == "sample" else "sample_id"
    problems = []
    if not unit_confirmed or not experimental_unit.strip():
        problems.append("Experimental unit has not been explicitly defined and confirmed.")
    if unit_column == "sample_id" and ("sample_id" not in df or
            df["sample_id"].fillna("").astype(str).str.strip().eq("").any()):
        problems.append("Sample ID is missing on at least one non-reference ROI.")
    if len(modes) > 1:
        problems.append("Mixed normalization or primary-statistic modes need separate analyses.")
    if "treatment" in df and df["treatment"].dropna().astype(str).str.strip().nunique() < 2:
        comparison_note = "Only one treatment is present; no between-treatment comparison is possible."
    else:
        comparison_note = ""
    qc_notes = [f"{metric.capitalize()}: {qc_reasons[metric]}"
                for metric in ("shift", "width") if not qc_ready[metric]]
    if problems:
        pd.DataFrame({"issue_blocking_inference": problems}).to_csv(
            output_dir / "experimental_unit_audit.csv", index=False)
        status = {"status": "WITHHELD", "design": design_mode,
                  "experimental_unit": experimental_unit,
                  "reason": " ".join(problems + qc_notes + ([comparison_note] if comparison_note else [])),
                  "warning": "Older statistical files in this folder may be stale; do not use them."}
        pd.DataFrame([status]).to_csv(output_dir / "analysis_status.csv", index=False)
        _write_analysis_report(output_dir, status, readiness)
        print("[STATS] Inferential statistics withheld: " + " ".join(problems))
        return False

    factors = df.get("notes", pd.Series([""] * len(df))).apply(_parse_factor_notes)
    for i in range(3):
        df[f"factor{i+1}"] = factors.apply(lambda xs, j=i: xs[j] if len(xs) > j else "")
    if "root_area" in df.columns:
        df["root_area"] = df["root_area"].fillna("").astype(str).str.strip()
    df["replicate_id"] = (_replicate_key(df) if unit_column == "sample_id"
                          else "file:" + df["sample"].astype(str))
    df, design_info = _prepare_experiment_design(df, design_mode)
    all_path = output_dir / "all_brillouin_roi_summary.csv"
    print(f"[SAVED] {all_path.name} and analysis_roi_summary.csv")

    grouping_cols = list(design_info["design_cols"])
    layer_cols = []
    if "z_layer" in df.columns and df["z_layer"].astype(str).str.strip().astype(bool).any():
        layer_cols.append("z_layer")
    elif "z_slice" in df.columns and df["z_slice"].notna().any():
        layer_cols.append("z_slice")
    has_root_area = "root_area" in df.columns and df["root_area"].astype(bool).any()
    if has_root_area:
        layer_cols.insert(0, "root_area")
    analysis_grouping_cols = grouping_cols + layer_cols
    primary_stat = str(df.get("primary_statistic", pd.Series(["median"])).dropna().iloc[0]
                       if "primary_statistic" in df.columns and not df["primary_statistic"].dropna().empty
                       else "median")
    shift_norm_mode = str(df.get("shift_normalization_mode", pd.Series(["water"])).dropna().iloc[0]
                          if "shift_normalization_mode" in df.columns and not df["shift_normalization_mode"].dropna().empty
                          else "water")
    width_norm_mode = str(df.get("width_normalization_mode", pd.Series(["none"])).dropna().iloc[0]
                          if "width_normalization_mode" in df.columns and not df["width_normalization_mode"].dropna().empty
                          else "none")
    normalize_shift = _normalization_mode_label(shift_norm_mode) != "none"
    plot_order = plot_order or {}
    planned_pairs = _planned_treatment_pairs(planned_comparisons)
    design_rows = [{
        "item": "statistical_design",
        "value": "factorial" if design_info["mode"] == "factorial" else "completely randomized design",
        "detail": design_info["description"],
    }, {
        "item": "experimental_factors",
        "value": ", ".join(grouping_cols) if grouping_cols else "none detected",
        "detail": "Factors are read from GUI ROI metadata first: Line name and Treatment. Sample filename is kept as an ID, not a treatment group.",
    }, {
        "item": "line_source_column",
        "value": design_info["line_col"] or "not detected",
        "detail": "Used for conditional genotype/line contrasts when available.",
    }, {
        "item": "treatment_source_column",
        "value": design_info["treatment_col"] or "not detected",
        "detail": "Used for conditional treatment contrasts when available.",
    }, {
        "item": "z_layers",
        "value": ", ".join(str(x) for x in sorted(df[next((c for c in ("z_layer", "z_slice") if c in layer_cols), layer_cols[0])].dropna().unique())) if any(c in layer_cols for c in ("z_layer", "z_slice")) else "none detected",
        "detail": "Files named *_slice-N.csv are analysed as separate Z/depth layers.",
    }, {
        "item": "primary_statistic_selected",
        "value": primary_stat,
        "detail": "Median is recommended for overlapping/skewed ROI distributions; mean is available for normally distributed data.",
    }, {
        "item": "shift_normalisation",
        "value": _normalization_mode_label(shift_norm_mode),
        "detail": "If enabled: (sample shift primary statistic - reference primary statistic) / reference primary statistic.",
    }, {
        "item": "width_normalisation",
        "value": _normalization_mode_label(width_norm_mode),
        "detail": "Default is none; optional water or internal ROI reference uses (sample - reference) / reference.",
    }, {
        "item": "unit_of_inference",
        "value": experimental_unit.strip(),
        "detail": f"User confirmed {unit_column} identifies independently assigned units. Same-label ROI pieces are combined within map, then maps within unit ({primary_stat}); see replicate_level_data.csv. The program cannot verify physical independence.",
    }, {
        "item": "root_area",
        "value": ", ".join(sorted(x for x in df["root_area"].unique() if x)) if has_root_area else "not used",
        "detail": "Legacy column name for sample area. Areas are separate strata, not independent replicates.",
    }, {
        "item": "user_declared_treatment_contrasts",
        "value": "; ".join(f"{a} vs {b}" for a, b in planned_pairs) or "none",
        "detail": "Entered before generating this report; the software cannot verify prospectively registered hypotheses. Other all-pair comparisons are exploratory.",
    }, {
        "item": "multiple_comparisons",
        "value": "Holm",
        "detail": "Exploratory contrasts: Holm within each comparison family. Model terms: Holm within each outcome metric across tested ROIs and strata. 'significance' uses p_holm.",
    }, {
        "item": "effect_size",
        "value": "median difference with 95% bootstrap CI; model partial eta-squared and coefficient 95% CI",
        "detail": "Paired: median of within-replicate differences; unpaired: difference of medians; 2000 percentile-bootstrap resamples, seed 0. Model coefficients use sum-to-zero contrasts.",
    }, {
        "item": "outlier_scope",
        "value": ", ".join(sorted(str(x) for x in df["outlier_scope"].dropna().unique())) if "outlier_scope" in df.columns else "field (legacy files)",
        "detail": "roi: outlier filter applied to each ROI's own values (and to the reference ROI); field: applied to the whole field of view before ROI extraction.",
    }, {
        "item": "matrix_rotation_k",
        "value": ", ".join(sorted(str(x) for x in df["matrix_rotation_k"].dropna().unique())) if "matrix_rotation_k" in df.columns else "1 (legacy files)",
        "detail": "np.rot90(k) applied to every input matrix before display and analysis.",
    }, {
        "item": "significance_codes",
        "value": "ns, *, **, ***",
        "detail": "Based on Holm-adjusted p: ns p>=0.05; * p<0.05; ** p<0.01; *** p<0.001.",
    }, {
        "item": "shift_spectral_qc",
        "value": "PASS" if qc_ready["shift"] else "INFERENCE_WITHHELD",
        "detail": qc_reasons["shift"],
    }, {
        "item": "width_spectral_qc",
        "value": "PASS" if qc_ready["width"] else "INFERENCE_WITHHELD",
        "detail": qc_reasons["width"],
    }, {
        "item": "plot_order_roi_region",
        "value": ", ".join(_parse_order_text(plot_order.get("roi", ""))) or "data order",
        "detail": "Publication plot order for ROI/region labels. Blank keeps first-seen order.",
    }, {
        "item": "plot_order_line",
        "value": ", ".join(_parse_order_text(plot_order.get("line", ""))) or "data order",
        "detail": "Publication plot order for Line name/genotype labels.",
    }, {
        "item": "plot_order_treatment",
        "value": ", ".join(_parse_order_text(plot_order.get("treatment", ""))) or "control first, then data order",
        "detail": "Publication plot order for treatments. Blank automatically places control/cont/ctrl first when present.",
    }]

    shift_metric = ("shift_analysis_value",
                    "Normalized Brillouin shift" if normalize_shift else f"Brillouin shift {primary_stat} (GHz)")
    if "shift_analysis_value" not in df.columns:
        shift_metric = ("water_normalized_shift", "Water-normalized Brillouin shift")
    width_metric = ("width_analysis_value",
                    "Normalized Brillouin width" if _normalization_mode_label(width_norm_mode) != "none"
                    else f"Brillouin width {primary_stat} (GHz)")
    if "width_analysis_value" not in df.columns:
        width_metric = ("width_median_GHz", "Brillouin width median (GHz)")
    metric_info = [shift_metric, width_metric]
    rows = []
    normality_rows = []
    replicate_frames = []

    for metric, label in metric_info:
        if metric not in df.columns:
            continue
        metric_name = "width" if "width" in metric.lower() else "shift"
        if not qc_ready[metric_name]:
            continue
        dmetric = df[np.isfinite(pd.to_numeric(df[metric], errors="coerce"))].copy()
        dmetric[metric] = pd.to_numeric(dmetric[metric], errors="coerce")
        if "width" in metric.lower() and "zone" in dmetric.columns:
            dmetric = dmetric[
                ~dmetric["zone"].astype(str).str.contains("water", case=False, na=False)
            ].copy()
        if dmetric.empty:
            continue
        agg_keys = [c for c in ("analysis_line", "analysis_treatment", "analysis_group")
                    if c in dmetric.columns] + layer_cols + ["zone", "replicate_id"]
        dmetric = _aggregate_replicates(dmetric, metric, agg_keys, primary_stat)
        _rep = dmetric.copy()
        _rep.insert(0, "metric", label)
        _rep = _rep.rename(columns={metric: "replicate_value"})
        replicate_frames.append(_rep)

        normality_groupers = analysis_grouping_cols + ["zone"] if analysis_grouping_cols else ["analysis_group", "zone"]
        for keys, sub in dmetric.groupby(normality_groupers, dropna=False):
            vals = sub[metric].dropna().values
            method, p_norm, is_normal = _normality_result(vals)
            key_vals = keys if isinstance(keys, tuple) else (keys,)
            nrow = {
                "metric": label,
                "n": int(len(vals)),
                "normality_test": method,
                "normality_p_value": p_norm,
                "normal_distribution_at_alpha_0_05": is_normal,
            }
            for col, val in zip(normality_groupers, key_vals):
                nrow[col] = val
            normality_rows.append(nrow)

        groupers = analysis_grouping_cols or ["analysis_group"]
        for keys, sub in dmetric.groupby(groupers, dropna=False):
            key_vals = keys if isinstance(keys, tuple) else (keys,)
            for row in _zone_contrasts(sub, metric):
                row = {"metric": label, **row}
                for col, val in zip(groupers, key_vals):
                    row[col] = val
                rows.append(row)

        compare_groupers = ["zone"] + layer_cols
        if design_info["mode"] == "crd":
            _add_pairwise_level_tests(
                rows, dmetric, metric, label, "analysis_group", compare_groupers,
                "completely randomized design: unpaired mean/median comparison between line-treatment groups")
        else:
            if design_info["has_line"]:
                line_groupers = ["analysis_treatment"] + compare_groupers if design_info["has_treatment"] else compare_groupers
                _add_pairwise_level_tests(
                    rows, dmetric, metric, label, "analysis_line", line_groupers,
                    "factorial-layout line/genotype contrast within each treatment, zone, and Z layer; not an omnibus main effect")
            if design_info["has_treatment"]:
                treatment_groupers = ["analysis_line"] + compare_groupers if design_info["has_line"] else compare_groupers
                _add_pairwise_level_tests(
                    rows, dmetric, metric, label, "analysis_treatment", treatment_groupers,
                    "factorial-layout treatment contrast within each line/genotype, zone, and Z layer; not an omnibus main effect",
                    planned_pairs=planned_pairs or None)
            if design_info["has_line"] and design_info["has_treatment"]:
                _add_pairwise_level_tests(
                    rows, dmetric, metric, label, "analysis_group", compare_groupers,
                    "factorial-layout combination contrast within each zone and Z layer; not an interaction test")

    if replicate_frames:
        rep_path = output_dir / "replicate_level_data.csv"
        pd.concat(replicate_frames, ignore_index=True).to_csv(rep_path, index=False)
        print(f"[SAVED] {rep_path.name}")
    design_df = pd.DataFrame(design_rows)
    normality_df = pd.DataFrame(normality_rows)
    stats_df = pd.DataFrame(rows)
    rep_df_all = (pd.concat(replicate_frames, ignore_index=True)
                  if replicate_frames else pd.DataFrame())
    group_cols = [c for c in ("metric", "zone", "analysis_line", "analysis_treatment",
                              "root_area", "z_layer", "z_slice") if c in rep_df_all]
    if not rep_df_all.empty:
        group_summary = rep_df_all.groupby(group_cols, dropna=False)["replicate_value"].agg(
            n_units="count", mean="mean", median="median", sd="std").reset_index()
    else:
        group_summary = pd.DataFrame(columns=group_cols + ["n_units", "mean", "median", "sd"])
    group_summary.to_csv(output_dir / "independent_unit_group_summary.csv", index=False)
    model_assumptions, model_terms, model_coefficients = _fit_design_models(
        rep_df_all, design_info["mode"])
    for frame, filename in ((model_assumptions, "model_assumptions.csv"),
                            (model_terms, "model_effects.csv"),
                            (model_coefficients, "model_coefficients.csv")):
        frame.to_csv(output_dir / filename, index=False)
    hypotheses = []
    for metric_label in rep_df_all.get("metric", pd.Series(dtype=str)).dropna().unique():
        factors_here = (["analysis_group"] if design_info["mode"] == "crd" else
                        [c for c in ("analysis_line", "analysis_treatment")
                         if c in rep_df_all and rep_df_all[c].nunique() > 1])
        for term in factors_here + (["analysis_line:analysis_treatment"]
                                    if len(factors_here) == 2 else []):
            hypotheses.append({"metric": metric_label, "term": term,
                               "null_hypothesis": "No " + term + " effect on the unit-level ROI outcome",
                               "alternative_hypothesis": "At least one corresponding effect differs from zero",
                               "comparison_status": "omnibus model term; exploratory unless prospectively specified"})
        for left, right in planned_pairs:
            hypotheses.append({"metric": metric_label,
                               "term": f"treatment {left} vs {right} within each line and ROI",
                               "null_hypothesis": f"No difference between {left} and {right}",
                               "alternative_hypothesis": f"A difference between {left} and {right}",
                               "comparison_status": "user-declared before this report; prospective timing not verified"})
    pd.DataFrame(hypotheses, columns=["metric", "term", "null_hypothesis",
                                       "alternative_hypothesis", "comparison_status"]).to_csv(
                                           output_dir / "statistical_hypotheses.csv", index=False)
    if normality_df.empty:
        normality_df = pd.DataFrame(columns=["metric", "n", "normality_test",
                                              "normality_p_value"])
    if stats_df.empty:
        stats_df = pd.DataFrame(columns=["metric", "comparison", "test",
                                        "p_value", "p_holm", "significance"])
    design_path = output_dir / "statistical_design.csv"
    normality_path = output_dir / "normality_checks.csv"
    design_df.to_csv(design_path, index=False)
    normality_df.to_csv(normality_path, index=False)
    print(f"[SAVED] {design_path.name}")
    print(f"[SAVED] {normality_path.name}")
    stats_path = output_dir / "statistical_analysis.csv"
    stats_df.to_csv(stats_path, index=False)
    print(f"[SAVED] {stats_path.name}")

    def _metric_subset_report(kind: str, metric_contains: str,
                              workbook_name: str, tests_name: str,
                              normality_name: str, roi_name: str):
        metric_mask = stats_df.get("metric", pd.Series(dtype=str)).astype(str).str.contains(
            metric_contains, case=False, na=False)
        norm_mask = normality_df.get("metric", pd.Series(dtype=str)).astype(str).str.contains(
            metric_contains, case=False, na=False)
        meta_cols = (
            "sample", "line_name", "treatment", "sample_id", "image_id", "root_area", "replicate_id",
            "analysis_line", "analysis_treatment", "analysis_group",
            "z_slice", "z_layer", "ROI", "zone", "notes", "factor1", "factor2", "factor3"
        )
        if kind == "shift":
            roi_cols = [c for c in df.columns
                        if c in meta_cols
                        or c.startswith("shift_")
                        or c.startswith("water_")]
        else:
            roi_cols = [c for c in df.columns
                        if c in meta_cols
                        or c.startswith("width_")
                        or c == "n_width"]
        roi_df = df[roi_cols].copy()
        rep_df = (pd.concat(replicate_frames, ignore_index=True)
                  if replicate_frames else pd.DataFrame())
        if not rep_df.empty:
            rep_df = rep_df[rep_df["metric"].astype(str).str.contains(
                metric_contains, case=False, na=False)].copy()
        if kind == "width" and "zone" in roi_df.columns:
            roi_df = roi_df[
                ~roi_df["zone"].astype(str).str.contains("water", case=False, na=False)
            ].copy()
        tests_df = stats_df[metric_mask].copy() if not stats_df.empty else pd.DataFrame()
        norm_df = normality_df[norm_mask].copy() if not normality_df.empty else pd.DataFrame()
        roi_df.to_csv(output_dir / roi_name, index=False)
        tests_df.to_csv(output_dir / tests_name, index=False)
        norm_df.to_csv(output_dir / normality_name, index=False)
        print(f"[SAVED] {roi_name}")
        print(f"[SAVED] {tests_name}")
        print(f"[SAVED] {normality_name}")
        try:
            with pd.ExcelWriter(output_dir / workbook_name, engine="openpyxl") as writer:
                design_df.to_excel(writer, sheet_name="Design", index=False)
                roi_df.to_excel(writer, sheet_name="ROI_summary", index=False)
                rep_df.to_excel(writer, sheet_name="Replicate_values", index=False)
                norm_df.to_excel(writer, sheet_name="Normality_checks", index=False)
                tests_df.to_excel(writer, sheet_name="Statistical_tests", index=False)
                model_assumptions.to_excel(writer, sheet_name="Model_assumptions", index=False)
                model_terms.to_excel(writer, sheet_name="Model_effects", index=False)
                model_coefficients.to_excel(writer, sheet_name="Model_coefficients", index=False)
                group_summary.to_excel(writer, sheet_name="Unit_group_summary", index=False)
                audit_df.to_excel(writer, sheet_name="Analysis_audit", index=False)
                if not qc_pixels_df.empty and len(qc_pixels_df) <= 1_048_575:
                    qc_pixels_df.to_excel(writer, sheet_name="Spectral_QC_pixels", index=False)
                if not qc_policy_df.empty:
                    qc_policy_df.to_excel(writer, sheet_name="Spectral_QC_policy", index=False)
            print(f"[SAVED] {workbook_name}")
        except Exception as exc:
            print(f"[WARN] {workbook_name} not written ({exc}); install openpyxl for .xlsx output.")

    _metric_subset_report(
        "shift", "shift",
        "brillouin_shift_statistical_report.xlsx",
        "shift_statistical_analysis.csv",
        "shift_normality_checks.csv",
        "shift_roi_summary.csv")
    _metric_subset_report(
        "width", "width",
        "brillouin_width_statistical_report.xlsx",
        "width_statistical_analysis.csv",
        "width_normality_checks.csv",
        "width_roi_summary.csv")

    workbook_path = output_dir / "brillouin_statistical_report.xlsx"
    try:
        with pd.ExcelWriter(workbook_path, engine="openpyxl") as writer:
            design_df.to_excel(writer, sheet_name="Design", index=False)
            df.to_excel(writer, sheet_name="ROI_summary", index=False)
            (pd.concat(replicate_frames, ignore_index=True) if replicate_frames else pd.DataFrame()).to_excel(
                writer, sheet_name="Replicate_values", index=False)
            normality_df.to_excel(writer, sheet_name="Normality_checks", index=False)
            stats_df.to_excel(writer, sheet_name="Statistical_tests", index=False)
            model_assumptions.to_excel(writer, sheet_name="Model_assumptions", index=False)
            model_terms.to_excel(writer, sheet_name="Model_effects", index=False)
            model_coefficients.to_excel(writer, sheet_name="Model_coefficients", index=False)
            group_summary.to_excel(writer, sheet_name="Unit_group_summary", index=False)
            audit_df.to_excel(writer, sheet_name="Analysis_audit", index=False)
            if not qc_pixels_df.empty and len(qc_pixels_df) <= 1_048_575:
                qc_pixels_df.to_excel(writer, sheet_name="Spectral_QC_pixels", index=False)
            if not qc_policy_df.empty:
                qc_policy_df.to_excel(writer, sheet_name="Spectral_QC_policy", index=False)
        print(f"[SAVED] {workbook_path.name}")
    except Exception as exc:
        print(f"[WARN] Excel statistical report not written ({exc}); install openpyxl for .xlsx output.")

    _plot_session_boxplots(df, output_dir, design_mode=design_info["mode"],
                           plot_order=plot_order,
                           allowed_metrics={key for key, ready in qc_ready.items() if ready})
    _plot_design_summaries(rep_df_all, stats_df, output_dir)
    has_p = (("p_value" in stats_df and
              pd.to_numeric(stats_df["p_value"], errors="coerce").notna().any()) or
             not model_terms.empty)
    model_withheld = (design_info["mode"] == "factorial" and
                      not model_assumptions.empty and
                      model_assumptions["status"].ne("MODEL_INFERENCE").any())
    model_note = ""
    if model_withheld:
        reasons = model_assumptions.loc[
            model_assumptions["status"].ne("MODEL_INFERENCE"), "reason"].astype(str)
        model_note = "Factorial model withheld for some outcomes/ROIs: " + "; ".join(sorted(set(reasons)))
    partial = has_p and (not qc_ready["shift"] or
                         (width_expected and not qc_ready["width"]) or model_withheld)
    status = {"status": "PARTIAL" if partial else
                        "VALID" if has_p else "DESCRIPTIVE_ONLY",
              "design": design_info["mode"],
              "experimental_unit": experimental_unit,
              "unit_column": unit_column,
              "shift_spectral_qc": "PASS" if qc_ready["shift"] else "WITHHELD",
              "width_spectral_qc": "PASS" if qc_ready["width"] else "WITHHELD",
              "shift_qc_reason": qc_reasons["shift"],
              "width_qc_reason": qc_reasons["width"],
              "factorial_model": ("PARTIAL" if model_withheld else
                                   "MODEL_INFERENCE" if not model_terms.empty else "WITHHELD"),
              "reason": (model_note if has_p else
                         " ".join(qc_notes + ([comparison_note] if comparison_note else []))),
              "warning": (("Only QC-approved parameters were tested; check per-parameter status. "
                           "Older figures in this folder may be stale. " +
                           " ".join(qc_reasons[k] for k in ("shift", "width")
                                    if not qc_ready[k] and (k == "shift" or width_expected)) +
                           " " + model_note)
                          if partial else
                          "User-confirmed independence; physical assignment cannot be verified by software."
                          if has_p else "No QC-approved comparison had sufficient independent units for a p-value. "
                          "Older files in this folder may be stale; check this status before use.")}
    pd.DataFrame([status]).to_csv(output_dir / "analysis_status.csv", index=False)
    _write_analysis_report(output_dir, status, readiness, stats_df,
                           model_assumptions, model_terms, group_summary)
    return bool(has_p)


def _plot_design_summaries(replicates: pd.DataFrame, contrasts: pd.DataFrame,
                           output_dir: Path) -> None:
    """Unit-level interaction and contrast-interval figures, never pixel-level plots."""
    if replicates.empty:
        return
    for metric_label, data in replicates.groupby("metric", sort=False):
        kind = "width" if "width" in str(metric_label).lower() else "shift"
        if {"analysis_line", "analysis_treatment", "zone"} <= set(data) and (
                data["analysis_line"].nunique() > 1 and
                data["analysis_treatment"].nunique() > 1):
            zones = list(data["zone"].dropna().unique())[:12]
            if not zones:
                continue
            treatments = _order_values(data["analysis_treatment"], control_first=True)
            lines = _order_values(data["analysis_line"])
            fig, axes = plt.subplots((len(zones) + 1) // 2, 2,
                                     figsize=(10, max(3.2, 3.2 * ((len(zones) + 1) // 2))),
                                     squeeze=False, layout="constrained")
            for ax, zone in zip(axes.flat, zones):
                sub = data[data["zone"] == zone]
                for i, line in enumerate(lines):
                    means, lows, highs = [], [], []
                    for treatment in treatments:
                        values = pd.to_numeric(sub.loc[(sub["analysis_line"] == line) &
                            (sub["analysis_treatment"] == treatment), "replicate_value"],
                            errors="coerce").dropna().to_numpy()
                        means.append(float(np.mean(values)) if values.size else np.nan)
                        half = (float(scipy_stats.t.ppf(.975, values.size - 1) *
                                      scipy_stats.sem(values)) if values.size >= 2 else np.nan)
                        lows.append(half)
                        highs.append(half)
                    ax.errorbar(range(len(treatments)), means, yerr=[lows, highs],
                                marker="o", capsize=3, linewidth=1.5,
                                color=COLOUR_CYCLE[i % len(COLOUR_CYCLE)], label=str(line))
                ax.set(title=str(zone), xticks=range(len(treatments)),
                       xticklabels=[str(x) for x in treatments], ylabel=str(metric_label))
                ax.tick_params(axis="x", labelrotation=25)
                ax.grid(axis="y", alpha=.2)
            for ax in list(axes.flat)[len(zones):]:
                ax.set_visible(False)
            axes.flat[0].legend(title="Line", frameon=False, fontsize=8)
            fig.suptitle("Independent-unit means and 95% t intervals", fontsize=12)
            fig.savefig(output_dir / f"publication_interaction_{kind}.png", dpi=220)
            plt.close(fig)
        if contrasts.empty or "effect_ci95_low" not in contrasts:
            continue
        selected = contrasts[contrasts["metric"].astype(str).eq(str(metric_label))].copy()
        for col in ("effect_median_diff_left_minus_right", "effect_ci95_low", "effect_ci95_high"):
            selected[col] = pd.to_numeric(selected[col], errors="coerce")
        selected = selected.dropna(subset=["effect_median_diff_left_minus_right",
                                         "effect_ci95_low", "effect_ci95_high"]).head(35)
        if selected.empty:
            continue
        fig, ax = plt.subplots(figsize=(10, max(3, .42 * len(selected) + 1)), layout="constrained")
        y = np.arange(len(selected))
        effect = selected["effect_median_diff_left_minus_right"].to_numpy(dtype=float)
        low = selected["effect_ci95_low"].to_numpy(dtype=float)
        high = selected["effect_ci95_high"].to_numpy(dtype=float)
        ax.errorbar(effect, y, xerr=[np.maximum(0, effect - low),
                                   np.maximum(0, high - effect)], fmt="o",
                    color="#166b82", ecolor="#444444", capsize=2)
        ax.axvline(0, color="#555555", linestyle="--", linewidth=1)
        ax.set(yticks=y, yticklabels=[f"{r.get('comparison', '')} | "
             f"{r.get('zone', '')}" for _, r in selected.iterrows()],
             xlabel=f"Median difference, {metric_label} (95% bootstrap CI)",
             title="Exploratory unit-level contrasts")
        ax.invert_yaxis()
        ax.tick_params(axis="y", labelsize=8)
        fig.savefig(output_dir / f"publication_forest_{kind}.png", dpi=220)
        plt.close(fig)


def _plot_session_boxplots(df: pd.DataFrame, output_dir: Path,
                           design_mode: str = "factorial",
                           plot_order: dict | None = None,
                           allowed_metrics: set[str] | None = None) -> None:
    plot_order = plot_order or {}

    def _sample_key_frame(dframe):
        keys = []
        for _, row in dframe.iterrows():
            for col in ("sample_id", "image_id", "sample"):
                val = str(row.get(col, "")).strip()
                if val:
                    keys.append(val)
                    break
            else:
                keys.append("")
        return keys

    def _comparison_is_in_context(row, metric_label, context: dict):
        if metric_label.lower().split()[1] not in str(row.get("metric", "")).lower():
            return False
        comp = str(row.get("comparison", ""))
        if "zone:" not in comp:
            return False
        for col, val in context.items():
            if col in row and str(row.get(col, "")).strip() != str(val).strip():
                return False
        return True

    def _add_sig_bar(ax, x1, x2, y, text, dy):
        ax.plot([x1, x1, x2, x2], [y, y + dy, y + dy, y],
                color="black", linewidth=0.9, clip_on=False)
        ax.text((x1 + x2) / 2, y + dy, text, ha="center", va="bottom",
                fontsize=8.5, color="black", clip_on=False)

    def _publication_plot(d, metric, ylabel, measure_name, legacy_filename, stats_df, design_info):
        d = d.copy()
        d[metric] = pd.to_numeric(d[metric], errors="coerce")
        d = d[np.isfinite(d[metric])]
        if "width" in metric.lower() and "zone" in d.columns:
            d = d[~d["zone"].astype(str).str.contains("water", case=False, na=False)].copy()
        if d.empty or "zone" not in d.columns:
            return
        d, design_info = _prepare_experiment_design(d, design_info["mode"])
        if "replicate_id" not in d.columns:
            d["replicate_id"] = _replicate_key(d)
        area_col = None
        if "root_area" in d.columns:
            d["root_area"] = d["root_area"].fillna("").astype(str).str.strip()
            if d["root_area"].astype(bool).any():
                area_col = "root_area"

        z_col = None
        if ("z_layer" in d.columns and d["z_layer"].astype(str).str.strip().astype(bool).any()
                and d["z_layer"].nunique(dropna=True) > 1):
            z_col = "z_layer"
        elif ("z_slice" in d.columns and d["z_slice"].notna().any()
              and d["z_slice"].nunique(dropna=True) > 1):
            z_col = "z_slice"

        line_levels = (
            _order_values(d["analysis_line"], plot_order.get("line", ""))
            if "analysis_line" in d.columns else []
        )
        title_prefix = ""
        if design_info["mode"] == "crd":
            group_col = "analysis_group"
            group_label = "Experimental Group"
            title_tail = "by Experimental Group and Region"
            facet_parts = [z_col] if z_col else []
        else:
            if design_info["has_treatment"]:
                group_col = "analysis_treatment"
                group_label = "Treatment"
                title_tail = "by Treatment and Region"
            elif design_info["has_line"]:
                group_col = "analysis_line"
                group_label = "Line"
                title_tail = "by Line and Region"
            else:
                group_col = "analysis_group"
                group_label = "Experimental Group"
                title_tail = "by Experimental Group and Region"
            facet_parts = []
            if design_info["has_line"] and design_info["has_treatment"]:
                if len(line_levels) > 1:
                    facet_parts.append("analysis_line")
                elif len(line_levels) == 1:
                    title_prefix = f"{line_levels[0]} "
            if z_col:
                facet_parts.append(z_col)

        if area_col:
            if d[area_col].nunique() > 1:
                facet_parts.insert(0, area_col)
            else:
                title_prefix = f"{title_prefix}{d[area_col].iloc[0]} "
        # One point per declared independent unit and stratum (same as the tables).
        _agg_keys = ([c for c in (group_col, "analysis_line", "analysis_treatment", "analysis_group")
                      if c in d.columns]
                     + list(facet_parts) + ([area_col] if area_col else [])
                     + ([z_col] if z_col else [])
                     + [c for c in ("z_layer", "z_slice") if c in d.columns and c != z_col]
                     + ["zone", "replicate_id"])
        d = _aggregate_replicates(d, metric, _agg_keys, primary_stat)
        d["plot_sample_key"] = d["replicate_id"]
        if facet_parts:
            d["_plot_facet"] = d[facet_parts].fillna("").astype(str).agg(" | ".join, axis=1)
            facet_col = "_plot_facet"
        else:
            facet_col = None

        if facet_col:
            if facet_parts == ["analysis_line"]:
                facets = _order_values(d[facet_col], plot_order.get("line", ""))
            else:
                facets = _order_values(d[facet_col])
        else:
            facets = [None]

        if group_col == "analysis_treatment":
            groups = _order_values(
                d[group_col], plot_order.get("treatment", ""), control_first=True)
        elif group_col == "analysis_line":
            groups = _order_values(d[group_col], plot_order.get("line", ""))
        elif group_col == "analysis_group" and design_info["has_line"] and design_info["has_treatment"]:
            ordered_lines = _order_values(d["analysis_line"], plot_order.get("line", ""))
            ordered_treatments = _order_values(
                d["analysis_treatment"], plot_order.get("treatment", ""), control_first=True)
            present_groups = set(_order_values(d[group_col]))
            groups = [
                f"{line} | {treatment}"
                for line in ordered_lines
                for treatment in ordered_treatments
                if f"{line} | {treatment}" in present_groups
            ]
            groups.extend([g for g in _order_values(d[group_col]) if g not in groups])
        else:
            groups = _order_values(d[group_col])
        zones = _order_values(d["zone"], plot_order.get("roi", ""))
        if not groups or not zones:
            return

        colours = {z: COLOUR_CYCLE[i % len(COLOUR_CYCLE)] for i, z in enumerate(zones)}
        fig_h = max(5.6, 4.0 * len(facets))
        fig_w = max(10.5, 1.15 * len(groups) * max(2, len(zones)))
        fig, axes = plt.subplots(len(facets), 1, figsize=(fig_w, fig_h),
                                 squeeze=False, sharey=True)
        rng = np.random.default_rng(17)
        all_vals = d[metric].dropna().values
        y_span = (np.nanmax(all_vals) - np.nanmin(all_vals)) if all_vals.size else 1.0
        if not np.isfinite(y_span) or y_span <= 0:
            y_span = max(abs(float(np.nanmax(all_vals))) * 0.08, 0.01) if all_vals.size else 0.01

        _ytop = [-np.inf]
        for ax_i, facet in enumerate(facets):
            ax = axes[ax_i, 0]
            sub = d if facet is None else d[d[facet_col] == facet]
            box_positions = []
            box_labels = []
            group_centres = []
            position_lookup = {}
            pos = 1.0

            for group in groups:
                gsub = sub[sub[group_col].astype(str) == str(group)]
                if gsub.empty:
                    continue
                group_start = pos
                present_positions = []
                for zone in zones:
                    vals = gsub[gsub["zone"].astype(str) == str(zone)][metric].dropna().values
                    if vals.size == 0:
                        pos += 1.0
                        continue
                    bp = ax.boxplot(vals, positions=[pos], widths=0.58,
                                    patch_artist=True, showfliers=False,
                                    medianprops={"color": "#d95f02", "linewidth": 1.6},
                                    boxprops={"linewidth": 1.2, "color": "black"},
                                    whiskerprops={"linewidth": 1.1, "color": "black"},
                                    capprops={"linewidth": 1.1, "color": "black"})
                    for patch in bp["boxes"]:
                        patch.set_facecolor(colours[zone])
                        patch.set_alpha(0.68)
                    jitter = rng.normal(0, 0.055, size=vals.size)
                    ax.scatter(np.full(vals.size, pos) + jitter, vals, s=34,
                               color=colours[zone], edgecolor="black",
                               linewidth=0.55, zorder=4)
                    box_positions.append(pos)
                    box_labels.append(str(zone))
                    present_positions.append(pos)
                    position_lookup[(str(group), str(zone))] = pos
                    pos += 1.0

                for _sample, ssub in gsub.groupby("plot_sample_key", dropna=False):
                    points = []
                    for zone in zones:
                        zvals = ssub[ssub["zone"].astype(str) == str(zone)][metric].dropna().values
                        xpos = position_lookup.get((str(group), str(zone)))
                        if xpos is not None and zvals.size:
                            points.append((xpos, float(np.nanmedian(zvals))))
                    if len(points) >= 2:
                        points.sort(key=lambda item: item[0])
                        ax.plot([p[0] for p in points], [p[1] for p in points],
                                color="#777777", linewidth=0.75, alpha=0.8, zorder=2)

                if present_positions:
                    centre = float(np.mean(present_positions))
                    group_centres.append((centre, str(group)))
                    if len(present_positions) > 1:
                        context = {group_col: group}
                        if facet_col and facet_parts:
                            for part, val in zip(facet_parts, str(facet).split(" | ")):
                                context[part] = val
                        gmax = np.nanmax(gsub[metric].values)
                        sig_count = 0
                        _contr = {(r["zone_left"], r["zone_right"]): r
                                  for r in _zone_contrasts(gsub, metric, zones)}
                        for left, right in itertools.combinations(zones, 2):
                            x1 = position_lookup.get((str(group), str(left)))
                            x2 = position_lookup.get((str(group), str(right)))
                            if x1 is None or x2 is None:
                                continue
                            _r = _contr.get((str(left), str(right)))
                            stars = _r["significance"] if _r else "n/a"
                            if stars in ("*", "**", "***"):
                                y = gmax + y_span * (0.08 + 0.10 * sig_count)
                                _add_sig_bar(ax, x1, x2, y, stars, y_span * 0.018)
                                _ytop[0] = max(_ytop[0], y + y_span * 0.09)
                                sig_count += 1
                    ax.axvline(group_start + len(zones) - 0.5, color="#dddddd",
                               linewidth=0.8, zorder=1)
                pos += 1.25

            if np.isfinite(_ytop[0]) and _ytop[0] > ax.get_ylim()[1]:
                ax.set_ylim(top=_ytop[0])
            ax.set_xticks(box_positions)
            ax.set_xticklabels(box_labels, fontsize=8.5)
            for centre, group in group_centres:
                ax.text(centre, -0.11, group, transform=ax.get_xaxis_transform(),
                        ha="center", va="top", fontsize=9.5)
            ax.set_xlabel(group_label, labelpad=34)
            ax.set_ylabel(ylabel, fontsize=10.5)
            ax.grid(axis="y", color="#dddddd", linewidth=0.75, alpha=0.8)
            ax.set_axisbelow(True)
            for spine in ax.spines.values():
                spine.set_linewidth(1.1)
            if facet is not None:
                ax.set_title(str(facet), fontsize=11, fontweight="bold", pad=8)

        if not title_prefix and design_info["mode"] == "factorial" and design_info["has_line"] and not design_info["has_treatment"]:
            title_prefix = f"{groups[0]} " if len(groups) == 1 else ""
        fig.suptitle(f"{title_prefix}Brillouin {measure_name} {title_tail}",
                     fontsize=14, fontweight="bold", y=0.985)

        handles = [
            matplotlib.patches.Patch(facecolor=colours[z], edgecolor="black", alpha=0.68, label=str(z))
            for z in zones
        ]
        handles.append(Line2D([0], [0], color="#777777", linewidth=0.9, label="same sample"))
        handles.append(Line2D([0], [0], marker="o", color="none", markerfacecolor="#888888",
                              markeredgecolor="black", markersize=6.5, label="independent unit"))
        fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.12, 0.030),
                   ncol=min(len(handles), 5), frameon=False, fontsize=8.5)
        fig.text(0.985, 0.004, "Holm-adjusted within each group:  *** p < 0.001   ** p < 0.01   * p < 0.05;  ns not drawn.  "
                 "Points = declared independent units; full results in statistical_analysis.csv",
                 ha="right", va="bottom", fontsize=7.5)
        fig.tight_layout(rect=[0.035, 0.085, 0.985, 0.95])

        design_tag = "factorial" if design_info["mode"] == "factorial" else "crd"
        safe_measure = measure_name.lower().replace(" ", "_")
        pub_png = output_dir / f"publication_boxplot_{safe_measure}_{design_tag}.png"
        pub_pdf = output_dir / f"publication_boxplot_{safe_measure}_{design_tag}.pdf"
        legacy_path = output_dir / legacy_filename
        fig.savefig(pub_png, dpi=450, bbox_inches="tight", facecolor="white")
        fig.savefig(pub_pdf, bbox_inches="tight", facecolor="white")
        fig.savefig(legacy_path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"[SAVED] {pub_png.name}")
        print(f"[SAVED] {pub_pdf.name}")
        print(f"[SAVED] {legacy_path.name}")

    primary_stat = str(df.get("primary_statistic", pd.Series(["median"])).dropna().iloc[0]
                       if "primary_statistic" in df.columns and not df["primary_statistic"].dropna().empty
                       else "median")
    shift_norm_mode = str(df.get("shift_normalization_mode", pd.Series(["water"])).dropna().iloc[0]
                          if "shift_normalization_mode" in df.columns and not df["shift_normalization_mode"].dropna().empty
                          else "water")
    width_norm_mode = str(df.get("width_normalization_mode", pd.Series(["none"])).dropna().iloc[0]
                          if "width_normalization_mode" in df.columns and not df["width_normalization_mode"].dropna().empty
                          else "none")
    normalize_shift = _normalization_mode_label(shift_norm_mode) != "none"
    shift_metric = "shift_analysis_value" if "shift_analysis_value" in df.columns else "water_normalized_shift"
    shift_label = ("Normalized Brillouin shift"
                   if normalize_shift else f"Brillouin shift {primary_stat} (GHz)")
    width_metric = "width_analysis_value" if "width_analysis_value" in df.columns else "width_median_GHz"
    metrics = [
        (shift_metric, shift_label, "Shift", "paired_boxplot_shift_analysis_by_zone.png"),
        (width_metric,
         "Normalized Brillouin width" if _normalization_mode_label(width_norm_mode) != "none"
         else f"Brillouin width {primary_stat} (GHz)",
         "Width",
         "paired_boxplot_width_by_zone.png"),
    ]
    stats_path = output_dir / "statistical_analysis.csv"
    try:
        stats_df = pd.read_csv(stats_path) if stats_path.exists() else pd.DataFrame()
    except Exception:
        stats_df = pd.DataFrame()
    df, design_info = _prepare_experiment_design(df, design_mode)
    for metric, ylabel, measure_name, filename in metrics:
        if allowed_metrics is not None and measure_name.lower() not in allowed_metrics:
            continue
        if metric not in df.columns:
            continue
        _publication_plot(df, metric, ylabel, measure_name, filename, stats_df, design_info)


# ═══════════════════════════════════════════════════════════════════════════════
# Session config
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class SessionConfig:
    samples:       list[dict] = field(default_factory=list)
    zones:         list[str]  = field(default_factory=list)
    water_enabled: bool       = True
    normalize_shift: bool     = True
    shift_normalization_mode: str = "water"
    width_normalization_mode: str = "none"
    primary_stat:   str       = "median"
    stats_design:   str       = "factorial"
    planned_comparisons: str  = ""
    experimental_unit: str    = ""
    unit_column: str          = "sample_id"
    unit_confirmed: bool      = False
    plot_order:     dict      = field(default_factory=dict)
    flip_lr:       bool       = False
    rotate_k:      int        = 1        # np.rot90 k applied to every input matrix
    outlier_scope: str        = "roi"    # "roi" (per-ROI values) or "field" (whole image)
    spectral_qc_mode: str     = "csv_unverified"
    output_dir:    Path       = field(default_factory=lambda: Path("."))


# ═══════════════════════════════════════════════════════════════════════════════
# Graphical launcher  (tkinter)
# ═══════════════════════════════════════════════════════════════════════════════

def run_launcher() -> SessionConfig | None:
    """
    Show the graphical launcher for session configuration.

    Collects data sources (folder or individual CSV+BF pairs), options
    (water ROI, flip), and output folder.  Returns a SessionConfig on
    "Start Analysis →", or None if the window is closed without starting.
    Requires tkinter; falls back to None if absent (use --folder instead).
    """
    if not _HAS_TK:
        print("[WARN] tkinter not available; use --folder argument.")
        return None

    result: list[SessionConfig | None] = [None]
    root = tk.Tk()
    root.title(f"Brillouin Suite  v{_VERSION}")
    root.resizable(False, False)
    root.configure(bg="#f5f5f5")
    PAD = dict(padx=10, pady=3)

    def _hsep(row):
        tk.Frame(root, height=1, bg="#cccccc").grid(
            row=row, column=0, columnspan=3,
            sticky="ew", padx=8, pady=3)

    def _hdr(row, text):
        tk.Label(root, text=text, font=("Helvetica", 8, "bold"),
                 fg="#555555", bg="#f5f5f5").grid(
            row=row, column=0, columnspan=3,
            sticky="w", padx=12, pady=(4, 1))

    # title
    tk.Label(root, text=f"Brillouin Suite   v{_VERSION}",
             font=("Helvetica", 15, "bold"),
             bg="#f5f5f5", fg="#222222").grid(
        row=0, column=0, columnspan=3, pady=(14, 2))
    tk.Label(root,
             text="Comprehensive GUI for Brillouin microscopy ROI analysis\n"
                  "pip install numpy pandas matplotlib scipy Pillow openpyxl h5py",
             font=("Helvetica", 8), fg="#777777",
             bg="#f5f5f5", justify=tk.CENTER).grid(
        row=1, column=0, columnspan=3, pady=(0, 8))

    # ── data source ─────────────────────────────────────────────────────────
    _hsep(2); _hdr(5, "BMICRO CSV DATA SOURCE")

    folder_var   = tk.StringVar(value="(no folder selected)")
    n_sample_var = tk.StringVar(value="")
    samples_ref: list[list[dict]] = [[]]

    def _browse_folder():
        d = filedialog.askdirectory(title="Select BMicro CSV data folder")
        if not d:
            return
        folder_var.set(d)
        found = find_sample_triplets(Path(d))
        samples_ref[0] = found
        out_var.set(str(Path(d) / "output"))
        n = len(found)
        n_sample_var.set(
            f"✓  {n} sample(s) found" if n
            else "⚠  No samples found in this folder")
        for s in found:
            print(f"  {s['name']}")

    def _add_files():
        csv = filedialog.askopenfilename(
            title="Select Brillouin shift CSV",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if not csv:
            return
        bf = filedialog.askopenfilename(
            title="Select matching bright-field image",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.tif *.tiff"),
                       ("All files", "*.*")])
        if not bf:
            return
        discovered = next((sample for sample in find_sample_triplets(Path(csv).parent)
                           if Path(sample["csv_path"]).resolve() == Path(csv).resolve()), None)
        sample = dict(discovered) if discovered else {
            "name": Path(csv).stem, "csv_path": Path(csv),
            "h5_path": matching_h5_for_shift(Path(csv))}
        sample["bf_img"] = Path(bf)
        samples_ref[0].append(sample)
        name = sample["name"]
        n = len(samples_ref[0])
        n_sample_var.set(f"✓  {n} sample(s)  (last: {name})")
        if not out_var.get() or "output" not in out_var.get():
            out_var.set(str(Path(csv).parent / "output"))

    tk.Button(root, text="Browse Folder…",
              command=_browse_folder, width=16).grid(
        row=6, column=0, **PAD, sticky="w")
    tk.Button(root, text="Add Files…",
              command=_add_files, width=16).grid(
        row=6, column=1, **PAD, sticky="w")
    tk.Label(root, textvariable=folder_var, fg="#444444", bg="#f5f5f5",
             wraplength=360, anchor="w",
             font=("Courier", 7)).grid(
        row=7, column=0, columnspan=3, sticky="w", padx=12, pady=1)
    tk.Label(root, textvariable=n_sample_var, fg="#2a7a2a", bg="#f5f5f5",
             font=("Helvetica", 8, "bold")).grid(
        row=8, column=0, columnspan=3, sticky="w", padx=12, pady=2)

    # ── options ──────────────────────────────────────────────────────────────
    _hsep(9); _hdr(10, "OPTIONS")
    flip_var = tk.BooleanVar(value=False)
    shift_norm_var = tk.StringVar(value="water")
    width_norm_var = tk.StringVar(value="none")
    primary_stat_var = tk.StringVar(value="median")
    tk.Checkbutton(root, text="Flip matrix left-right",
                   variable=flip_var,
                   bg="#f5f5f5", justify=tk.LEFT).grid(
        row=11, column=0, columnspan=3, sticky="w", padx=14, pady=1)
    tk.Label(root, text="Shift normalization:",
             font=("Helvetica", 8), fg="#444444", bg="#f5f5f5").grid(
        row=12, column=0, sticky="w", padx=14, pady=1)
    tk.Radiobutton(root, text="Water", variable=shift_norm_var, value="water",
                   bg="#f5f5f5").grid(row=12, column=1, sticky="w", padx=4, pady=1)
    tk.Radiobutton(root, text="None", variable=shift_norm_var, value="none",
                   bg="#f5f5f5").grid(row=12, column=2, sticky="w", padx=4, pady=1)
    tk.Radiobutton(root, text="Internal ROI", variable=shift_norm_var, value="internal_roi",
                   bg="#f5f5f5").grid(row=12, column=3, sticky="w", padx=4, pady=1)
    tk.Label(root, text="Width normalization:",
             font=("Helvetica", 8), fg="#444444", bg="#f5f5f5").grid(
        row=13, column=0, sticky="w", padx=14, pady=1)
    tk.Radiobutton(root, text="None", variable=width_norm_var, value="none",
                   bg="#f5f5f5").grid(row=13, column=1, sticky="w", padx=4, pady=1)
    tk.Radiobutton(root, text="Water", variable=width_norm_var, value="water",
                   bg="#f5f5f5").grid(row=13, column=2, sticky="w", padx=4, pady=1)
    tk.Radiobutton(root, text="Internal ROI", variable=width_norm_var, value="internal_roi",
                   bg="#f5f5f5").grid(row=13, column=3, sticky="w", padx=4, pady=1)
    tk.Label(root, text="Primary statistic for analysis:",
             font=("Helvetica", 8), fg="#444444", bg="#f5f5f5").grid(
        row=14, column=0, sticky="w", padx=14, pady=1)
    tk.Radiobutton(root, text="Median (recommended)",
                   variable=primary_stat_var, value="median",
                   bg="#f5f5f5").grid(row=14, column=1, sticky="w", padx=4, pady=1)
    tk.Radiobutton(root, text="Mean",
                   variable=primary_stat_var, value="mean",
                   bg="#f5f5f5").grid(row=14, column=2, sticky="w", padx=4, pady=1)
    tk.Label(root,
             text="Tip: for Internal ROI, name one ROI internal_control or normalization_control.",
             font=("Helvetica", 7), fg="#888888", bg="#f5f5f5").grid(
        row=15, column=0, columnspan=3, sticky="w", padx=14, pady=0)

    # ── output folder ────────────────────────────────────────────────────────
    rotate_var = tk.BooleanVar(value=True)
    scope_var = tk.StringVar(value="roi")
    tk.Checkbutton(root, text="Rotate matrix 90° (vendor export orientation)",
                   variable=rotate_var,
                   bg="#f5f5f5", justify=tk.LEFT).grid(
        row=16, column=0, columnspan=3, sticky="w", padx=14, pady=1)
    tk.Label(root, text="Outlier filter applied to:",
             font=("Helvetica", 8), fg="#444444", bg="#f5f5f5").grid(
        row=17, column=0, sticky="w", padx=14, pady=1)
    tk.Radiobutton(root, text="Each ROI (recommended)", variable=scope_var, value="roi",
                   bg="#f5f5f5").grid(row=17, column=1, sticky="w", padx=4, pady=1)
    tk.Radiobutton(root, text="Whole field", variable=scope_var, value="field",
                   bg="#f5f5f5").grid(row=17, column=2, sticky="w", padx=4, pady=1)

    _hsep(18); _hdr(19, "OUTPUT FOLDER")
    out_var = tk.StringVar(value="(will be set when you browse a folder)")
    tk.Entry(root, textvariable=out_var, width=44,
             font=("Courier", 7)).grid(
        row=20, column=0, columnspan=2, padx=12, pady=2, sticky="ew")

    def _browse_out():
        d = filedialog.askdirectory(title="Select output folder")
        if d:
            out_var.set(d)

    tk.Button(root, text="Browse…", command=_browse_out,
              width=8).grid(row=20, column=2, padx=4, pady=2)

    # ── bottom bar ───────────────────────────────────────────────────────────
    _hsep(21)
    bot = tk.Frame(root, bg="#f5f5f5")
    bot.grid(row=22, column=0, columnspan=3, pady=10)

    def _show_help():
        hw = tk.Toplevel(root)
        hw.title("Quick Reference")
        hw.configure(bg="#f5f5f5")
        t = tk.Text(hw, width=62, height=32, font=("Courier", 9),
                    bg="#f9f9f9", wrap=tk.WORD)
        t.insert(tk.END, _HELP_TEXT)
        t.configure(state=tk.DISABLED)
        t.pack(padx=8, pady=8)
        tk.Button(hw, text="Close", command=hw.destroy).pack(pady=4)

    def _start():
        slist = samples_ref[0]
        if not slist:
            messagebox.showwarning(
                "No samples",
                "Please select a folder or add files first.")
            return
        out_s    = out_var.get().strip()
        out_path = (Path(out_s).resolve()
                    if out_s and "will be set" not in out_s
                    else Path(folder_var.get()) / "output")
        result[0] = SessionConfig(
            samples       = slist,
            zones         = [],
            water_enabled = True,   # always on; Water ROI is configured per-sample
            normalize_shift = shift_norm_var.get() != "none",
            shift_normalization_mode = shift_norm_var.get(),
            width_normalization_mode = width_norm_var.get(),
            primary_stat   = primary_stat_var.get(),
            flip_lr       = flip_var.get(),
            rotate_k      = 1 if rotate_var.get() else 0,
            outlier_scope = scope_var.get(),
            spectral_qc_mode = "csv_unverified",
            output_dir    = out_path,
        )
        root.destroy()

    tk.Button(bot, text="?  Help", command=_show_help,
              width=10).pack(side=tk.LEFT, padx=8)
    tk.Button(bot, text="Start Analysis  →",
              command=_start,
              bg="#27ae60", fg="white",
              font=("Helvetica", 11, "bold"),
              width=20).pack(side=tk.LEFT, padx=8)

    root.mainloop()
    return result[0]


# ═══════════════════════════════════════════════════════════════════════════════
# Main analysis window
# ═══════════════════════════════════════════════════════════════════════════════

class FastTextBox(TextBox):
    """Repaint the edited box locally when the canvas supports it."""

    def _repaint(self):
        canvas = self.ax.figure.canvas
        if not (canvas.supports_blit and hasattr(canvas, "get_renderer")):
            canvas.draw_idle()
            return
        box = self.ax.bbox
        extent = self.text_disp.get_window_extent(canvas.get_renderer())
        # A long label may have painted beyond the axes. Clear that region
        # on the first edit that makes the label fit inside the box again.
        overflow = extent.x1 >= box.x1 - 1
        previous = getattr(self, "_overflow", False)
        self._overflow = overflow
        if overflow or previous:
            canvas.draw_idle()
            return
        self.ax.draw_artist(self.ax)
        canvas.blit(box)

    def stop_typing(self):
        # Matplotlib also calls this on every inactive text box on a click.
        # Let the installed version release its own focus and key locks.
        if self.capturekeystrokes:
            super().stop_typing()

    def _motion(self, event):
        if self.ignore(event):
            return
        c = self.hovercolor if self.ax.contains(event)[0] else self.color
        if not matplotlib.colors.same_color(c, self.ax.get_facecolor()):
            self.ax.set_facecolor(c)
            if self.drawon:
                self._repaint()

    def _rendercursor(self):
        canvas = self.ax.figure.canvas
        if not (canvas.supports_blit and hasattr(canvas, "get_renderer")):
            return super()._rendercursor()
        if getattr(canvas, "renderer", None) is None:
            canvas.draw()
        text = self.text_disp.get_text()
        before = text[:self.cursor_index]
        self.text_disp.set_text(before)
        bb = self.text_disp.get_window_extent()
        self.text_disp.set_text(before or ",")
        ref = self.text_disp.get_window_extent()
        if bb.y0 == bb.y1:
            bb.y0 -= ref.height / 2
            bb.y1 += ref.height / 2
        x = bb.x0 if not before else bb.x0 + ref.width
        self.text_disp.set_text(text)
        x, y0 = self.ax.transAxes.inverted().transform((x, bb.y0))
        _, y1 = self.ax.transAxes.inverted().transform((bb.x0, bb.y1))
        self.cursor.set(segments=[[(x, y0), (x, y1)]], visible=True,
                        transform=self.ax.transAxes)
        self._repaint()


def run_suite(config: SessionConfig) -> None:  # noqa: C901
    """
    Open the main matplotlib analysis window and process all samples.

    Layout: 20×11-inch figure split into:
      Top half  — BF image (left), Brillouin heatmap (centre),
                  ROI distribution plot + stats panel (right).
      Bottom strip — drawing mode, zone label, draw-target toggle,
                     action buttons, outlier controls, colormap selector.

    Per-sample state lives in two plain dicts:
      sdata — raw data loaded from disk (image arrays, matrix, dimensions)
      state — UI/drawing state (phase, ROIs, mode, draw_target, …)
    Both are rebuilt fresh for each new sample via load_sample().
    """
    if not config.samples:
        print("[ERROR] No samples to process.")
        return
    config.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Output → {config.output_dir}")

    # ── figure layout ────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(20, 11))
    fig.patch.set_facecolor(_BG)
    title_txt = fig.suptitle("", fontsize=9, color=_TXT_DIM, y=0.999)

    _tk = dict(fontsize=8, color=_TXT, pad=3)

    ax      = fig.add_axes([0.01, 0.40, 0.30, 0.58])   # BF image (reference)
    ax_fc   = fig.add_axes([0.33, 0.40, 0.30, 0.58])   # Brillouin heatmap (draw here)
    ax_dist = fig.add_axes([0.66, 0.63, 0.32, 0.35])   # distribution (top of right col)
    for a in (ax, ax_fc):
        a.set_axis_off()
    ax.set_title("Bright field  |  reference", **_tk)
    ax_fc.set_title("Brillouin shift  (GHz)  |  draw ROIs here", **_tk)
    ax_dist.set_title("ROI distribution  (GHz)", **_tk)
    ax_dist.set_facecolor(_BG)
    for sp in ax_dist.spines.values():
        sp.set_edgecolor(_RULE)
    ax_dist.tick_params(colors=_TXT, labelsize=7)
    ax_dist.set_xlabel("")   # label moved into title to avoid overlap with bottom strip

    # histogram panel — sits between the distribution plot and the bottom strip
    ax_hist = fig.add_axes([0.66, 0.40, 0.32, 0.21])
    ax_hist.set_facecolor(_BG)
    for sp in ax_hist.spines.values():
        sp.set_edgecolor(_RULE)
    ax_hist.tick_params(colors=_TXT, labelsize=6)
    ax_hist.set_title("Full-map histogram", fontsize=7, color=_TXT, pad=2)

    # stats panel — compact strip at the very bottom of the right column,
    # below all outlier controls (which occupy y≈0.062 to 0.370)
    ax_sp = fig.add_axes([0.66, 0.01, 0.32, 0.048])
    ax_sp.set_axis_off()
    ax_sp.set_facecolor(_BG)
    stats_txt = ax_sp.text(0.01, 0.99, "",
                            transform=ax_sp.transAxes, fontsize=5.5,
                            color=_TXT, va="top", fontfamily="monospace")

    # persistent image objects
    _CMAPS    = ["viridis", "inferno", "plasma", "RdYlBu_r", "YlGnBu"]
    _ph       = np.zeros((2, 2, 3), dtype=np.uint8)
    _im_bf    = ax.imshow(_ph, aspect="auto")
    _im_fc    = ax_fc.imshow(np.zeros((2, 2)), cmap="inferno", aspect="auto")
    _im_qc    = ax_fc.imshow(np.zeros((2, 2, 4), dtype=np.uint8),
                             aspect="auto", interpolation="nearest", zorder=3)
    cbar      = fig.colorbar(_im_fc, ax=ax_fc, fraction=0.046, pad=0.02)
    cbar.set_label("GHz", color=_TXT_DIM, fontsize=7)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=_TXT_DIM, fontsize=6)

    # contour tracker
    _cs: dict[str, list] = {"bf": [], "fc": []}

    def _rm_cs(cs):
        try:
            cs.remove()
        except (AttributeError, NotImplementedError, TypeError):
            for c in getattr(cs, "collections", []):
                try:
                    c.remove()
                except Exception:
                    pass

    def _clear_cs(side):
        for cs in _cs[side]:
            _rm_cs(cs)
        _cs[side].clear()

    def _set_image(im_obj, target_ax, arr):
        h, w = arr.shape[:2]
        im_obj.set_data(np.array(arr, copy=True))
        im_obj.set_extent([-0.5, w - 0.5, h - 0.5, -0.5])
        target_ax.set_xlim(-0.5, w - 0.5)
        target_ax.set_ylim(h - 0.5, -0.5)
        target_ax.set_aspect("equal")
        im_obj.changed()

    def _set_fc_image(M):
        h, w = M.shape
        _im_fc.set_data(M)
        _im_fc.set_extent([-0.5, w - 0.5, h - 0.5, -0.5])
        ax_fc.set_xlim(-0.5, w - 0.5)
        ax_fc.set_ylim(h - 0.5, -0.5)
        ax_fc.set_aspect("equal")

    qc_map_status = ax_fc.text(
        0.01, 0.02, "", transform=ax_fc.transAxes, fontsize=7.5,
        ha="left", va="bottom", zorder=20,
        bbox={"facecolor": "white", "edgecolor": "#777777", "alpha": 0.92})

    def _update_qc_overlay():
        ids = sdata.get("source_id_map")
        shape = np.asarray(state.get("M_use")).shape if state.get("M_use") is not None else (2, 2)
        rgba = np.zeros((*shape, 4), dtype=np.uint8)
        qc_map_status.set_visible(False)
        if (ids is not None and np.asarray(ids).shape == shape and
                sdata.get("qc_overlay_visible", True) and
                state.get("map_source") in ("shift", "width")):
            metric = "width" if state.get("map_source") == "width" else "shift"
            selected = np.zeros(shape, dtype=bool)
            for roi in state.get("rois", []):
                mask = np.asarray(roi["mask"], dtype=bool)
                if mask.shape == shape:
                    selected |= mask
            water_mask = state.get("water_mask")
            if water_mask is not None and np.asarray(water_mask).shape == shape:
                selected |= np.asarray(water_mask, dtype=bool)
            selected_ids = np.unique(ids[selected & (ids >= 0)])
            if selected_ids.size:
                selected = np.isin(ids, selected_ids)
            codes = np.zeros(max(int(np.max(ids)) + 1, 1), dtype=np.uint8)
            policy = sdata.get("qc_policy", SPECTRAL_QC_DEFAULTS)
            for source_id, record in sdata.get("qc_records", {}).items():
                source_id = int(source_id)
                if 0 <= source_id < codes.size:
                    codes[source_id] = {"accepted": 1, "review": 2,
                                        "rejected": 3, "unverified": 4}.get(
                                            spectral_qc_effective_status(
                                                record, metric, policy), 0)
            shown = codes[np.clip(ids, 0, codes.size - 1)]
            shown = np.where(selected & (ids >= 0), shown, 0)
            if not _qc_required():
                shown[:] = np.where(selected & (ids >= 0), 4, 0)
            shown = np.where(selected & (ids >= 0) & (shown == 0), 4, shown)
            for code, color in ((1, (20, 170, 70, 175)),
                                (2, (245, 175, 25, 190)),
                                (3, (225, 45, 45, 200)),
                                (4, (110, 110, 110, 100))):
                rgba[shown == code] = color
            if selected.any():
                counts = spectral_qc_counts(
                    selected, ids, sdata.get("qc_records", {}), metric, policy)
                if not _qc_required():
                    counts = {**counts, "unverified": counts["selected"],
                              "accepted": 0, "review": 0, "rejected": 0}
                selected_ids = set(np.asarray(ids)[selected & (ids >= 0)].astype(int))
                csv_alerts = sum(bool(sdata.get("qc_records", {}).get(
                    str(source_id), {}).get(f"csv_{metric}_difference_alert"))
                    for source_id in selected_ids)
                source_note = (
                    f"\nFit/CSV alerts {csv_alerts}; " +
                    ("provenance confirmed" if policy.get("raw_csv_provenance_confirmed")
                     else "provenance pending")
                    if any(sdata.get("qc_records", {}).get(
                        str(source_id), {}).get("fit_source") == "raw_reconstruction"
                        for source_id in selected_ids) else "")
                qc_map_status.set_text(
                    f"{metric.title()} fit QC (source pixels)\n"
                    f"Green accepted {counts['accepted']} | Amber review {counts['review']}\n"
                    f"Red rejected {counts['rejected']} | Gray unchecked {counts['unverified']}"
                    + source_note)
                qc_map_status.set_visible(True)
        _im_qc.set_data(rgba)
        _im_qc.set_extent(_im_fc.get_extent())
        _im_qc.set_visible(sdata.get("qc_overlay_visible", True))

    # ── bottom strip helpers ─────────────────────────────────────────────────
    def _slabel(x, y, text):
        fig.text(x, y, text, fontsize=6.5, color=_TXT_DIM,
                 style="italic", ha="left", va="bottom")

    # Zone A — drawing mode radio
    _slabel(0.01, 0.386, "DRAWING MODE")
    fig.text(0.01, 0.373, "B/P/O/E/R keys switch mode", color=_TXT_DIM, fontsize=5.5)
    ax_mode = fig.add_axes([0.01, 0.035, 0.14, 0.345])
    ax_mode.set_facecolor(_BG)
    for sp in ax_mode.spines.values():
        sp.set_edgecolor(_RULE)
    radio_mode = RadioButtons(
        ax_mode,
        ("Brush", "Pick", "Polygon", "Ellipse", "Ellipse Ring"),
        active=0)
    for lbl in radio_mode.labels:
        lbl.set_color(_TXT); lbl.set_fontsize(8.5)

    # Zone A2 — radius + expand sliders
    _slabel(0.17, 0.386, "BRUSH / RING px")
    ax_rad = fig.add_axes([0.17, 0.326, 0.12, 0.028])
    ax_rad.set_facecolor(_BG)
    s_radius = Slider(ax_rad, "", 0, 20, valinit=0, valstep=1,
                      color="#e94560", track_color=_RULE)
    s_radius.valtext.set_color(_TXT); s_radius.valtext.set_fontsize(9)

    _slabel(0.17, 0.286, "ELLIPSE EXPAND px")
    ax_exp = fig.add_axes([0.17, 0.232, 0.12, 0.028])
    ax_exp.set_facecolor(_BG)
    s_expand = Slider(ax_exp, "", 0, 20, valinit=0, valstep=1,
                      color="#17becf", track_color=_RULE)
    s_expand.valtext.set_color(_TXT); s_expand.valtext.set_fontsize(9)

    # Zone B - metadata for the next ROI
    _slabel(0.31, 0.386, "ROI METADATA")

    _meta_axes = []
    def _meta_box(y, label, initial=""):
        fig.text(0.31, y + 0.006, label, color=_TXT_DIM, fontsize=6.5,
                 ha="left", va="center")
        ax_box = fig.add_axes([0.365, y - 0.006, 0.095, 0.030])
        ax_box.set_facecolor(_BG)
        for sp in ax_box.spines.values():
            sp.set_edgecolor(_RULE)
        tb = FastTextBox(ax_box, "", initial=initial,
                     color="white", hovercolor="#f0f0f0")
        tb.label.set_fontsize(7)
        _meta_axes.append(ax_box)
        return tb

    tb_zone      = _meta_box(0.350, "ROI label", "")
    tb_genotype  = _meta_box(0.311, "Line name", "")
    tb_treatment = _meta_box(0.272, "Treatment", "")
    tb_plant     = _meta_box(0.233, "Sample ID", "")
    tb_root_area = _meta_box(0.194, "Sample area", "")
    tb_image_id  = _meta_box(0.155, "Image ID", "")
    notes_tb     = _meta_box(0.116, "Notes", "")
    ax_prev_sample = fig.add_axes([0.310, 0.066, 0.050, 0.035])
    btn_prev_sample = Button(ax_prev_sample, "< Prev", color="#e8ecf0", hovercolor="#c8d4e0")
    btn_prev_sample.label.set_fontsize(7); btn_prev_sample.label.set_color(_TXT)
    ax_update_labels = fig.add_axes([0.365, 0.066, 0.095, 0.035])
    btn_update_labels = Button(ax_update_labels, "Update\nLabels", color="#fff3cc", hovercolor="#ffe199")
    btn_update_labels.label.set_fontsize(7); btn_update_labels.label.set_color("#7a5200")

    # Draw-target selector: choose which image to draw ROIs on
    _slabel(0.17, 0.190, "DRAW ROIs ON")
    ax_draw_target = fig.add_axes([0.17, 0.035, 0.12, 0.145])
    ax_draw_target.set_facecolor(_BG)
    for sp in ax_draw_target.spines.values():
        sp.set_edgecolor(_RULE)
    radio_draw_target = RadioButtons(
        ax_draw_target,
        ("Shift map  *", "Width map", "Intensity", "Brightfield"),
        active=0)
    for lbl in radio_draw_target.labels:
        lbl.set_color(_TXT); lbl.set_fontsize(8.5)
    # * marks the default recommended drawing surface

    # vertical divider A|B
    fig.add_artist(matplotlib.lines.Line2D(
        [0.48, 0.48], [0.01, 0.39],
        transform=fig.transFigure,
        color=_RULE, linewidth=1.0, zorder=10))

    # Zone C — action buttons
    # Row base y=0.318 keeps all 3 rows + alignment button within the strip
    # without touching vmin/vmax (y=0.055–0.097) or ACTIONS label (y=0.386).
    _slabel(0.490, 0.386, "ACTIONS")
    _bx0, _bw, _bh, _bgap = 0.490, 0.047, 0.065, 0.002

    _analysis_btn_axes: list = []   # axes to hide during alignment phase

    def _mkbtn(col, row, label, bg="#e8ecf0", hover="#c8d4e0"):
        x = _bx0 + col * (_bw + _bgap)
        y = 0.318 - row * (_bh + 0.006)
        a = fig.add_axes([x, y, _bw, _bh])
        b = Button(a, label, color=bg, hovercolor=hover)
        b.label.set_fontsize(7); b.label.set_color(_TXT)
        _analysis_btn_axes.append(a)
        return b

    btn_apply = _mkbtn(0, 0, "Apply\nROI")
    btn_undo  = _mkbtn(1, 0, "Undo")
    btn_clear = _mkbtn(2, 0, "Clear all", "#fde0e0", "#f5b0b0")
    btn_next  = _mkbtn(0, 1, "Export…\n& Next", "#d4f0d4", "#a8e0a8")
    btn_skip  = _mkbtn(1, 1, "Skip")
    if config.water_enabled:
        btn_water = _mkbtn(2, 1, "Water\nROI", "#d4eef8", "#a8d8f0")
        btn_water.label.set_color("#006688")
    else:
        btn_water = None
    btn_fig   = _mkbtn(0, 2, "Pub. Figure",    "#f4e8f8", "#e0c8f0")
    btn_fig.label.set_color("#5500aa")
    btn_batch = _mkbtn(1, 2, "Reprocess\nAll", "#f0e8d8", "#e0c8a0")
    btn_batch.label.set_color("#885500")
    btn_stats = _mkbtn(2, 2, "Stats\nReport", "#e8f0ff", "#c8d8ff")
    btn_stats.label.set_color("#224488")

    # Alignment controls live in a floating tkinter window (opened on demand).
    # These containers hold the window reference and a live pair-count StringVar.
    _align_win:           list = [None]   # tk.Toplevel reference
    _align_pair_count_var: list = [None]  # tk.StringVar for live pair count

    # "Improve Alignment" button — sits below row 2 buttons, clear of vmin/vmax above
    # Row 2 bottom = 0.318 - 2*(0.065+0.006) = 0.176; vmin/vmax top = 0.097
    _al_here_y = 0.105
    ax_al_here = fig.add_axes([_bx0, _al_here_y, 2 * _bw + _bgap, _bh])
    btn_al_here = Button(ax_al_here, "Improve Alignment ↻",
                         color="#e8f4e8", hovercolor="#c0e0c0")
    btn_al_here.label.set_fontsize(8); btn_al_here.label.set_color("#226622")
    ax_zlink = fig.add_axes([_bx0 + 2 * (_bw + _bgap), _al_here_y, _bw, _bh])
    btn_zlink = Button(ax_zlink, "Z Link [ ]\nROIs", color="#e8f4ff", hovercolor="#c4def8")
    btn_zlink.label.set_fontsize(7); btn_zlink.label.set_color("#225588")
    _analysis_btn_axes.append(ax_zlink)
    _zlink = {"enabled": False, "stack_key": None, "template": None}

    # vmin / vmax text boxes
    _vx0, _vx1 = _bx0, _bx0 + _bw + _bgap
    _vby, _vbh = 0.055, 0.042
    fig.text(_vx0, 0.100, "vmin (GHz)", color=_TXT_DIM,
             fontsize=7, ha="left")
    fig.text(_vx1, 0.100, "vmax (GHz)", color=_TXT_DIM,
             fontsize=7, ha="left")
    ax_vmin = fig.add_axes([_vx0, _vby, _bw, _vbh])
    ax_vmax = fig.add_axes([_vx1, _vby, _bw, _vbh])
    tb_vmin = FastTextBox(ax_vmin, "", initial="0.0000",
                      color="white", hovercolor="#f0f0f0")
    tb_vmax = FastTextBox(ax_vmax, "", initial="1.0000",
                      color="white", hovercolor="#f0f0f0")
    for _tb in (tb_vmin, tb_vmax):
        _tb.text_disp.set_color(_TXT)
        _tb.text_disp.set_fontsize(8)

    # "Lock scale" - shift, width, and intensity keep independent colour ranges.
    ax_lock = fig.add_axes([_bx0 + 2 * (_bw + _bgap), _vby, _bw, _vbh])
    btn_lock = Button(ax_lock, "Lock S [ ]", color="#e8ecf0", hovercolor="#c8d4e0")
    btn_lock.label.set_fontsize(7); btn_lock.label.set_color(_TXT)
    _scale_locked: dict[str, bool] = {key: False for key in
        ("shift", "width", "intensity", "brightfield")}
    _locked_scale_values: dict[str, list] = {key: [None, None] for key in _scale_locked}

    def _toggle_lock(_e=None):
        src = _current_scale_source()
        _scale_locked[src] = not _scale_locked[src]
        if _scale_locked[src]:
            _locked_scale_values[src] = [state.get("vmin"), state.get("vmax")]
        else:
            _locked_scale_values[src] = [None, None]
        try:
            _refresh_scale_controls()
        except NameError:
            suffix = "I" if src == "intensity" else ("W" if src == "width" else "S")
            btn_lock.label.set_text(f"Lock {suffix} [{'x' if _scale_locked[src] else ' '}]")
        fig.canvas.draw_idle()

    btn_lock.on_clicked(_toggle_lock)
    _analysis_btn_axes.append(ax_lock)

    # Progress is shown in the figure suptitle (title_txt); no separate indicator needed.

    status_txt = fig.text(0.490, 0.016, "", fontsize=8,
                          va="bottom", ha="left", color="#884400")

    # Help button — bottom-left corner of the analysis window
    ax_help_btn = fig.add_axes([0.005, 0.005, 0.025, 0.028])
    btn_help_win = Button(ax_help_btn, "?", color="#e8ecf0", hovercolor="#c8d4e0")
    btn_help_win.label.set_fontsize(9); btn_help_win.label.set_color(_TXT)

    def _show_win_help(_e=None):
        """Open detailed quick-reference dialog from inside the analysis window."""
        if not _HAS_TK:
            print(_HELP_TEXT_DETAILED)
            return
        _hr = tk.Tk(); _hr.withdraw()
        hw = tk.Toplevel(_hr)
        hw.title("Analysis Window — Quick Reference")
        hw.configure(bg="#f5f5f5")
        t = tk.Text(hw, width=68, height=40, font=("Courier", 9),
                    bg="#f9f9f9", wrap=tk.WORD)
        t.insert(tk.END, _HELP_TEXT_DETAILED)
        t.configure(state=tk.DISABLED)
        t.pack(padx=8, pady=8)
        tk.Button(hw, text="Close", command=hw.destroy).pack(pady=4)
        hw.wait_window()
        try:
            _hr.destroy()
        except Exception:
            pass

    btn_help_win.on_clicked(_show_win_help)

    # Navigate/Draw toggle — switches between ROI drawing mode and pan/zoom mode
    ax_nav_btn = fig.add_axes([0.035, 0.005, 0.055, 0.028])
    btn_nav = Button(ax_nav_btn, "☰ Navigate", color="#e8ecf0", hovercolor="#c8d4e0")
    btn_nav.label.set_fontsize(7); btn_nav.label.set_color(_TXT)
    _nav_mode: list = [False]   # [False] = Draw mode (default)

    def _toolbar_nav_active() -> bool:
        """True while Matplotlib pan/zoom is active, including toolbar buttons."""
        toolbar = getattr(fig.canvas, "toolbar", None)
        mode = str(getattr(toolbar, "mode", "") or "").strip().lower()
        return bool(_nav_mode[0] or mode)

    def _cancel_active_roi_drawing():
        """Clear temporary ROI strokes so zoom/pan never becomes an ROI."""
        state["drawing"] = False
        state["verts"] = []
        state["ellipse_start"] = None
        state["_ellipse_pending"] = None
        try:
            _active_lines()[0].set_data([], [])
            _active_lines()[1].set_data([], [])
        except Exception:
            pass
        try:
            _rm_ellipse_previews()
        except Exception:
            pass

    def _toggle_nav(_e=None):
        _nav_mode[0] = not _nav_mode[0]
        if _nav_mode[0]:
            _cancel_active_roi_drawing()
            btn_nav.label.set_text("✏ Draw")
            btn_nav.color = "#ffe8cc"
            try:
                fig.canvas.toolbar.pan()   # activate pan in the toolbar
            except Exception:
                pass
        else:
            btn_nav.label.set_text("☰ Navigate")
            btn_nav.color = "#e8ecf0"
            try:
                fig.canvas.toolbar.pan()   # toggle pan off
            except Exception:
                pass
        fig.canvas.draw_idle()

    btn_nav.on_clicked(_toggle_nav)

    ax_spectrum = fig.add_axes([0.160, 0.005, 0.060, 0.028])
    btn_spectrum = Button(ax_spectrum, "Spectrum [ ]", color="#e8ecf0", hovercolor="#c8d4e0")
    btn_spectrum.label.set_fontsize(7); btn_spectrum.label.set_color(_TXT)
    spectrum_mode = [False]

    def _toggle_spectrum(_e=None):
        spectrum_mode[0] = not spectrum_mode[0]
        btn_spectrum.label.set_text("Spectrum [x]" if spectrum_mode[0] else "Spectrum [ ]")
        status_txt.set_text("Click a shift/width map pixel to inspect its BMicro acquisition."
                            if spectrum_mode[0] else "")
        fig.canvas.draw_idle()

    btn_spectrum.on_clicked(_toggle_spectrum)

    ax_qc_scan = fig.add_axes([0.225, 0.005, 0.055, 0.028])
    btn_qc_scan = Button(ax_qc_scan, "Auto QC", color="#e8f4e8", hovercolor="#c8e6c8")
    ax_qc_policy = fig.add_axes([0.095, 0.005, 0.060, 0.028])
    btn_qc_policy = Button(ax_qc_policy, "QC settings", color="#e8ecf0", hovercolor="#c8d4e0")
    ax_qc_overlay = fig.add_axes([0.285, 0.005, 0.065, 0.028])
    btn_qc_overlay = Button(ax_qc_overlay, "QC overlay [x]", color="#e8f4ff", hovercolor="#c8def0")
    ax_roi_qc = fig.add_axes([0.355, 0.005, 0.055, 0.028])
    btn_roi_qc = Button(ax_roi_qc, "ROI QC", color="#e8f4ff", hovercolor="#c8def0")
    for btn in (btn_qc_scan, btn_qc_policy, btn_qc_overlay, btn_roi_qc):
        btn.label.set_fontsize(7); btn.label.set_color(_TXT)
    _analysis_btn_axes.extend([ax_qc_policy, ax_qc_scan, ax_qc_overlay,
                               ax_roi_qc])
    # vertical divider B|C
    fig.add_artist(matplotlib.lines.Line2D(
        [0.65, 0.65], [0.01, 0.39],
        transform=fig.transFigure,
        color=_RULE, linewidth=1.0, zorder=10))

    # Zone D — outlier method radio + sliders
    _slabel(0.66, 0.386, "OUTLIER REMOVAL")
    fig.text(0.66, 0.373, "masks extreme values before analysis", color=_TXT_DIM, fontsize=5.5)
    ax_om = fig.add_axes([0.66, 0.215, 0.16, 0.155])
    ax_om.set_facecolor(_BG)
    for sp in ax_om.spines.values():
        sp.set_edgecolor(_RULE)
    radio_outlier = RadioButtons(ax_om, list(_SLIDER_SPECS.keys()), active=1)
    for lbl in radio_outlier.labels:
        lbl.set_color(_TXT); lbl.set_fontsize(8.5)

    outlier_desc = fig.text(0.66, 0.210, _METHOD_DESC["IQR"],
                            color=_TXT_DIM, fontsize=7,
                            ha="left", va="top")
    ax_op1 = fig.add_axes([0.66, 0.148, 0.32, 0.028])
    ax_op2 = fig.add_axes([0.66, 0.100, 0.32, 0.028])
    ax_op1.set_facecolor(_BG); ax_op2.set_facecolor(_BG)
    s_op1  = Slider(ax_op1, "IQR factor k",
                    0.5, 8.0, valinit=3.0, valstep=0.1,
                    color="#f0c040", track_color=_RULE)
    s_op2  = Slider(ax_op2, "",
                    0.0, 10.0, valinit=1.0, valstep=0.1,
                    color="#f0c040", track_color=_RULE)
    for _s in (s_op1, s_op2):
        _s.label.set_color(_TXT_DIM); _s.label.set_fontsize(8)
        _s.valtext.set_color(_TXT); _s.valtext.set_fontsize(8)
    ax_op2.set_visible(False)
    outlier_pct = fig.text(0.66, 0.062, "removed: 0.00%",
                           color="#cc2244", fontsize=8,
                           ha="left", va="bottom")

    # Zone D2 — colormap selector
    _slabel(0.83, 0.386, "COLORMAP")
    fig.text(0.83, 0.373, "affects display and exported PNG", color=_TXT_DIM, fontsize=5.5)
    ax_cmap = fig.add_axes([0.83, 0.215, 0.155, 0.155])
    ax_cmap.set_facecolor(_BG)
    for sp in ax_cmap.spines.values():
        sp.set_edgecolor(_RULE)
    radio_cmap = RadioButtons(ax_cmap, _CMAPS, active=1)   # inferno default
    for lbl in radio_cmap.labels:
        lbl.set_color(_TXT); lbl.set_fontsize(8.5)

    def on_cmap(label):
        _im_fc.set_cmap(label)
        fig.canvas.draw_idle()

    radio_cmap.on_clicked(on_cmap)

    # Drawing artists are created on both axes; we update the active one.
    # We keep separate line objects per axis so switching draw target is clean.
    line_brush_fc, = ax_fc.plot([], [], lw=2, color="red")
    line_brush_bf, = ax.plot([], [], lw=2, color="red")
    line_poly_fc,  = ax_fc.plot([], [], lw=1.5, marker="o", markersize=3, color="red")
    line_poly_bf,  = ax.plot([], [], lw=1.5, marker="o", markersize=3, color="red")

    def _active_lines():
        """Return (line_brush, line_poly) for the currently active draw target."""
        dt = state.get("draw_target", "brillo")
        if dt == "bf":
            return line_brush_bf, line_poly_bf
        return line_brush_fc, line_poly_fc

    # Only the temporary drawing is animated. A non-blitting canvas must
    # keep these artists in the normal draw path or the preview disappears.
    _use_blit = bool(fig.canvas.supports_blit)
    _live_lines = (line_brush_fc, line_brush_bf, line_poly_fc, line_poly_bf)
    for _line in _live_lines:
        _line.set_animated(_use_blit)
    _background: list = [None]

    def _draw_live_artists():
        for art in _live_lines:
            art.axes.draw_artist(art)
        for key in ("ellipse_preview", "ellipse_preview_fc",
                    "ring_preview_i", "ring_preview_i_fc"):
            art = state.get(key)
            if art is not None and art.axes is not None:
                art.axes.draw_artist(art)

    def _view_key():
        return (fig.dpi, tuple(fig.bbox.bounds), *(
            (tuple(a.bbox.bounds), a.get_xlim(), a.get_ylim()) for a in (ax, ax_fc)))

    def _invalidate_preview(_event=None):
        _background[0] = None

    def _on_full_draw(event):
        _invalidate_preview()
        if not _use_blit or event.canvas is not fig.canvas or fig.canvas.is_saving():
            return
        regions = [(a.bbox.frozen(), fig.canvas.copy_from_bbox(a.bbox))
                   for a in (ax, ax_fc)]
        _background[0] = (_view_key(), regions)
        _draw_live_artists()

    def _fast_refresh():
        cache = _background[0]
        if not _use_blit or cache is None or cache[0] != _view_key():
            fig.canvas.draw_idle()
            return
        for _, region in cache[1]:
            fig.canvas.restore_region(region)
        _draw_live_artists()
        for box, _ in cache[1]:
            fig.canvas.blit(box)

    fig.canvas.mpl_connect("draw_event", _on_full_draw)
    fig.canvas.mpl_connect("resize_event", _invalidate_preview)

    # ── mutable state ────────────────────────────────────────────────────────
    sample_idx = [0]

    sdata: dict = {
        "name": "", "M_raw": None, "bf_arr": None,
        "img_h": 0,  "img_w": 0,
        "qc_records": {}, "qc_policy": dict(SPECTRAL_QC_DEFAULTS),
        "qc_overlay_visible": True, "qc_mode": config.spectral_qc_mode,
    }

    state: dict = {}
    _batch_flag = {"on": False}
    _outlier_choice = {"method": "IQR", "params": {"factor": 3.0}}

    def _outlier_scope():
        return "field" if str(getattr(config, "outlier_scope", "roi")).lower() == "field" else "roi"

    def _qc_required():
        return sdata.get("qc_mode") == "require"

    def _qc_filter_matrix(matrix, metric):
        if matrix is None or not _qc_required():
            return matrix
        ids = sdata.get("source_id_map")
        if ids is None or np.asarray(ids).shape != np.asarray(matrix).shape:
            return np.full(np.asarray(matrix).shape, np.nan)
        keep = spectral_qc_mask(ids, sdata.get("qc_records", {}), metric,
                                sdata.get("qc_policy", SPECTRAL_QC_DEFAULTS))
        return np.where(keep, matrix, np.nan)

    def _edit_qc_policy(_event=None):
        if not _HAS_TK:
            status_txt.set_text("QC settings need tkinter; no automatic pixels were accepted.")
            fig.canvas.draw_idle()
            return False
        root = tk.Tk(); root.withdraw()
        dlg = tk.Toplevel(root)
        dlg.title("Spectral QC settings")
        dlg.grab_set()
        policy = dict(sdata.get("qc_policy", SPECTRAL_QC_DEFAULTS))
        entries = {}
        fields = (
            ("minimum_signal_to_residual", "Minimum peak / fit-residual ratio"),
            ("maximum_relative_rmse", "Maximum fit RMS / peak amplitude"),
            ("maximum_map_disagreement_GHz", "CSV / fit difference alert (GHz)"),
            ("minimum_roi_coverage", "Minimum ROI QC Coverage (%)"),
        )
        tk.Label(dlg, text="Review triggers, not universal physical limits. Validate with controls.",
                 wraplength=430).pack(anchor="w", padx=16, pady=(12, 8))
        for key, label in fields:
            row = tk.Frame(dlg); row.pack(fill="x", padx=16, pady=3)
            tk.Label(row, text=label, width=40, anchor="w").pack(side=tk.LEFT)
            var = tk.StringVar(master=root, value=str(
                100 * policy[key] if key == "minimum_roi_coverage" else policy[key]))
            tk.Entry(row, textvariable=var, width=10).pack(side=tk.LEFT)
            entries[key] = var
        raw_fields = (
            ("raw_setup_key", "Raw H5 optical setup (S0, S1, S2)"),
            ("raw_brillouin_windows_GHz", "Brillouin fit windows (GHz)"),
            ("raw_rayleigh_windows_GHz", "Rayleigh fit windows (GHz)"),
            ("raw_calibration_temperature_C", "Calibration temperature (C; blank=setup default)"),
        )
        raw_panel = tk.Frame(dlg)
        h5_text = sdata.get("h5_path", "")
        has_saved_evaluation = bool(h5_text and bmicro_session_path(Path(h5_text)).is_file())
        if has_saved_evaluation:
            tk.Label(dlg, text="Using saved BMicro calibration and fits. Auto QC checks CSV/H5 correspondence.",
                     wraplength=440).pack(anchor="w", padx=16, pady=6)
        else:
            raw_panel.pack(fill="x")
        tk.Label(raw_panel, text="Without a saved evaluation, these settings reconstruct a NEW fit. "
                 "Fit quality screens pixels; CSV differences are advisory, not proof of a bad pixel.",
                 wraplength=440, justify="left").pack(anchor="w", padx=16, pady=(10, 4))
        for key, label in raw_fields:
            row = tk.Frame(raw_panel); row.pack(fill="x", padx=16, pady=3)
            tk.Label(row, text=label, width=40, anchor="w").pack(side=tk.LEFT)
            var = tk.StringVar(master=root, value=str(policy[key]))
            tk.Entry(row, textvariable=var, width=22).pack(side=tk.LEFT)
            entries[key] = var
        def show_csv_alerts():
            window = tk.Toplevel(dlg)
            window.title("CSV / new-fit alerts")
            window.geometry("1050x430")
            tk.Label(window, text="New raw-H5 fits are diagnostic, not the original BMicro fits. "
                     "Differences are review alerts, not automatic rejection criteria.",
                     wraplength=1000, justify="left").pack(anchor="w", padx=12, pady=8)
            columns = ("pixel", "csv_shift", "fit_shift", "delta_shift",
                       "csv_width", "fit_width", "delta_width", "fit_qc")
            frame = tk.Frame(window)
            frame.pack(fill="both", expand=True, padx=12, pady=(0, 12))
            tree = ttk.Treeview(frame, columns=columns, show="headings")
            labels = ("Source row, col", "CSV shift", "New-fit shift", "Difference",
                      "CSV width", "New-fit width", "Difference", "Fit QC S / W")
            for column, label in zip(columns, labels):
                tree.heading(column, text=label)
                tree.column(column, width=118 if column != "fit_qc" else 140,
                            anchor="center", stretch=True)
            scrollbar = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
            tree.configure(yscrollcommand=scrollbar.set)
            tree.pack(side="left", fill="both", expand=True)
            scrollbar.pack(side="right", fill="y")

            def fmt(value):
                return f"{float(value):.5f}" if value is not None and np.isfinite(value) else ""

            alerts = raw_csv_alert_rows(sdata.get("qc_records", {}))
            for record in alerts:
                tree.insert("", "end", values=(
                    f"{record.get('source_csv_row', '?')}, {record.get('source_csv_col', '?')}",
                    fmt(record.get("csv_shift_GHz")),
                    fmt(record.get("reconstructed_shift_GHz")),
                    fmt(record.get("csv_shift_minus_fit_GHz")),
                    fmt(record.get("csv_width_GHz")),
                    fmt(record.get("reconstructed_width_GHz")),
                    fmt(record.get("csv_width_minus_fit_GHz")),
                    f"{record.get('shift_status', '?')} / {record.get('width_status', '?')}"))

            def sort_column(column, reverse=False):
                def key(item):
                    value = tree.set(item, column)
                    try:
                        return (1, float(value))
                    except ValueError:
                        return (0, value.lower())
                for position, item in enumerate(sorted(
                        tree.get_children(""), key=key, reverse=reverse)):
                    tree.move(item, "", position)
                tree.heading(column, command=lambda: sort_column(column, not reverse))
            for column, label in zip(columns, labels):
                tree.heading(column, text=label,
                             command=lambda c=column: sort_column(c))
            tk.Label(window, text=f"{len(alerts)} alerted source pixels. "
                     "Rows and columns are zero-based CSV coordinates.",
                     anchor="w").pack(fill="x", padx=12, pady=(0, 8))

        tk.Button(raw_panel, text="View CSV / new-fit alerts...",
                  command=show_csv_alerts).pack(anchor="w", padx=16, pady=(4, 0))
        result = [False]

        def save():
            try:
                values = {key: float(entries[key].get()) for key, _ in fields}
                if (not all(np.isfinite(v) for v in values.values()) or
                    values["minimum_signal_to_residual"] <= 0 or
                    values["maximum_relative_rmse"] <= 0 or
                    values["maximum_map_disagreement_GHz"] <= 0 or
                    not 0 <= values["minimum_roi_coverage"] <= 100):
                    raise ValueError("Enter positive fit limits and coverage from 0 to 100%.")
                values["minimum_roi_coverage"] /= 100.0
                setup_key = entries["raw_setup_key"].get().strip().upper()
                if setup_key not in ("S0", "S1", "S2"):
                    raise ValueError("Choose raw optical setup S0, S1, or S2.")
                br_text = entries["raw_brillouin_windows_GHz"].get().strip()
                ray_text = entries["raw_rayleigh_windows_GHz"].get().strip()
                _raw_fit_windows(br_text)
                _raw_fit_windows(ray_text)
                temperature_text = entries["raw_calibration_temperature_C"].get().strip()
                if temperature_text:
                    temperature = float(temperature_text)
                    if not np.isfinite(temperature) or not 1.6 <= temperature <= 59.8:
                        raise ValueError("Calibration temperature must be 1.6-59.8 C.")
            except ValueError as exc:
                messagebox.showerror("Invalid QC setting", str(exc), parent=dlg)
                return
            new_policy = {**values, "raw_setup_key": setup_key,
                          "raw_brillouin_windows_GHz": br_text,
                          "raw_rayleigh_windows_GHz": ray_text,
                          "raw_calibration_temperature_C": temperature_text,
                          "confirmed": True,
                          "orientation_confirmed": bool(policy.get("orientation_confirmed")),
                          "raw_csv_provenance_confirmed": bool(
                              policy.get("raw_csv_provenance_confirmed"))}
            new_policy = {**policy, **new_policy}
            changed = new_policy != policy
            rescan_changed = qc_policy_requires_rescan(policy, new_policy)
            if rescan_changed and not has_saved_evaluation:
                new_policy["raw_csv_provenance_confirmed"] = False
            had_records = bool(sdata.get("qc_records"))
            if rescan_changed and had_records and not messagebox.askyesno(
                    "Replace QC settings",
                    "Changing QC settings clears saved pixel decisions for this sample. "
                    "You will need to run QC and review pixels again. Continue?",
                    parent=dlg):
                return
            sdata["qc_policy"] = new_policy
            sdata["qc_source_signature"] = _qc_source_signature()
            result[0] = True
            dlg.destroy()
            if rescan_changed and had_records:
                sdata["qc_records"] = {}
            _save_sidecar()
            _redraw_all()
            status_txt.set_text(
                "QC settings saved. Previous pixel decisions cleared; click Auto QC."
                if rescan_changed and had_records else
                "QC settings saved; existing pixel decisions kept. Regenerate the report."
                if changed and had_records else
                "QC settings saved. Click Auto QC to scan selected ROIs.")
            fig.canvas.draw_idle()

        row = tk.Frame(dlg); row.pack(pady=12)
        tk.Button(row, text="Save settings", command=save).pack(side=tk.LEFT, padx=6)
        tk.Button(row, text="Cancel", command=dlg.destroy).pack(side=tk.LEFT, padx=6)
        dlg.wait_window()
        root.destroy()
        return result[0]

    def _selected_qc_ids(include_existing=False):
        id_map = sdata.get("source_id_map")
        if id_map is None:
            return []
        mask = np.zeros(np.asarray(id_map).shape, dtype=bool)
        for roi in state.get("rois", []):
            mask |= np.asarray(roi["mask"], dtype=bool)
        if state.get("water_mask") is not None:
            mask |= np.asarray(state["water_mask"], dtype=bool)
        ids = {int(v) for v in np.unique(np.asarray(id_map)[mask]) if v >= 0}
        if include_existing:
            ids.update(int(v) for v in sdata.get("qc_records", {}))
        return sorted(ids)

    def _qc_source_signature():
        current = config.samples[sample_idx[0]]
        h5_text = sdata.get("h5_path", "")
        paths = {"shift_csv": sdata.get("csv_path", ""),
                 "width_csv": current.get("width_csv_path"),
                 "raw_h5": h5_text,
                 "evaluation_h5": bmicro_session_path(Path(h5_text)) if h5_text else None}
        signature = {"qc_algorithm": 2}
        for kind, value in paths.items():
            path = Path(value) if value else None
            if path and path.is_file():
                stat = path.stat()
                signature[kind] = [str(path.resolve()), stat.st_size, stat.st_mtime_ns]
            else:
                signature[kind] = None
        return signature

    def _scan_qc_selected(_event=None, force=False):
        ids = _selected_qc_ids(include_existing=force)
        if not ids:
            status_txt.set_text("Draw at least one ROI or a water ROI before scanning spectral QC.")
            fig.canvas.draw_idle()
            return False
        h5_text = sdata.get("h5_path", "")
        if not h5_text or not Path(h5_text).is_file():
            status_txt.set_text("No exact-title BMicro H5 found beside this CSV or in RawData.")
            fig.canvas.draw_idle()
            return False
        sdata["qc_mode"] = "require"
        config.spectral_qc_mode = "require"
        signature = _qc_source_signature()
        if sdata.get("qc_source_signature") and sdata["qc_source_signature"] != signature:
            sdata["qc_records"] = {}
            sdata["qc_policy"]["orientation_confirmed"] = False
            sdata["qc_policy"]["raw_csv_provenance_confirmed"] = False
            sdata["qc_policy"].pop("orientation_evidence", None)
            force = True
            status_txt.set_text("Source or BMicro evaluation changed; previous QC decisions cleared.")
        sdata["qc_source_signature"] = signature
        if not sdata.get("qc_policy", {}).get("confirmed"):
            status_txt.set_text("Save QC settings, then click Auto QC to screen selected pixels.")
            fig.canvas.draw_idle()
            return False
        try:
            import bmlab
            import h5py
            repetition_match = re.search(
                r"_BMrep(\d+)_", config.samples[sample_idx[0]]["csv_path"].stem)
            repetition = repetition_match.group(1) if repetition_match else "0"
            with h5py.File(h5_text, "r") as handle:
                attrs = handle[f"Brillouin/{repetition}/payload"].attrs
                nx = int(np.ravel(attrs["resolution-x"])[0])
                ny = int(np.ravel(attrs["resolution-y"])[0])
                nz = int(np.ravel(attrs["resolution-z"])[0])
            _, _, layout = bmicro_csv_indices(sdata["csv_shape"], (nx, ny), 0, 0)
            z = 0 if sdata.get("z_slice") is None else int(sdata["z_slice"])
            if not 0 <= z < nz or (sdata.get("z_slice") is None and nz != 1):
                raise ValueError("CSV depth cannot be matched unambiguously to H5.")
        except ImportError:
            status_txt.set_text("Spectral QC needs bmlab in the Python running this GUI.")
            fig.canvas.draw_idle()
            return False
        except (OSError, KeyError, ValueError, RuntimeError) as exc:
            status_txt.set_text(f"Spectral QC unavailable: {exc}")
            fig.canvas.draw_idle()
            return False
        records = sdata["qc_records"]
        expected_source = ("saved_evaluation" if bmicro_session_path(Path(h5_text)).is_file()
                           else "raw_reconstruction")
        policy = sdata["qc_policy"]
        if expected_source == "raw_reconstruction":
            native_mapping = "inferred" not in layout
            policy["orientation_confirmed"] = native_mapping
            policy["orientation_evidence"] = (
                "Exact acquisition title and native CSV/H5 grid; original CSV fit unverified"
                if native_mapping else "CSV/H5 transpose inferred; inspect pixel identity")
        if (expected_source == "saved_evaluation" and
                policy.get("orientation_evidence") != "verified against saved BMicro shift map"):
            try:
                evidence = verify_saved_map_orientation(
                    sdata["M_source_csv"], saved_bmicro_shift_map(Path(h5_text), repetition, z),
                    policy["maximum_map_disagreement_GHz"])
            except (OSError, KeyError, ValueError, IndexError, RuntimeError, AttributeError) as exc:
                evidence = f"Saved map verification unavailable: {exc}"
            if evidence == "verified against saved BMicro shift map":
                policy["orientation_confirmed"] = True
                policy["orientation_evidence"] = evidence
                force = True
            elif evidence == "saved map disagrees with CSV" or not policy.get("orientation_confirmed"):
                policy["orientation_confirmed"] = False
                policy["orientation_evidence"] = evidence
                records.clear()
        csv_cols = sdata["csv_shape"][1]
        total = len(ids)
        for number, source_id in enumerate(ids, 1):
            if (not force and str(source_id) in records and
                records[str(source_id)].get("fit_source") == expected_source and
                records[str(source_id)].get("qc_rule_version") == SPECTRAL_QC_RULE_VERSION):
                continue
            row, col = divmod(source_id, csv_cols)
            x, y, _ = bmicro_csv_indices(sdata["csv_shape"], (nx, ny), row, col)
            key = str(z * nx * ny + y * nx + x)
            csv_shift = float(sdata["M_source_csv"][row, col])
            width_source = sdata.get("M_width_source_csv")
            csv_width = (float(width_source[row, col]) if width_source is not None
                         and width_source.shape == sdata["csv_shape"] else None)
            old = records.get(str(source_id), {})
            try:
                evaluated = inspect_bmicro_spectrum(
                    Path(h5_text), key, repetition=repetition,
                    policy=sdata["qc_policy"], include_detector=False)
                record = spectral_qc_from_evaluation(
                    evaluated, csv_shift, csv_width, sdata["qc_policy"],
                    mapping_inferred=("inferred" in layout or
                                      not policy.get("orientation_confirmed")))
            except (OSError, KeyError, ValueError, IndexError, RuntimeError) as exc:
                record = {"shift_auto_status": "unverified", "shift_status": "unverified",
                          "width_auto_status": "unverified" if csv_width is not None else "not_applicable",
                          "width_status": "unverified" if csv_width is not None else "not_applicable",
                          "shift_reasons": str(exc), "width_reasons": str(exc),
                          "hard_invalid": False}
            record.update({"source_id": source_id, "source_csv_row": row,
                           "source_csv_col": col, "h5_key": key,
                           "csv_shift_GHz": csv_shift, "csv_width_GHz": csv_width})
            for metric in ("shift", "width"):
                prior_reason = old.get(f"{metric}_manual_reason", "")
                if old.get(f"{metric}_manual_at_utc"):
                    try:
                        record = manual_spectral_qc_decision(
                            record, metric, old[f"{metric}_status"], prior_reason)
                    except ValueError:
                        record[f"{metric}_previous_manual_reason"] = prior_reason
            records[str(source_id)] = record
            if number % 10 == 0:
                status_txt.set_text(f"Checking spectral fits: {number}/{total} source pixels")
                fig.canvas.draw_idle()
                fig.canvas.flush_events()
        sdata["qc_mode"] = "require"
        config.spectral_qc_mode = "require"
        sdata["qc_source_signature"] = signature
        _save_sidecar()
        _redraw_all()
        shift_counts = spectral_qc_counts(
            np.isin(sdata["source_id_map"], ids), sdata["source_id_map"],
            records, "shift", policy)
        status_txt.set_text(
            f"Auto QC {total}: {shift_counts['accepted']} fit accepted, "
            f"{shift_counts['review']} review, {shift_counts['rejected']} rejected. "
            + ("Raw fit is diagnostic; CSV provenance unverified."
               if expected_source == "raw_reconstruction" else ""))
        fig.canvas.draw_idle()
        return True

    btn_qc_policy.on_clicked(_edit_qc_policy)
    btn_qc_scan.on_clicked(_scan_qc_selected)

    def _toggle_qc_overlay(_event=None):
        sdata["qc_overlay_visible"] = not sdata.get("qc_overlay_visible", True)
        btn_qc_overlay.label.set_text(
            "QC overlay [x]" if sdata["qc_overlay_visible"] else "QC overlay [ ]")
        _update_qc_overlay()
        fig.canvas.draw_idle()

    btn_qc_overlay.on_clicked(_toggle_qc_overlay)

    def _align_layer(raw):
        """Bring a raw (rotated) matrix onto the display grid: affine warp when
        landmark pairs were applied to this sample, plain resize otherwise."""
        pairs = sdata.get("align_pairs_applied") or []
        if len(pairs) >= 3:
            return (warp_matrix_to_bf(pairs, sdata["bf_arr"].shape, raw, config.flip_lr),
                    {"warped": True})
        R1 = np.fliplr(raw) if config.flip_lr else raw
        return align_matrix_to_image(R1, sdata["bf_arr"].shape)

    def _collapse_roi_mask(mask):
        idm = sdata.get("source_id_map")
        if idm is not None and np.asarray(idm).shape == np.asarray(mask).shape:
            return collapse_mask_by_source_id(mask, idm)
        return _collapse_mask_to_source_pixels(mask, sdata.get("M_display_source_shape"))

    def _roi_value_maps(mask):
        """Shift and width maps to read one ROI from.

        Spectral QC is applied first; numerical filtering then uses only
        eligible values, either across the field or within this ROI.
        """
        fn = _METHOD_FN[state.get("outlier_method", "IQR")]
        params = state.get("outlier_params", {})
        S_all = state.get("M_all_use")
        if S_all is None:
            S_all = state["M_use"]
        W_all = state.get("M_width_all_use")
        if W_all is None:
            W_all = state.get("M_width_use")
        selected = None if _outlier_scope() == "field" else mask
        args = (sdata.get("source_id_map"), sdata.get("qc_records", {}))
        return (spectral_qc_then_outliers(S_all, *args, "shift", fn, params,
                                          required=_qc_required(), roi_mask=selected,
                                          policy=sdata.get("qc_policy", SPECTRAL_QC_DEFAULTS)),
                spectral_qc_then_outliers(W_all, *args, "width", fn, params,
                                          required=_qc_required(), roi_mask=selected,
                                          policy=sdata.get("qc_policy", SPECTRAL_QC_DEFAULTS)))

    def _pct_removed_roi(mask):
        m = np.asarray(mask, dtype=bool)
        S_all = state.get("M_all_use")
        if S_all is None:
            S_all = state["M_use"]
        qc_values = _qc_filter_matrix(S_all, "shift")
        S_used = _roi_value_maps(m)[0]
        n0 = int(np.isfinite(np.asarray(qc_values)[m]).sum())
        n1 = int(np.isfinite(S_used[m]).sum())
        return 100.0 * (n0 - n1) / n0 if n0 else 0.0

    def _roi_qc_tables():
        _flush_reapply()
        rois = list(_grouped_rois())
        if state.get("water_mask") is not None:
            rois.append({"id": "reference", "roi_name": state.get("water_label", "water"),
                         "mask": _collapse_roi_mask(state["water_mask"])})
        filtered = {"shift": {}, "width": {}}
        for roi in rois:
            key = ";".join(map(str, roi.get("source_roi_ids", [roi.get("id", "")])))
            filtered["shift"][key], filtered["width"][key] = _roi_value_maps(roi["mask"])
        return build_roi_qc_tables(
            rois, sdata["source_id_map"], sdata.get("qc_records", {}),
            sdata.get("qc_policy", SPECTRAL_QC_DEFAULTS),
            {"shift": sdata["M_source_csv"], "width": sdata.get("M_width_source_csv")},
            {"shift": state["M_all_use"], "width": state.get("M_width_all_use")},
            filtered, qc_required=_qc_required(), sample=sdata["name"],
            outlier_method=state["outlier_method"])

    def _show_roi_qc(_event=None):
        if not _HAS_TK:
            status_txt.set_text("ROI QC report needs tkinter.")
            fig.canvas.draw_idle()
            return
        summary, pixels, reasons = _roi_qc_tables()
        root = tk.Tk(); root.withdraw()
        win = tk.Toplevel(root)
        win.title(f"ROI QC | {sdata['name']}")
        win.geometry("1150x640")
        win.protocol("WM_DELETE_WINDOW", root.destroy)
        header = ("Accepted coverage is a screening rule, not evidence that an ROI is representative. "
                  "Statistical inference also requires a verified reference and independent experimental units. "
                  "Unprocessed pixels remain unverified; observed linewidth is not instrument corrected.")
        tk.Label(win, text=header, justify="left", wraplength=1100).pack(
            fill="x", padx=12, pady=(10, 4))
        notebook = ttk.Notebook(win); notebook.pack(fill="both", expand=True, padx=10, pady=5)

        def table_tab(title, frame, shown_columns=None):
            pane = ttk.Frame(notebook); notebook.add(pane, text=title)
            if frame.empty:
                ttk.Label(pane, text="No records available.").pack(padx=10, pady=10)
                return
            names = list(shown_columns or frame.columns)
            tree = ttk.Treeview(pane, columns=names, show="headings")
            for name in names:
                tree.heading(name, text=name.replace("_", " "))
                tree.column(name, width=145 if name != "ineligibility_reasons" else 350,
                            anchor="w", stretch=False)
            for _, row in frame.iterrows():
                tree.insert("", "end", values=[
                    "" if pd.isna(row[name]) else f"{row[name]:.2f}" if isinstance(
                        row[name], (float, np.floating)) else str(row[name])
                    for name in names])
            ybar = ttk.Scrollbar(pane, orient="vertical", command=tree.yview)
            xbar = ttk.Scrollbar(pane, orient="horizontal", command=tree.xview)
            tree.configure(yscrollcommand=ybar.set, xscrollcommand=xbar.set)
            tree.grid(row=0, column=0, sticky="nsew")
            ybar.grid(row=0, column=1, sticky="ns")
            xbar.grid(row=1, column=0, sticky="ew")
            pane.rowconfigure(0, weight=1); pane.columnconfigure(0, weight=1)

        table_tab("ROI summary", summary, (
            "roi_name", "outcome", "selected_unique_source_pixels", "processed_pixels",
            "accepted_pixels", "accepted_pct", "review_pixels", "review_pct",
            "rejected_pixels", "rejected_pct", "unverified_pixels", "unverified_pct",
            "accepted_qc_coverage_pct", "accepted_finite_before_IQR",
            "IQR_excluded_pixels", "final_retained_pixels", "final_retained_pct",
            "mean_GHz", "median_GHz", "SD_GHz", "IQR_GHz",
            "minimum_roi_qc_coverage_pct", "roi_qc_eligible", "ineligibility_reasons"))
        table_tab("QC reasons", reasons)
        table_tab("Source pixels", pixels)

        def export_report():
            path = filedialog.asksaveasfilename(
                parent=win, initialdir=str(config.output_dir),
                initialfile=f"{sdata['name']}_ROI_QC.xlsx",
                defaultextension=".xlsx", filetypes=[("Excel workbook", "*.xlsx"),
                                                     ("CSV files", "*.csv")])
            if not path:
                return
            from datetime import datetime, timezone
            settings = {
                "sample": sdata["name"], "software_version": _VERSION,
                "analysis_utc": datetime.now(timezone.utc).isoformat(),
                "source_csv": str(sdata.get("csv_path", "")),
                "matching_h5": str(sdata.get("h5_path", "")),
                "spectral_qc_mode": sdata.get("qc_mode", "csv_unverified"),
                "outlier_method": state["outlier_method"],
                "outlier_scope": _outlier_scope(),
                **{f"outlier_{k}": v for k, v in state.get("outlier_params", {}).items()},
                **sdata.get("qc_policy", SPECTRAL_QC_DEFAULTS),
            }
            try:
                write_roi_qc_report(path, summary, pixels, reasons, settings)
            except (OSError, ImportError, ValueError) as exc:
                messagebox.showerror("ROI QC export failed", str(exc), parent=win)
                return
            status_txt.set_text(f"ROI QC report exported: {path}")
            fig.canvas.draw_idle()

        ttk.Button(win, text="Export QC Report", command=export_report).pack(pady=(4, 10))

    btn_roi_qc.on_clicked(_show_roi_qc)

    def _ref_values(data_map, mask):
        """Reference (water / internal-control) values, filtered like ROI values."""
        m = np.asarray(mask, dtype=bool)
        if data_map is state.get("M_use"):
            return _valid_values(_roi_value_maps(m)[0], m)
        if data_map is not None and data_map is state.get("M_width_use"):
            return _valid_values(_roi_value_maps(m)[1], m)
        metric = ("width" if data_map is state.get("M_width_all_use") else "shift")
        return _valid_values(_qc_filter_matrix(data_map, metric), m)

    def _fresh_state(M_use, vmin, vmax):
        return {
            "phase":    "analysis",   # alignment is per-sample on demand
            # alignment
            "align_pairs":   [],
            "align_next":    "bf",
            "align_markers": [],
            # drawing
            "mode":          "Brush",
            "current_zone":  "",
            "current_genotype":  "",
            "current_treatment": "",
            "current_plant":     "",
            "current_image_id":  "",
            "current_root_area":  "",
            "draw_target":   "brillo",
            "map_source":    "shift",
            "notes":         "",
            "verts":         [],
            "drawing":       False,
            "rois":          [],
            "roi_id":        0,
            "pick_mask":     None,
            "pick_artists":  [],
            "pick_points":   [],
            "brush_radius":  0,
            "expand_px":     0,
            "ellipse_start":    None,
            "_ellipse_pending": None,
            "ellipse_preview":    None,
            "ellipse_preview_fc": None,
            "ring_preview_i":     None,
            "ring_preview_i_fc":  None,
            "shift_down":  False,
            "delete_mode": False,
            # water
            "water_mask":     None,
            "water_label":    "",
            "unverified_water_mask": None,
            "water_roi_mode": False,
            "water_overlays": [],
            # data
            "outlier_method": "IQR",
            "outlier_params": {"factor": 3.0},
            "outlier_info":   {},
            "M_use":          M_use,
            "M_width_use":    None,
            "M_intensity_use": None,
            "M_all_use":      None,
            "M_width_all_use": None,
            "M_intensity_all_use": None,
            "M_display_source_shape": None,
            "width_outlier_info": {},
            "intensity_outlier_info": {},
            # display
            "vmin": vmin,
            "vmax": vmax,
            "shift_vmin": vmin,
            "shift_vmax": vmax,
            "width_vmin": None,
            "width_vmax": None,
            "intensity_vmin": None,
            "intensity_vmax": None,
        }

    def _z_stack_key(sample: dict | None = None):
        if sample is None:
            sample = config.samples[sample_idx[0]] if config.samples else {}
        name = str(sample.get("name", ""))
        if sample.get("z_slice") is None:
            return None
        return re.sub(r"_slice-\d+$", "", name, flags=re.IGNORECASE)

    def _clone_roi_for_z(roi: dict):
        out = {k: v for k, v in roi.items() if k != "mask"}
        out["mask"] = np.array(roi["mask"], dtype=bool, copy=True)
        return out

    def _capture_z_template():
        if not _zlink.get("enabled"):
            return
        key = _z_stack_key()
        if key is None:
            return
        _zlink["stack_key"] = key
        _zlink["template"] = {
            "rois": [_clone_roi_for_z(r) for r in state.get("rois", [])],
            "roi_id": int(state.get("roi_id", 0)),
            "water_mask": (np.array(state["water_mask"], dtype=bool, copy=True)
                           if state.get("water_mask") is not None else None),
            "water_label": state.get("water_label", ""),
            "current_zone": state.get("current_zone", ""),
            "current_genotype": state.get("current_genotype", ""),
            "current_treatment": state.get("current_treatment", ""),
            "current_plant": state.get("current_plant", ""),
            "current_image_id": state.get("current_image_id", ""),
            "current_root_area": state.get("current_root_area", ""),
            "notes": state.get("notes", ""),
        }

    def _apply_z_template(sample: dict):
        tpl = _zlink.get("template")
        if not (_zlink.get("enabled") and tpl):
            return False
        if sample.get("z_slice") is None or _zlink.get("stack_key") != _z_stack_key(sample):
            return False
        H, W = sdata.get("img_h", 0), sdata.get("img_w", 0)
        copied = []
        for roi in tpl.get("rois", []):
            mask = np.array(roi.get("mask"), dtype=bool, copy=True)
            if mask.shape != (H, W):
                continue
            copied.append(_clone_roi_for_z({**roi, "mask": mask}))
        if not copied and tpl.get("water_mask") is None:
            return False
        state["rois"] = copied
        state["roi_id"] = max([int(r.get("id", 0)) for r in copied] + [int(tpl.get("roi_id", 0))])
        wm = tpl.get("water_mask")
        if (wm is not None and np.asarray(wm).shape == (H, W)
                and _explicit_water_roi_label(tpl.get("water_label"))):
            state["water_mask"] = np.array(wm, dtype=bool, copy=True)
            state["water_label"] = tpl["water_label"]
        for key in ("current_zone", "current_genotype", "current_treatment",
                    "current_plant", "current_image_id", "current_root_area", "notes"):
            state[key] = tpl.get(key, state.get(key, ""))
        return True

    def _toggle_zlink(_e=None):
        _zlink["enabled"] = not _zlink.get("enabled", False)
        btn_zlink.label.set_text("Z Link [x]\nROIs" if _zlink["enabled"] else "Z Link [ ]\nROIs")
        btn_zlink.color = "#d6f5dd" if _zlink["enabled"] else "#e8f4ff"
        if _zlink["enabled"]:
            _capture_z_template()
            status_txt.set_text("Z ROI linking ON: current ROI positions will be reused across slices in this stack.")
        else:
            status_txt.set_text("Z ROI linking OFF: draw or load ROIs independently per slice.")
        fig.canvas.draw_idle()

    # ── phase switching ──────────────────────────────────────────────────────

    def _update_draw_target_title():
        """Update axis titles to reflect which image is the active drawing surface."""
        dt = state.get("draw_target", "brillo")
        map_name = _current_map_label()
        bf_name = Path(sdata.get("bf_path", "")).stem if sdata.get("bf_path") else "reference"
        bf_label = ("Map reference (not brightfield)" if sdata.get("bf_is_shift_png")
                    else "Bright field")
        z_suffix = f" | {sdata.get('z_layer')}" if sdata.get("z_layer") else ""
        if dt == "brillo":
            ax.set_title(f"{bf_label}  |  {bf_name}{z_suffix}", **_tk)
            ax_fc.set_title(f"{map_name}  |  * draw ROIs here", **_tk)
        else:
            ax.set_title(f"{bf_label}  |  * draw ROIs here  |  {bf_name}{z_suffix}", **_tk)
            ax_fc.set_title(f"{map_name}  |  reference", **_tk)

    def _on_draw_target(label):
        if label.startswith("Brightfield"):
            state["draw_target"] = "bf"
        else:
            state["draw_target"] = "brillo"
            if label.startswith("Width"):
                if state.get("M_width_use") is None:
                    status_txt.set_text("No Brillouin width/FWHM CSV was found for this sample.")
                    try:
                        radio_draw_target.set_active(0)
                    except Exception:
                        pass
                    return
                state["map_source"] = "width"
            elif label.startswith("Intensity"):
                if state.get("M_intensity_use") is None:
                    status_txt.set_text("No Brillouin intensity CSV was found for this sample.")
                    try:
                        radio_draw_target.set_active(0)
                    except Exception:
                        pass
                    return
                state["map_source"] = "intensity"
            else:
                state["map_source"] = "shift"
            _update_heatmap()
            _update_hist()
            _update_dist()
        _update_draw_target_title()
        fig.canvas.draw_idle()

    radio_draw_target.on_clicked(_on_draw_target)

    def _open_alignment_window():
        """Open a floating control panel for alignment mode.

        The window is non-blocking so the matplotlib figure stays interactive
        for clicking landmark pairs.  Buttons in the window call the same
        _align_apply/_align_skip/_align_reset/_cancel functions.
        """
        if not _HAS_TK:
            return
        # Close any existing alignment window first
        if _align_win[0] is not None:
            try:
                _align_win[0].destroy()
            except Exception:
                pass
        _aroot = tk.Tk()
        _aroot.withdraw()
        win = tk.Toplevel(_aroot)
        _align_win[0] = win
        win.title("Alignment Mode")
        win.configure(bg="#f0f4f8")
        win.resizable(False, False)
        win.attributes("-topmost", True)   # float above matplotlib window

        tk.Label(win, text="ALIGNMENT MODE",
                 font=("Helvetica", 11, "bold"),
                 bg="#f0f4f8", fg="#1a4a8a").pack(pady=(12, 2))
        tk.Label(win,
                 text="1. Click a visible landmark on the\n"
                      "   Brightfield image (LEFT panel).\n"
                      "2. Click the SAME landmark on the\n"
                      "   Brillouin heatmap (RIGHT panel).\n"
                      "3. Repeat for at least 3 landmarks.\n"
                      "4. Click  Apply Warp.",
                 font=("Courier", 9), bg="#f0f4f8", fg="#333333",
                 justify=tk.LEFT).pack(padx=16, pady=8)

        tk.Frame(win, height=1, bg="#cccccc").pack(fill="x", padx=8, pady=2)

        pair_count_var = tk.StringVar(value="Pairs recorded: 0  (need ≥ 3)")
        _align_pair_count_var[0] = pair_count_var
        tk.Label(win, textvariable=pair_count_var,
                 font=("Helvetica", 9, "bold"),
                 bg="#f0f4f8", fg="#884400").pack(pady=(6, 8))

        tk.Frame(win, height=1, bg="#cccccc").pack(fill="x", padx=8, pady=2)

        def _do_apply():
            win.destroy()
            try:
                _aroot.destroy()
            except Exception:
                pass
            _align_win[0] = None
            _align_apply()

        def _do_skip():
            win.destroy()
            try:
                _aroot.destroy()
            except Exception:
                pass
            _align_win[0] = None
            _align_skip()

        def _do_reset():
            _align_reset()   # keep window open; just reset pairs

        def _do_cancel():
            win.destroy()
            try:
                _aroot.destroy()
            except Exception:
                pass
            _align_win[0] = None
            _clear_align_markers()
            state["align_pairs"] = []
            _enter_analysis_phase()

        win.protocol("WM_DELETE_WINDOW", _do_cancel)

        bf = tk.Frame(win, bg="#f0f4f8")
        bf.pack(pady=(4, 14))
        tk.Button(bf, text="Apply Warp", command=_do_apply,
                  bg="#1a6abf", fg="white",
                  font=("Helvetica", 10, "bold"), width=16).pack(pady=4)
        tk.Button(bf, text="Skip Alignment", command=_do_skip,
                  width=16).pack(pady=2)
        tk.Button(bf, text="Reset Pairs", command=_do_reset,
                  bg="#fde0e0", width=16).pack(pady=2)
        tk.Button(bf, text="Cancel", command=_do_cancel,
                  width=16).pack(pady=(2, 6))

    def _enter_align_phase():
        """Switch to alignment mode: open the alignment control window."""
        state["phase"] = "align"
        state["align_pairs"] = []
        state["align_next"] = "bf"
        ax_al_here.set_visible(False)
        for _ax in _analysis_btn_axes:
            _ax.set_visible(False)
        for _ax in _meta_axes:
            _ax.set_visible(False)
        status_txt.set_text(
            "ALIGNMENT: click a landmark on the BF image (left), "
            "then the SAME point on the heatmap (right).  Repeat ≥3 times.")
        ax.set_title("Bright field  |  click landmarks here", **_tk)
        ax_fc.set_title("Brillouin heatmap  |  click same landmarks here", **_tk)
        fig.canvas.draw_idle()
        _open_alignment_window()

    def _enter_analysis_phase():
        """Return to analysis mode: close alignment window, restore analysis controls."""
        state["phase"] = "analysis"
        # Close the floating alignment window if it's still open
        if _align_win[0] is not None:
            try:
                _align_win[0].destroy()
            except Exception:
                pass
            _align_win[0] = None
        ax_al_here.set_visible(True)
        for _ax in _analysis_btn_axes:
            _ax.set_visible(True)
        for _ax in _meta_axes:
            _ax.set_visible(True)
        status_txt.set_text("")
        _update_draw_target_title()
        _update_heatmap()
        _update_dist()
        _update_stats()
        _update_hist()
        fig.canvas.draw_idle()

    # ── outlier + heatmap ────────────────────────────────────────────────────

    def _apply_outlier():
        fn = _METHOD_FN[state["outlier_method"]]
        M0 = sdata["M_raw"]
        M1 = np.fliplr(M0) if config.flip_lr else M0
        M2, align_info = _align_layer(M0)
        display_source_shape = (M1.T.shape if align_info.get("transposed") else M1.shape)
        M_clean, info = fn(M2, **state["outlier_params"])
        M_width_clean = None
        width_info = {}
        M_intensity_clean = None
        intensity_info = {}
        I2 = None
        if sdata.get("M_width_raw") is not None:
            W0 = sdata["M_width_raw"]
            W1 = np.fliplr(W0) if config.flip_lr else W0
            W2, _ = _align_layer(W0)
            M_width_clean, width_info = fn(W2, **state["outlier_params"])
        if sdata.get("M_intensity_raw") is not None:
            I0 = sdata["M_intensity_raw"]
            I1 = np.fliplr(I0) if config.flip_lr else I0
            I2, _ = _align_layer(I0)
            M_intensity_clean, intensity_info = fn(I2, **state["outlier_params"])
        state["M_use"]        = M_clean
        state["M_width_use"]  = M_width_clean
        state["M_intensity_use"] = M_intensity_clean
        state["M_all_use"]    = M2
        state["M_width_all_use"] = W2 if sdata.get("M_width_raw") is not None else None
        state["M_intensity_all_use"] = I2
        state["M_display_source_shape"] = display_source_shape
        sdata["M_display_source_shape"] = display_source_shape
        state["outlier_info"] = info
        state["width_outlier_info"] = width_info
        state["intensity_outlier_info"] = intensity_info
        if not _scale_locked.get("shift", False):
            state["shift_vmin"], state["shift_vmax"] = _auto_display_range(
                M_clean, state.get("shift_vmin", 0.0), state.get("shift_vmax", 1.0))
        if M_width_clean is not None and not _scale_locked.get("width", False):
            state["width_vmin"], state["width_vmax"] = _auto_display_range(
                M_width_clean, state.get("width_vmin", 0.0) or 0.0,
                state.get("width_vmax", 1.0) or 1.0)
        if M_intensity_clean is not None and not _scale_locked.get("intensity", False):
            state["intensity_vmin"], state["intensity_vmax"] = _auto_display_range(
                M_intensity_clean, state.get("intensity_vmin", 0.0) or 0.0,
                state.get("intensity_vmax", 1.0) or 1.0)
        pct = info.get("pct_removed", 0.0)
        outlier_pct.set_text(f"removed: {pct:.2f}%")
        return M_clean, info

    def _current_map():
        source = state.get("map_source")
        if source == "brightfield":
            return np.mean(sdata["bf_arr"], axis=2)
        if state.get("map_source") == "intensity" and state.get("M_intensity_use") is not None:
            return state["M_intensity_use"]
        if state.get("map_source") == "width" and state.get("M_width_use") is not None:
            return state["M_width_use"]
        return state["M_use"]

    def _current_map_label():
        labels = {"brightfield": "Brightfield intensity"}
        if state.get("map_source") in labels:
            return labels[state["map_source"]]
        if state.get("map_source") == "intensity" and state.get("M_intensity_use") is not None:
            return "Brillouin intensity"
        if state.get("map_source") == "width" and state.get("M_width_use") is not None:
            return "Brillouin width/FWHM (GHz)"
        return "Brillouin shift (GHz)"

    def _current_scale_source():
        if state.get("map_source") == "brightfield":
            return state["map_source"]
        if state.get("map_source") == "intensity" and state.get("M_intensity_use") is not None:
            return "intensity"
        if state.get("map_source") == "width" and state.get("M_width_use") is not None:
            return "width"
        return "shift"

    def _auto_display_range(M, fallback_vmin=0.0, fallback_vmax=1.0):
        if M is None:
            return float(fallback_vmin), float(fallback_vmax)
        flat = M[np.isfinite(M)]
        if flat.size:
            return float(np.percentile(flat, 2)), float(np.percentile(flat, 98))
        return float(fallback_vmin), float(fallback_vmax)

    def _range_for_source(src, M):
        locked_vmin, locked_vmax = _locked_scale_values.get(src, [None, None])
        if _scale_locked.get(src, False) and locked_vmin is not None and locked_vmax is not None:
            return float(locked_vmin), float(locked_vmax)
        vmin = state.get(f"{src}_vmin")
        vmax = state.get(f"{src}_vmax")
        if vmin is not None and vmax is not None:
            return float(vmin), float(vmax)
        vmin, vmax = _auto_display_range(M, state.get("vmin", 0.0), state.get("vmax", 1.0))
        state[f"{src}_vmin"] = vmin
        state[f"{src}_vmax"] = vmax
        return vmin, vmax

    def _refresh_scale_controls():
        src = _current_scale_source()
        suffix = "I" if src == "intensity" else ("W" if src == "width" else "S")
        btn_lock.label.set_text(f"Lock {suffix} [{'x' if _scale_locked.get(src, False) else ' '}]")
        tb_vmin.set_val(f"{state.get('vmin', 0.0):.4f}")
        tb_vmax.set_val(f"{state.get('vmax', 1.0):.4f}")

    def _update_heatmap():
        _invalidate_preview()
        M = _current_map()
        src = _current_scale_source()
        vmin2, vmax2 = _range_for_source(src, M)
        state["vmin"] = vmin2
        state["vmax"] = vmax2
        state[f"{src}_vmin"] = vmin2
        state[f"{src}_vmax"] = vmax2
        _set_fc_image(M)
        _update_qc_overlay()
        _im_fc.set_clim(vmin2, vmax2)
        _im_fc.set_cmap(radio_cmap.value_selected)
        cbar.set_ticks(np.linspace(vmin2, vmax2, 5))
        cbar.set_label(_current_map_label(), color=_TXT_DIM, fontsize=7)
        _refresh_scale_controls()
        if state.get("map_source") == "intensity":
            oi = state.get("intensity_outlier_info", {})
        elif state.get("map_source") == "width":
            oi = state.get("width_outlier_info", {})
        else:
            oi = state.get("outlier_info", {})
        pct = oi.get("pct_removed", 0.0)
        draw_note = "* draw ROIs here" if state.get("draw_target", "brillo") == "brillo" else "reference"
        method_note = (f" | {state['outlier_method']} ({pct:.2f}% removed)"
                       if src in ("shift", "width", "intensity") else "")
        ax_fc.set_title(f"{_current_map_label()}{method_note} | {draw_note}", **_tk)

    def _reapply_outlier():
        _apply_outlier()
        _update_heatmap()
        _update_stats()
        _update_dist()
        _update_hist()
        fig.canvas.draw_idle()

    _slider_timer = fig.canvas.new_timer(interval=200)
    _slider_timer.single_shot = True
    _slider_pending = False

    def _cancel_reapply(_event=None):
        nonlocal _slider_pending
        _slider_timer.stop()
        _slider_pending = False

    def _flush_reapply(_event=None):
        if _slider_pending:
            _cancel_reapply()
            _reapply_outlier()

    def _schedule_reapply():
        nonlocal _slider_pending
        _slider_timer.stop()
        _slider_pending = True
        _slider_timer.start()

    # A pause previews the selection. Release commits it immediately.
    # A save/export can also occur programmatically before a release.
    _slider_timer.add_callback(_flush_reapply)
    fig.canvas.mpl_connect("button_release_event", _flush_reapply)
    fig.canvas.mpl_connect("close_event", _cancel_reapply)

    def _setup_outlier_sliders(method):
        # The same widget objects are reinitialised for each method.
        s_op1.disconnect_events()
        s_op2.disconnect_events()
        specs = _SLIDER_SPECS[method]
        state["outlier_params"] = {}

        if len(specs) >= 1:
            lbl, smin, smax, vinit, vstep, key = specs[0]
            ax_op1.set_visible(True)
            ax_op1.cla()
            s_op1.__init__(ax_op1, lbl,
                           valmin=smin, valmax=smax,
                           valinit=vinit, valstep=vstep,
                           color="#f0c040", track_color=_RULE)
            s_op1.label.set_color(_TXT_DIM); s_op1.label.set_fontsize(8)
            s_op1.valtext.set_color(_TXT)
            state["outlier_params"][key] = float(vinit)

            def _cb1(val, _k=key):
                state["outlier_params"][_k] = float(val)
                _outlier_choice["params"] = dict(state["outlier_params"])
                _schedule_reapply()

            s_op1.on_changed(_cb1)
        else:
            ax_op1.set_visible(False)

        if len(specs) >= 2:
            lbl, smin, smax, vinit, vstep, key = specs[1]
            ax_op2.set_visible(True)
            ax_op2.cla()
            s_op2.__init__(ax_op2, lbl,
                           valmin=smin, valmax=smax,
                           valinit=vinit, valstep=vstep,
                           color="#f0c040", track_color=_RULE)
            s_op2.label.set_color(_TXT_DIM); s_op2.label.set_fontsize(8)
            s_op2.valtext.set_color(_TXT)
            state["outlier_params"][key] = float(vinit)

            def _cb2(val, _k=key):
                state["outlier_params"][_k] = float(val)
                _outlier_choice["params"] = dict(state["outlier_params"])
                _schedule_reapply()

            s_op2.on_changed(_cb2)
        else:
            ax_op2.set_visible(False)

    def on_outlier_method(label):
        _cancel_reapply()
        state["outlier_method"] = label
        outlier_desc.set_text(_METHOD_DESC[label])
        _setup_outlier_sliders(label)
        _outlier_choice["method"] = label
        _outlier_choice["params"] = dict(state["outlier_params"])
        _reapply_outlier()

    radio_outlier.on_clicked(on_outlier_method)
    _setup_outlier_sliders("IQR")

    def on_vmin(text):
        try:
            v = float(text)
            if v < state["vmax"]:
                src = _current_scale_source()
                state["vmin"] = v
                state[f"{src}_vmin"] = v
                if _scale_locked.get(src, False):
                    _locked_scale_values[src] = [v, state["vmax"]]
                _im_fc.set_clim(vmin=v, vmax=state["vmax"])
                _refresh_scale_controls()
                fig.canvas.draw_idle()
        except ValueError:
            pass

    def on_vmax(text):
        try:
            v = float(text)
            if v > state["vmin"]:
                src = _current_scale_source()
                state["vmax"] = v
                state[f"{src}_vmax"] = v
                if _scale_locked.get(src, False):
                    _locked_scale_values[src] = [state["vmin"], v]
                _im_fc.set_clim(vmin=state["vmin"], vmax=v)
                _refresh_scale_controls()
                fig.canvas.draw_idle()
        except ValueError:
            pass

    tb_vmin.on_submit(on_vmin)
    tb_vmax.on_submit(on_vmax)

    # ── stats panel ──────────────────────────────────────────────────────────

    _grouped_rois_cache = [None, []]

    def _grouped_rois():
        rois = state.get("rois", [])
        signature = (id(sdata.get("source_id_map")), tuple(
            (id(roi["mask"]), roi.get("roi_name"), roi.get("zone"),
             roi.get("line_name"), roi.get("treatment"), roi.get("sample_id"),
             roi.get("image_id"), roi.get("root_area"), roi.get("colour"))
            for roi in rois))
        if _grouped_rois_cache[0] != signature:
            _grouped_rois_cache[:] = [signature, group_rois_by_label(
                rois, sdata.get("source_id_map"))]
        return _grouped_rois_cache[1]

    def _water_stats():
        wm = state.get("water_mask")
        if wm is None:
            return None, None, 0
        wv = _ref_values(state["M_use"], wm)
        if wv.size == 0:
            return None, None, 0
        return (float(np.mean(wv)),
                float(np.std(wv, ddof=1)) if wv.size > 1 else 0.0,
                int(wv.size))

    def _water_shift_summary():
        wm = state.get("water_mask")
        if wm is None:
            return _summary_values([])
        return _summary_values(_ref_values(state["M_use"], wm))

    def _width_values(mask):
        M_width = _roi_value_maps(mask)[1]
        if M_width is None:
            return np.array([], dtype=float)
        return _valid_values(M_width, mask)

    def _paired_shift_width_values(mask):
        clean = np.asarray(mask, dtype=bool)
        S_roi, M_width = _roi_value_maps(clean)
        shift_vals = S_roi[clean]
        if M_width is None:
            finite_shift = np.isfinite(shift_vals)
            return (shift_vals[finite_shift], np.array([], dtype=float),
                    int(clean.sum()), int(finite_shift.sum()), 0, int(finite_shift.sum()))
        width_vals = M_width[clean]
        finite_shift = np.isfinite(shift_vals)
        finite_width = np.isfinite(width_vals)
        paired = finite_shift & finite_width
        return (shift_vals[finite_shift], width_vals[finite_width],
                int(clean.sum()), int(finite_shift.sum()),
                int(finite_width.sum()), int(paired.sum()))

    def _update_stats():
        """Refresh the compact stats strip at the bottom of the right column."""
        w_mean, _w_sd, w_n = _water_stats()
        wsum = _water_shift_summary()
        oi  = state.get("outlier_info", {})
        pct = oi.get("pct_removed", 0.0)

        def _f(v):
            return f"{v:.4f}" if np.isfinite(v) else "n/a"

        parts = []
        if w_mean is not None:
            wp = _primary_from_summary(wsum, config.primary_stat)
            reference_name = state.get("water_label", "water").title()
            parts.append(f"{reference_name} {config.primary_stat}={_f(wp)} n={w_n}")

        for roi in _grouped_rois():
            vals = _valid_values(_roi_value_maps(roi["mask"])[0], roi["mask"])
            if vals.size == 0:
                continue
            sm = _summary_values(vals)
            shift_primary = _primary_from_summary(sm, config.primary_stat)
            water_primary = _primary_from_summary(wsum, config.primary_stat)
            norm_shift = compute_water_normalised_shift(shift_primary, water_primary)
            shift_display = norm_shift if config.normalize_shift else shift_primary
            width_primary = _primary_from_summary(_summary_values(_width_values(roi["mask"])), config.primary_stat)
            width_s = f"  width={_f(width_primary)}" if np.isfinite(width_primary) else ""
            shift_label = "norm" if config.normalize_shift else f"shift_{config.primary_stat}"
            parts.append(
                f"{roi['zone'][:12]} ({roi['roi_pieces']} part)  "
                f"{shift_label}={_f(shift_display)}{width_s}")

        footer = f"[{state.get('outlier_method','IQR')}  {pct:.1f}% removed]"
        notes  = state.get("notes", "")
        if notes:
            footer += f"  | {notes[:40]}"

        lines = parts + [footer] if parts else [footer]
        stats_txt.set_text("  ".join(lines[:1]) + ("\n" + "\n".join(lines[1:]) if len(lines) > 1 else ""))
        fig.canvas.draw_idle()

    def _update_dist():
        ax_dist.cla()
        ax_dist.set_facecolor(_BG)
        for sp in ax_dist.spines.values():
            sp.set_edgecolor(_RULE)
        ax_dist.tick_params(colors=_TXT, labelsize=7)
        ax_dist.set_xlabel("")
        source = _current_scale_source()
        if source not in ("shift", "width", "intensity"):
            ax_dist.set_title("ROI distribution | select shift or width", **_tk)
            fig.canvas.draw_idle()
            return
        displayed = _current_map()
        qc_required = _qc_required() and source in ("shift", "width")
        ax_dist.set_title(f"ROI distribution  |  {_current_map_label()}", **_tk)

        groups = []
        if state.get("water_mask") is not None:
            groups.append((state.get("water_label", "water").title(),
                           state["water_mask"], WATER_COLOUR))
        for roi in _grouped_rois():
            if roi["mask"].any():
                groups.append((f"{roi['zone']} ({roi['roi_pieces']} part)",
                               roi["mask"], roi["colour"]))
        if not groups or displayed is None:
            ax_dist.text(0.5, 0.5, "Draw ROIs to see distribution",
                         transform=ax_dist.transAxes,
                         ha="center", va="center",
                         fontsize=9, color="#555577")
            fig.canvas.draw_idle()
            return
        rng = np.random.default_rng(42)
        x_values = []
        labels = []
        accepted_total = 0
        source_ids = sdata.get("source_id_map")
        for y, (name, mask, colour) in enumerate(groups):
            if source == "intensity":
                analyzed = displayed
            else:
                shift_values, width_values = _roi_value_maps(mask)
                analyzed = shift_values if source == "shift" else width_values
            used, excluded = roi_distribution_values(
                displayed, analyzed, mask, source_ids, qc_required)
            selected_count = int(np.count_nonzero(
                collapse_mask_by_source_id(mask, source_ids)))
            accepted_total += used.size
            labels.append(name)
            if excluded.size:
                bounds = _draw_violin_strip(ax_dist, excluded, y, colour,
                                            rng=rng, preview=True)
                x_values.append(np.asarray(bounds))
            if used.size:
                bounds = _draw_violin_strip(ax_dist, used, y, colour, rng=rng)
                x_values.append(np.asarray(bounds))
            summary_text = roi_distribution_summary(
                used, excluded, config.primary_stat, qc_required, selected_count)
            if qc_required:
                counts = spectral_qc_counts(
                    mask, source_ids, sdata.get("qc_records", {}), source,
                    sdata.get("qc_policy", SPECTRAL_QC_DEFAULTS))
                eligible = counts["accepted"] + (
                    counts["review"] if sdata["qc_policy"].get(
                        "include_review_descriptive", False) else 0)
                summary_text += (f"\nselected {selected_count} | QC excluded "
                                 f"{selected_count - eligible} | outlier "
                                 f"{max(0, eligible - used.size)}")
            summary_values = used if used.size else excluded
            if summary_values.size > 1:
                summary = _summary_values(summary_values)
                center = _primary_from_summary(summary, config.primary_stat)
                linestyle = "--" if not used.size else "-"
                ax_dist.hlines(y + 0.04,
                               center - summary["sd"], center + summary["sd"],
                               color=colour, linewidth=1.6, linestyle=linestyle,
                               alpha=0.7, zorder=4)
                ax_dist.vlines(center, y - 0.04, y + 0.12,
                               color=colour, linewidth=1.2, alpha=0.7, zorder=4)
                x_values.append(np.array([center - summary["sd"],
                                          center + summary["sd"]]))
            short_name = name if len(name) <= 22 else name[:19] + "..."
            ax_dist.text(0.01, y + 0.42, short_name,
                         transform=ax_dist.get_yaxis_transform(),
                         ha="left", va="top", fontsize=6.5, color=colour)
            ax_dist.text(0.99, y + 0.42, summary_text,
                         transform=ax_dist.get_yaxis_transform(),
                         ha="right", va="top", fontsize=6.5, color=colour)
        ax_dist.set_yticks(range(len(groups)))
        ax_dist.set_yticklabels(labels, fontsize=7, color=_TXT)
        ax_dist.set_ylim(-0.5, len(groups) - 0.05)
        if x_values:
            bounds = np.concatenate(x_values)
            low, high = float(np.min(bounds)), float(np.max(bounds))
            margin = max((high - low) * 0.08, 0.005)
            ax_dist.set_xlim(low - margin, high + margin)
        message = ("Review included for description; inference withheld"
                   if sdata["qc_policy"].get("include_review_descriptive", False) else
                   "Filled/solid: fit-screened; hollow/dashed: excluded"
                   if accepted_total else
                   "Preview only: no fit-accepted pixels")
        ax_dist.text(0.98, 0.98, message, transform=ax_dist.transAxes,
                     ha="right", va="top", fontsize=7, color="#666666")
        fig.canvas.draw_idle()

    def _update_hist():
        """Redraw the full-map histogram with per-ROI overlays."""
        ax_hist.cla()
        ax_hist.set_facecolor(_BG)
        for sp in ax_hist.spines.values():
            sp.set_edgecolor(_RULE)
        ax_hist.tick_params(colors=_TXT, labelsize=6)
        ax_hist.set_title("Full-map histogram (display values)",
                          fontsize=7, color=_TXT, pad=2)
        if _current_scale_source() not in ("shift", "width", "intensity"):
            fig.canvas.draw_idle()
            return

        M = _current_map()
        if M is None:
            fig.canvas.draw_idle()
            return

        source_ids = sdata.get("source_id_map")
        flat, _ = roi_distribution_values(
            M, M, np.isfinite(M), source_ids, qc_required=True)
        if flat.size == 0:
            fig.canvas.draw_idle()
            return

        # Background: all pixels
        bins = min(80, max(20, flat.size // 50))
        ax_hist.hist(flat, bins=bins, color="#888888", alpha=0.35, density=True,
                     linewidth=0)

        # Water overlay
        if state.get("water_mask") is not None:
            wv, _ = roi_distribution_values(
                M, M, state["water_mask"], source_ids, qc_required=True)
            if wv.size > 1:
                ax_hist.hist(wv, bins=max(10, wv.size // 20),
                             color=WATER_COLOUR, alpha=0.55, density=True,
                             linewidth=0, label=state.get("water_label", "water").title())
                ax_hist.axvline(float(np.median(wv)), color=WATER_COLOUR,
                                linewidth=1.2, linestyle="--")

        # Per-ROI overlays
        for roi in _grouped_rois():
            if not roi["mask"].any():
                continue
            rv, _ = roi_distribution_values(
                M, M, roi["mask"], source_ids, qc_required=True)
            if rv.size == 0:
                continue
            c = roi["colour"]
            ax_hist.hist(rv, bins=max(10, rv.size // 20),
                         color=c, alpha=0.55, density=True,
                         linewidth=0, label=roi["zone"])
            ax_hist.axvline(float(np.median(rv)), color=c,
                            linewidth=1.0, linestyle="--", alpha=0.8)

        ax_hist.set_xlabel(_current_map_label(), fontsize=6, color=_TXT_DIM)
        ax_hist.set_ylabel("density", fontsize=6, color=_TXT_DIM)
        if state.get("rois") or state.get("water_mask") is not None:
            ax_hist.legend(fontsize=5.5, loc="upper left",
                           facecolor=_BG, edgecolor=_RULE,
                           labelcolor=_TXT, framealpha=0.8)
        fig.canvas.draw_idle()

    # ── contours & overlays ──────────────────────────────────────────────────

    def _draw_contour(target_ax, mask, colour):
        cs = plot_source_pixel_markers(
            target_ax, mask, sdata.get("source_id_map"), colour)
        if cs is None:
            return None
        _cs["bf" if target_ax is ax else "fc"].append(cs)
        return cs

    def _draw_mask_pixels(target_ax, mask, colour, size=12, alpha=0.95):
        rows, cols = np.where(np.asarray(mask, dtype=bool))
        if rows.size == 0:
            return
        target_ax.scatter(cols, rows, s=size, marker="o",
                          c=[colour], edgecolors="none",
                          alpha=alpha, zorder=8)

    def _draw_water_overlays():
        for art in state.get("water_overlays", []):
            try:
                art.remove()
            except Exception:
                pass
            for side in ("bf", "fc"):
                if art in _cs[side]:
                    _cs[side].remove(art)
        state["water_overlays"] = []
        if state.get("water_mask") is None:
            return
        for target_ax in (ax, ax_fc):
            art = _draw_contour(target_ax, state["water_mask"], WATER_COLOUR)
            if art is not None:
                state["water_overlays"].append(art)

    def _update_legend():
        for _a in (ax, ax_fc):
            lg = _a.get_legend()
            if lg:
                try:
                    lg.remove()
                except Exception:
                    pass
        handles = []
        if state.get("water_mask") is not None:
            handles.append(Line2D([0], [0], color=WATER_COLOUR, lw=2,
                                  linestyle="--", label=state.get("water_label", "water").title()))
        handles += [
            Line2D([0], [0], color=r["colour"], lw=3,
                   label=f"{r['zone']} ({r['roi_pieces']} part)")
            for r in _grouped_rois()
        ]
        if handles:
            for _a in (ax, ax_fc):
                _a.legend(handles=handles, loc="upper right",
                          framealpha=0.6, fontsize=6.5)

    def _redraw_all():
        _invalidate_preview()
        _clear_cs("bf"); _clear_cs("fc")
        _rm_ellipse_previews()
        state["water_overlays"] = []
        _set_image(_im_bf, ax, sdata["bf_arr"])
        _set_fc_image(_current_map())
        _update_qc_overlay()
        _draw_water_overlays()
        for roi in _grouped_rois():
            _draw_contour(ax,    roi["mask"], roi["colour"])
            _draw_contour(ax_fc, roi["mask"], roi["colour"])
        dt = state.get("draw_target", "brillo")
        _pick_ax = ax if dt == "bf" else ax_fc
        for pp in state.get("pick_points", []):
            xi, yi = pp[0], pp[1]
            art, = _pick_ax.plot([xi], [yi], marker="o", markersize=6, color="red")
            pp[3] = art
        _update_legend()
        _update_stats()
        _update_dist()
        _update_hist()
        fig.canvas.draw_idle()

    # ── ellipse preview ──────────────────────────────────────────────────────

    def _rm_ellipse_previews():
        for key in ("ellipse_preview", "ellipse_preview_fc",
                    "ring_preview_i", "ring_preview_i_fc"):
            p = state.get(key)
            if p is not None:
                try:
                    p.remove()
                except Exception:
                    pass
                state[key] = None

    def _update_ellipse_preview(x1, y1, x2, y2):
        _rm_ellipse_previews()
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        ew, eh = abs(x2 - x1), abs(y2 - y1)
        if ew < 1 or eh < 1:
            _fast_refresh()
            return
        exp = state.get("expand_px", 0)
        ec  = WATER_COLOUR if state.get("water_roi_mode") else "red"
        # Preview on ax_fc (where drawing happens); mirror on ax for reference
        for tgt, key in ((ax_fc, "ellipse_preview_fc"), (ax, "ellipse_preview")):
            p = MplEllipse((cx, cy), ew + 2 * exp, eh + 2 * exp,
                           linewidth=1.5, edgecolor=ec,
                           facecolor="none", linestyle="--", animated=_use_blit)
            tgt.add_patch(p)
            state[key] = p
        if state.get("mode") == "Ellipse Ring" and not state.get("water_roi_mode"):
            t  = max(1, int(state.get("brush_radius", 1)))
            iw = max(0.0, ew + 2 * exp - 2 * t)
            ih = max(0.0, eh + 2 * exp - 2 * t)
            if iw > 0 and ih > 0:
                for tgt, key in ((ax_fc, "ring_preview_i_fc"),
                                 (ax, "ring_preview_i")):
                    p = MplEllipse((cx, cy), iw, ih, linewidth=1.0,
                                   edgecolor="cyan", facecolor="none",
                                   linestyle=":", animated=_use_blit)
                    tgt.add_patch(p)
                    state[key] = p
        _fast_refresh()

    # ── ROI finalise ─────────────────────────────────────────────────────────

    def _finalise_roi(mask, is_water=False):
        _flush_reapply()
        if mask is None:
            return
        if is_water and not _explicit_water_roi_label(state.get("current_zone")):
            state["water_roi_mode"] = False
            _refresh_water_button()
            status_txt.set_text("Enter water or buffer as the ROI label before selecting a reference.")
            fig.canvas.draw_idle()
            return
        if not is_water and _explicit_water_roi_label(state.get("current_zone")):
            status_txt.set_text("Click Water ROI before drawing a water/buffer reference.")
            fig.canvas.draw_idle()
            return
        mask = _canonical_roi_mask(mask, state.get("M_use"))
        mask = _collapse_roi_mask(mask)
        H, W = sdata["img_h"], sdata["img_w"]
        if mask.shape != (H, W):
            print(f"[ERROR] Mask shape mismatch: {mask.shape} vs {(H, W)}")
            return
        if not mask.any():
            status_txt.set_text("ROI contains no valid Brillouin pixels; please select a mapped area.")
            fig.canvas.draw_idle()
            return
        if is_water:
            state["water_mask"]     = mask
            state["water_label"]    = _explicit_water_roi_label(state["current_zone"])
            state["unverified_water_mask"] = None
            state["water_roi_mode"] = False
            _refresh_water_button()
            _draw_water_overlays()
        else:
            state["roi_id"] += 1
            zone = state["current_zone"].strip() or "unlabelled"
            meta = {
                "roi_name": zone,
                "line_name": state.get("current_genotype", "").strip(),
                "treatment": state.get("current_treatment", "").strip(),
                "sample_id": state.get("current_plant", "").strip(),
                "image_id": state.get("current_image_id", "").strip(),
                "root_area": state.get("current_root_area", "").strip(),
            }
            new_roi = {"id": state["roi_id"], "mask": mask,
                       "n_pixels": int(mask.sum()), "zone": zone, **meta}
            key, _ = _roi_group_key(new_roi)
            previous = next((roi for roi in state["rois"]
                             if _roi_group_key(roi)[0] == key), None)
            colour = (previous["colour"] if previous is not None else
                      COLOUR_CYCLE[(state["roi_id"] - 1) % len(COLOUR_CYCLE)])
            new_roi["colour"] = colour
            state["rois"].append(new_roi)
            _draw_contour(ax,    mask, colour)
            _draw_contour(ax_fc, mask, colour)
        _update_legend()
        _update_stats()
        _update_dist()
        _update_hist()
        _update_qc_overlay()
        _save_sidecar()
        fig.canvas.draw_idle()

    # ── apply ROI ────────────────────────────────────────────────────────────

    def apply_roi(_e=None):
        if state.get("phase") == "align":
            return
        H, W  = sdata["img_h"], sdata["img_w"]
        mode  = state.get("mode", "Brush")
        is_w  = state.get("water_roi_mode", False)

        if mode == "Brush":
            if not state.get("verts"):
                return
            mask = np.zeros((H, W), dtype=bool)
            r    = int(state.get("brush_radius", 0))
            stamp_brush_path(mask, state["verts"], r)
            state["verts"] = []
            _active_lines()[0].set_data([], [])
            _finalise_roi(mask, is_water=is_w)

        elif mode == "Pick" and not is_w:
            if state.get("pick_mask") is None:
                return
            _finalise_roi(state["pick_mask"])
            for art in state.get("pick_artists", []):
                try:
                    art.remove()
                except Exception:
                    pass
            state.update({"pick_mask": None,
                          "pick_artists": [],
                          "pick_points": []})
            fig.canvas.draw_idle()

        elif mode in ("Ellipse", "Ellipse Ring"):
            pending = state.get("_ellipse_pending")
            if pending:
                cx, cy, rx, ry = pending
                exp = state.get("expand_px", 0)
                if mode == "Ellipse Ring" and not is_w:
                    mask = ellipse_ring_to_mask(
                        cx, cy, rx, ry, H, W,
                        thickness=max(1, int(state.get("brush_radius", 1))),
                        expand_px=exp)
                else:
                    mask = ellipse_to_mask(cx, cy, rx, ry, H, W,
                                           expand_px=exp)
                state["ellipse_start"]    = None
                state["_ellipse_pending"] = None
                _rm_ellipse_previews()
                _finalise_roi(mask, is_water=is_w)
            else:
                status_txt.set_text(
                    "Click two opposite corners of the ellipse bounding box.")

        else:  # Polygon
            if len(state.get("verts", [])) < 3:
                status_txt.set_text("Polygon needs ≥3 vertices.")
                return
            mask = polygon_to_mask(state["verts"], H, W)
            state["verts"] = []
            _active_lines()[1].set_data([], [])
            _finalise_roi(mask, is_water=is_w)

    # ── undo ─────────────────────────────────────────────────────────────────

    def undo(_e=None):
        if state.get("pick_points"):
            xi, yi, r, art = state["pick_points"].pop()
            try:
                art.remove()
            except Exception:
                pass
            H, W = sdata["img_h"], sdata["img_w"]
            state["pick_mask"] = np.zeros((H, W), dtype=bool)
            for (xj, yj, rj, _) in state["pick_points"]:
                stamp_disk(state["pick_mask"], xj, yj, rj)
            state["pick_artists"] = [
                pp[3] for pp in state["pick_points"] if pp[3]]
            fig.canvas.draw_idle()
            return
        if state.get("ellipse_start") is not None:
            state["ellipse_start"]    = None
            state["_ellipse_pending"] = None
            _rm_ellipse_previews()
            fig.canvas.draw_idle()
            return
        if state.get("water_roi_mode"):
            _toggle_water()
            return
        if state.get("rois"):
            state["rois"].pop()
            state["roi_id"] = max(0, state["roi_id"] - 1)
            _redraw_all()
            _save_sidecar()
            return
        if state.get("water_mask") is not None:
            state["water_mask"] = None
            state["water_label"] = ""
            _draw_water_overlays()
            _refresh_water_button()
            _update_qc_overlay()
            _update_legend(); _update_stats(); _update_dist(); _update_hist()
            _save_sidecar()
            fig.canvas.draw_idle()

    # ── clear all ────────────────────────────────────────────────────────────

    def clear_all(_e=None):
        for art in state.get("pick_artists", []):
            try:
                art.remove()
            except Exception:
                pass
        state.update({
            "verts": [], "drawing": False, "rois": [], "roi_id": 0,
            "pick_mask": None, "pick_artists": [], "pick_points": [],
            "ellipse_start": None, "_ellipse_pending": None,
            "water_mask": None, "water_label": "",
            "unverified_water_mask": None,
            "water_roi_mode": False, "water_overlays": [],
        })
        _refresh_water_button()
        _rm_ellipse_previews()
        for _lb in (line_brush_fc, line_brush_bf):
            _lb.set_data([], [])
        for _lp in (line_poly_fc, line_poly_bf):
            _lp.set_data([], [])
        _clear_cs("bf"); _clear_cs("fc")
        _set_image(_im_bf, ax, sdata["bf_arr"])
        _set_fc_image(_current_map())
        _update_qc_overlay()
        _update_legend(); _update_stats(); _update_dist(); _update_hist()
        _save_sidecar()
        fig.canvas.draw_idle()

    # ── water ROI toggle ─────────────────────────────────────────────────────

    def _refresh_water_button():
        if btn_water is None:
            return
        enabled = bool(_explicit_water_roi_label(state.get("current_zone")))
        btn_water.color = "#d4eef8" if enabled else "#e8ecf0"
        btn_water.hovercolor = "#a8d8f0" if enabled else "#e8ecf0"
        btn_water.ax.set_facecolor(btn_water.color)
        btn_water.label.set_color("#006688" if enabled else "#777777")
        btn_water.label.set_text(
            "Drawing Water..." if state.get("water_roi_mode") else
            ("Water ROI ✓" if state.get("water_mask") is not None else "Water ROI"))

    def _toggle_water(_e=None):
        if btn_water is None:
            return
        if (not state.get("water_roi_mode") and
                not _explicit_water_roi_label(state.get("current_zone"))):
            status_txt.set_text("Enter water or buffer as the ROI label to enable Water ROI.")
            fig.canvas.draw_idle()
            return
        state["water_roi_mode"] = not state.get("water_roi_mode", False)
        if state["water_roi_mode"]:
            status_txt.set_text(
                "Water ROI mode: draw a region over pure water / buffer, "
                "then press Enter or click  Apply ROI.")
        else:
            _cancel_active_roi_drawing()
            status_txt.set_text("")
        _refresh_water_button()
        fig.canvas.draw_idle()

    if btn_water is not None:
        btn_water.on_clicked(_toggle_water)

    # ── batch reprocess ───────────────────────────────────────────────────────

    def _batch_reprocess(_e=None):
        """Reprocess all samples that have a saved sidecar JSON using current settings.

        For each sidecar found in the output directory the function:
          1. Loads the matching sample from config.samples (by name).
          2. Applies the current outlier method + current vmin/vmax locking.
          3. Re-exports CSVs (raw + summary) without prompting.
        The current sample is not reloaded at the end — the user stays on
        whatever sample they were on.
        """
        if not config.output_dir.exists():
            if _HAS_TK:
                _br = tk.Tk(); _br.withdraw()
                tk.messagebox.showinfo(
                    "Batch Reprocess",
                    "No output directory found.  Export at least one sample first.",
                    parent=_br)
                _br.destroy()
            else:
                print("[BATCH] No output directory found.")
            return

        sidecar_files = sorted(config.output_dir.glob("*_rois.json"))
        if not sidecar_files:
            if _HAS_TK:
                _br = tk.Tk(); _br.withdraw()
                tk.messagebox.showinfo(
                    "Batch Reprocess",
                    "No saved sidecar files found.  Export a sample to create one.",
                    parent=_br)
                _br.destroy()
            else:
                print("[BATCH] No sidecar files found.")
            return

        # Build a name→sample lookup from config
        sample_map = {s["name"]: s for s in config.samples}

        # Ask for confirmation
        names_found = [f.stem[:-5] for f in sidecar_files]  # strip "_rois"
        matched = [n for n in names_found if n in sample_map]
        if not matched:
            if _HAS_TK:
                _br = tk.Tk(); _br.withdraw()
                tk.messagebox.showinfo(
                    "Batch Reprocess",
                    "No sidecar files match any sample in the current session.",
                    parent=_br)
                _br.destroy()
            return

        do_run = True
        if _HAS_TK:
            _br = tk.Tk(); _br.withdraw()
            msg = (f"Reprocess {len(matched)} sample(s) using current outlier settings?\n\n"
                   + "\n".join(f"  • {n}" for n in matched)
                   + "\n\nCSV exports will be overwritten.")
            do_run = tk.messagebox.askyesno("Batch Reprocess", msg, parent=_br)
            _br.destroy()

        if not do_run:
            return

        # Reprocess through exactly the same path as an interactive export:
        # load sample -> reload sidecar ROIs (+ saved warp) -> current outlier
        # method/scope -> _export().  Statistics are regenerated once at the end.
        cur_idx = sample_idx[0]
        idx_by_name = {s["name"]: i for i, s in enumerate(config.samples)}
        print(f"\n[BATCH] Reprocessing {len(matched)} sample(s) with "
              f"method={_outlier_choice['method']}  scope={_outlier_scope()}")
        n_done = 0
        _batch_flag["on"] = True
        try:
            for name in matched:
                i = idx_by_name[name]
                sample_idx[0] = i
                try:
                    load_sample(i)
                except Exception as exc:
                    print(f"[BATCH] Skip {name}: could not load data ({exc})")
                    continue
                if not state.get("rois"):
                    print(f"[BATCH] Skip {name}: no ROIs in sidecar")
                    continue
                _export({
                    "fmt": "csv", "raw": True, "summary": True, "scope": "current",
                    "zone_combined": False, "bni_summary": False, "run_stats": False,
                    "stats_design": getattr(config, "stats_design", "factorial"),
                    "plot_order": getattr(config, "plot_order", {}),
                })
                n_done += 1
                print(f"[BATCH] Done: {name}")
            run_session_statistics(
                config.output_dir,
                design_mode=getattr(config, "stats_design", "factorial"),
                plot_order=getattr(config, "plot_order", {}),
                experimental_unit=config.experimental_unit,
                unit_column=config.unit_column,
                unit_confirmed=config.unit_confirmed,
                planned_comparisons=config.planned_comparisons)
            sample_idx[0] = cur_idx
            load_sample(cur_idx)
        finally:
            _batch_flag["on"] = False

        print(f"\n[BATCH] Finished: {n_done} sample(s).  Output → {config.output_dir}")
        if _HAS_TK:
            _br = tk.Tk(); _br.withdraw()
            tk.messagebox.showinfo(
                "Batch Reprocess",
                f"Reprocessed {n_done} sample(s) and regenerated the statistics.\nSee console for details.",
                parent=_br)
            _br.destroy()

    btn_batch.on_clicked(_batch_reprocess)

    # ── publication figure export ─────────────────────────────────────────────

    def _export_pub_figure(_e=None):
        """Export a clean, publication-ready heatmap figure (PNG + optional PDF).

        Opens a dialog for options: ROI outlines, pixel size for scalebar,
        title text, and whether to include a PDF alongside the PNG.
        Output is 300 dpi minimum.
        """
        if not sdata.get("name"):
            return
        if not _HAS_TK:
            _do_export_figure({})
            return

        _er = tk.Tk(); _er.withdraw()
        dlg = tk.Toplevel(_er)
        dlg.title("Export Publication Figure")
        dlg.configure(bg="#f5f5f5")
        dlg.resizable(False, False)
        dlg.grab_set()

        result_opts: list = [None]

        tk.Label(dlg, text="EXPORT PUBLICATION FIGURE",
                 font=("Helvetica", 10, "bold"),
                 bg="#f5f5f5", fg="#333333").pack(pady=(12, 4))

        tk.Frame(dlg, height=1, bg="#cccccc").pack(fill="x", padx=8, pady=4)

        roi_var  = tk.BooleanVar(value=True)
        pdf_var  = tk.BooleanVar(value=True)
        dpi_var  = tk.StringVar(value="300")
        px_var   = tk.StringVar(value="")
        title_var = tk.StringVar(value=sdata.get("name", ""))

        for text, var in [
            ("Overlay ROI outlines", roi_var),
            ("Also export PDF",      pdf_var),
        ]:
            tk.Checkbutton(dlg, text=text, variable=var,
                           bg="#f5f5f5").pack(anchor="w", padx=20, pady=2)

        frm = tk.Frame(dlg, bg="#f5f5f5")
        frm.pack(anchor="w", padx=16, pady=4)
        tk.Label(frm, text="Title:", bg="#f5f5f5", width=14,
                 anchor="w").grid(row=0, column=0)
        tk.Entry(frm, textvariable=title_var, width=28).grid(row=0, column=1)
        tk.Label(frm, text="DPI:", bg="#f5f5f5", width=14,
                 anchor="w").grid(row=1, column=0)
        tk.Entry(frm, textvariable=dpi_var, width=6).grid(row=1, column=1, sticky="w")
        tk.Label(frm, text="Pixel size (µm):", bg="#f5f5f5", width=14,
                 anchor="w").grid(row=2, column=0)
        tk.Entry(frm, textvariable=px_var, width=8).grid(row=2, column=1, sticky="w")
        tk.Label(frm, text="(leave blank → no scalebar)",
                 fg="#888888", bg="#f5f5f5", font=("Helvetica", 7)).grid(
            row=2, column=2, padx=4)

        tk.Frame(dlg, height=1, bg="#cccccc").pack(fill="x", padx=8, pady=6)

        bf = tk.Frame(dlg, bg="#f5f5f5")
        bf.pack(pady=(0, 12))

        def _ok():
            try:
                dpi = int(dpi_var.get())
            except ValueError:
                dpi = 300
            try:
                px_um = float(px_var.get()) if px_var.get().strip() else None
            except ValueError:
                px_um = None
            result_opts[0] = {
                "roi_outlines": roi_var.get(),
                "pdf":          pdf_var.get(),
                "dpi":          max(150, dpi),
                "px_um":        px_um,
                "title":        title_var.get().strip(),
            }
            dlg.destroy()

        tk.Button(bf, text="Export", command=_ok,
                  bg="#5500aa", fg="white",
                  font=("Helvetica", 10, "bold"), width=12).pack(side=tk.LEFT, padx=8)
        tk.Button(bf, text="Cancel", command=dlg.destroy,
                  width=8).pack(side=tk.LEFT, padx=4)

        dlg.wait_window()
        try:
            _er.destroy()
        except Exception:
            pass

        if result_opts[0] is None:
            return
        _do_export_figure(result_opts[0])

    def _do_export_figure(opts: dict):
        """Render and save the clean publication figure."""
        _flush_reapply()
        name     = sdata.get("name", "figure")
        dpi      = opts.get("dpi", 300)
        title_s  = opts.get("title", name)
        roi_on   = opts.get("roi_outlines", True)
        pdf_on   = opts.get("pdf", False)
        px_um    = opts.get("px_um", None)
        cmap_now = _im_fc.get_cmap().name

        fig_pub = MplFigure(figsize=(7, 6), facecolor="white")
        FigureCanvasAgg(fig_pub)
        ax_pub = fig_pub.add_subplot(1, 1, 1)

        im_data = state.get("M_use", np.zeros((2, 2)))
        ax_pub.imshow(im_data, cmap=cmap_now,
                      vmin=state["vmin"], vmax=state["vmax"],
                      aspect="equal", interpolation="nearest")

        if roi_on:
            for roi in _grouped_rois():
                plot_source_pixel_markers(
                    ax_pub, roi["mask"], sdata.get("source_id_map"),
                    roi["colour"], size=5)
            if state.get("water_mask") is not None:
                plot_source_pixel_markers(
                    ax_pub, state["water_mask"], sdata.get("source_id_map"),
                    WATER_COLOUR, size=5)

        ax_pub.set_axis_off()
        ax_pub.set_title(title_s, fontsize=11, pad=8)

        sm = matplotlib.cm.ScalarMappable(
            norm=matplotlib.colors.Normalize(
                vmin=state["vmin"], vmax=state["vmax"]),
            cmap=cmap_now)
        sm.set_array([])
        cb = fig_pub.colorbar(sm, ax=ax_pub, fraction=0.04, pad=0.02)
        cb.set_label("Brillouin shift (GHz)", fontsize=9)
        cb.ax.tick_params(labelsize=8)

        if px_um is not None:
            H, W = im_data.shape
            # Draw a 10 µm scalebar in the bottom-right corner
            bar_px = 10.0 / px_um
            x0, y0 = W * 0.95 - bar_px, H * 0.94
            ax_pub.plot([x0, x0 + bar_px], [y0, y0],
                        color="white", lw=2.5, solid_capstyle="butt")
            ax_pub.text(x0 + bar_px / 2, y0 - H * 0.02,
                        "10 µm", color="white",
                        ha="center", va="top", fontsize=8,
                        fontweight="bold")

        config.output_dir.mkdir(parents=True, exist_ok=True)
        png_path = config.output_dir / f"{name}_figure.png"
        fig_pub.savefig(png_path, dpi=dpi, bbox_inches="tight",
                        facecolor="white")
        print(f"[FIGURE] Saved → {png_path.name}  ({dpi} dpi)")

        if pdf_on:
            pdf_path = config.output_dir / f"{name}_figure.pdf"
            fig_pub.savefig(pdf_path, bbox_inches="tight", facecolor="white")
            print(f"[FIGURE] Saved → {pdf_path.name}")

        plt.close(fig_pub)

    # ── export options dialog ────────────────────────────────────────────────

    def _show_export_dialog() -> dict | None:
        """
        Show a tkinter modal dialog for export options.
        Returns an options dict, or None if the user cancels.
        Falls back to sensible defaults when tkinter is unavailable.
        """
        _defaults = dict(
            fmt="csv", raw=True, summary=True,
            scope="current", zone_combined=False, bni_summary=True,
            stats_design="factorial",
            spectral_qc_mode="csv_unverified",
            include_review=False,
            planned_comparisons="",
            plot_order={},
        )
        if not _HAS_TK:
            return _defaults

        result: list[dict | None] = [None]
        # The launcher's Tk root was destroyed; create a temporary hidden root
        # so that Toplevel has a valid parent and no blank window appears.
        _dlg_root = tk.Tk()
        _dlg_root.withdraw()
        dlg = tk.Toplevel(_dlg_root)
        dlg.title("Export Options")
        dlg.resizable(False, False)
        dlg.configure(bg="#f5f5f5")
        dlg.grab_set()   # modal
        PAD = dict(padx=12, pady=3)

        def _hdr(text):
            tk.Label(dlg, text=text, font=("Helvetica", 8, "bold"),
                     fg="#555555", bg="#f5f5f5").pack(
                anchor="w", padx=12, pady=(10, 2))
        def _sep():
            tk.Frame(dlg, height=1, bg="#cccccc").pack(
                fill="x", padx=8, pady=4)

        # ── Format ──────────────────────────────────────────────────────────
        _hdr("FORMAT")
        fmt_var = tk.StringVar(master=_dlg_root, value="csv")
        _excel_ok = True
        try:
            import openpyxl  # noqa: F401
        except ImportError:
            _excel_ok = False
        for val, lbl, enabled in [
            ("csv",  "CSV (.csv)",                     True),
            ("xlsx", "Excel (.xlsx)  [needs openpyxl]", _excel_ok),
            ("both", "Both CSV + Excel",                _excel_ok),
        ]:
            rb = tk.Radiobutton(dlg, text=lbl, variable=fmt_var, value=val,
                                bg="#f5f5f5",
                                state=tk.NORMAL if enabled else tk.DISABLED)
            rb.pack(anchor="w", padx=24, pady=1)

        # ── Content ──────────────────────────────────────────────────────────
        _sep(); _hdr("CONTENT")
        raw_var = tk.BooleanVar(master=_dlg_root, value=True)
        sum_var = tk.BooleanVar(master=_dlg_root, value=True)
        tk.Checkbutton(dlg, text="Raw pixel values per ROI",
                       variable=raw_var, bg="#f5f5f5").pack(
            anchor="w", padx=24, pady=1)
        tk.Checkbutton(dlg,
                       text="Per-ROI summary statistics (n, mean, median, SD, CV)",
                       variable=sum_var, bg="#f5f5f5").pack(
            anchor="w", padx=24, pady=1)

        _sep(); _hdr("SPECTRAL FIT QUALITY")
        qc_var = tk.StringVar(master=_dlg_root, value="require")
        tk.Radiobutton(
            dlg, text="Use spectral QC decisions (accepted pixels only)",
            variable=qc_var, value="require", bg="#f5f5f5").pack(anchor="w", padx=24)
        tk.Radiobutton(
            dlg, text="CSV-only descriptive export (ignores QC decisions; no p-values)",
            variable=qc_var, value="csv_unverified", bg="#f5f5f5").pack(anchor="w", padx=24)
        review_var = tk.BooleanVar(master=_dlg_root, value=False)
        tk.Checkbutton(
            dlg, text="Include amber review pixels (descriptive only; no p-values)",
            variable=review_var, bg="#f5f5f5").pack(anchor="w", padx=24)

        # ── Scope ────────────────────────────────────────────────────────────
        _sep(); _hdr("SCOPE")
        scope_var = tk.StringVar(master=_dlg_root, value="current")
        tk.Radiobutton(dlg, text="Current sample only",
                       variable=scope_var, value="current",
                       bg="#f5f5f5").pack(anchor="w", padx=24, pady=1)
        tk.Radiobutton(dlg, text="All processed samples (combined per-zone file)",
                       variable=scope_var, value="all",
                       bg="#f5f5f5").pack(anchor="w", padx=24, pady=1)

        # ── Statistical design ───────────────────────────────────────────────
        _sep(); _hdr("STATISTICAL DESIGN")
        stats_design_var = tk.StringVar(master=_dlg_root, value=getattr(config, "stats_design", "factorial"))
        tk.Radiobutton(
            dlg,
            text="Factorial line x treatment (including interaction, when estimable)",
            variable=stats_design_var, value="factorial",
            bg="#f5f5f5").pack(anchor="w", padx=24, pady=1)
        tk.Radiobutton(
            dlg,
            text="Completely randomized design  (compare line-treatment groups)",
            variable=stats_design_var, value="crd",
            bg="#f5f5f5").pack(anchor="w", padx=24, pady=1)
        planned_var = tk.StringVar(master=_dlg_root, value=getattr(config, "planned_comparisons", ""))
        planned_row = tk.Frame(dlg, bg="#f5f5f5")
        planned_row.pack(fill="x", padx=24, pady=2)
        tk.Label(planned_row, text="Treatment contrasts", bg="#f5f5f5").pack(side=tk.LEFT)
        tk.Entry(planned_row, textvariable=planned_var, width=30).pack(side=tk.LEFT, padx=6)
        tk.Label(planned_row, text="control:drug; control:salt", bg="#f5f5f5",
                 fg="#666666", font=("Helvetica", 7)).pack(side=tk.LEFT)

        # ── Publication plot order ──────────────────────────────────────────
        _sep(); _hdr("PUBLICATION PLOT ORDER")
        current_order = getattr(config, "plot_order", {}) or {}
        tk.Label(
            dlg,
            text="Optional. Use comma-separated labels. Blank keeps data order; treatment blanks put control/cont first.",
            bg="#f5f5f5", fg="#666666", font=("Helvetica", 7),
            justify=tk.LEFT, wraplength=430).pack(anchor="w", padx=24, pady=(0, 4))

        def _order_entry(label, key, example):
            row = tk.Frame(dlg, bg="#f5f5f5")
            row.pack(fill="x", padx=24, pady=1)
            tk.Label(row, text=label, width=12, anchor="w",
                     bg="#f5f5f5", fg="#444444").pack(side=tk.LEFT)
            var = tk.StringVar(master=_dlg_root, value=current_order.get(key, ""))
            ent = tk.Entry(row, textvariable=var, width=42)
            ent.pack(side=tk.LEFT, padx=(4, 0))
            tk.Label(row, text=example, bg="#f5f5f5", fg="#888888",
                     font=("Helvetica", 7)).pack(side=tk.LEFT, padx=6)
            return var

        roi_order_var = _order_entry("ROI/region", "roi", "outer, inner, cross")
        line_order_var = _order_entry("Line name", "line", "col-0, fer4")
        treatment_order_var = _order_entry("Treatment", "treatment", "control, cello, glu")

        # ── Optional combined files ───────────────────────────────────────────
        _sep(); _hdr("OPTIONAL COMBINED FILES")
        zone_comb_var = tk.BooleanVar(master=_dlg_root, value=False)
        tk.Checkbutton(
            dlg,
            text="Zone-combined CSV  (pool all processed samples per zone,\n"
                 "    e.g. combined_brillouin_curve.csv)",
            variable=zone_comb_var, bg="#f5f5f5", justify=tk.LEFT).pack(
            anchor="w", padx=24, pady=1)
        if config.water_enabled and _normalization_mode_label(getattr(config, "shift_normalization_mode", "water")) == "water":
            bni_var = tk.BooleanVar(master=_dlg_root, value=True)
            tk.Checkbutton(
                dlg, text="BNI summary CSV  (requires a Water ROI on each sample)",
                variable=bni_var, bg="#f5f5f5").pack(
                anchor="w", padx=24, pady=1)
        else:
            bni_var = None

        # ── Buttons ──────────────────────────────────────────────────────────
        _sep()
        bf = tk.Frame(dlg, bg="#f5f5f5")
        bf.pack(pady=(4, 12))

        def _ok():
            result[0] = dict(
                fmt          = fmt_var.get(),
                raw          = raw_var.get(),
                summary      = sum_var.get(),
                scope        = scope_var.get(),
                zone_combined= zone_comb_var.get(),
                bni_summary  = bni_var.get() if bni_var else False,
                stats_design = stats_design_var.get(),
                planned_comparisons = planned_var.get().strip(),
                spectral_qc_mode = qc_var.get(),
                include_review = bool(review_var.get() and qc_var.get() == "require"),
                plot_order   = {
                    "roi": roi_order_var.get().strip(),
                    "line": line_order_var.get().strip(),
                    "treatment": treatment_order_var.get().strip(),
                },
            )
            dlg.destroy()

        tk.Button(bf, text="Export", command=_ok,
                  bg="#27ae60", fg="white",
                  font=("Helvetica", 10, "bold"), width=12).pack(
            side=tk.LEFT, padx=8)
        tk.Button(bf, text="Cancel", command=dlg.destroy,
                  width=8).pack(side=tk.LEFT, padx=4)

        dlg.wait_window()
        try:
            _dlg_root.destroy()
        except Exception:
            pass
        return result[0]

    def _confirm_experimental_unit():
        """Ask for the experimental unit only when an inferential report is requested."""
        if not _HAS_TK:
            return bool(config.unit_confirmed and config.experimental_unit.strip())
        root = tk.Tk(); root.withdraw()
        dlg = tk.Toplevel(root)
        dlg.title("Statistical unit")
        dlg.resizable(False, False)
        dlg.grab_set()
        tk.Label(dlg, text="What was independently assigned to a treatment?",
                 font=("Helvetica", 10, "bold")).pack(anchor="w", padx=16, pady=(14, 4))
        tk.Label(dlg, text="Name the specimen (for example plant, animal, dish, or hydrogel).",
                 wraplength=420).pack(anchor="w", padx=16)
        unit_var = tk.StringVar(master=root, value=config.experimental_unit)
        tk.Entry(dlg, textvariable=unit_var, width=48).pack(anchor="w", padx=16, pady=6)
        unit_col_var = tk.StringVar(master=root, value=config.unit_column)
        tk.Radiobutton(dlg, text="Sample ID identifies each independent specimen",
                       variable=unit_col_var, value="sample_id").pack(anchor="w", padx=16)
        tk.Radiobutton(dlg, text="Each map is a different independent specimen",
                       variable=unit_col_var, value="sample").pack(anchor="w", padx=16)
        confirm_var = tk.BooleanVar(master=root, value=config.unit_confirmed)
        tk.Checkbutton(dlg, text="I verified the assignment and independence",
                       variable=confirm_var).pack(anchor="w", padx=16, pady=(8, 2))
        accepted = [False]

        def save():
            if not unit_var.get().strip() or not confirm_var.get():
                messagebox.showwarning("Statistical unit required",
                    "Name the independent specimen and confirm its assignment before reporting p-values.",
                    parent=dlg)
                return
            config.experimental_unit = unit_var.get().strip()
            config.unit_column = unit_col_var.get()
            config.unit_confirmed = True
            accepted[0] = True
            dlg.destroy()

        buttons = tk.Frame(dlg); buttons.pack(pady=(8, 14))
        tk.Button(buttons, text="Continue", command=save).pack(side=tk.LEFT, padx=6)
        tk.Button(buttons, text="Cancel", command=dlg.destroy).pack(side=tk.LEFT, padx=6)
        dlg.wait_window()
        root.destroy()
        return accepted[0]

    # ── export current sample ────────────────────────────────────────────────

    def _export(opts: dict | None = None):
        """
        Export the current sample.

        opts keys (all optional, fallback to True/csv/current):
          fmt           : "csv" | "xlsx" | "both"
          raw           : bool  — export raw pixel-value CSVs per ROI
          summary       : bool  — export per-ROI summary stats CSV
          scope         : "current" | "all"  (all → also trigger zone-combine)
          zone_combined : bool  — write combined_brillouin_{zone}.csv files now
          bni_summary   : bool  — write BNI_summary.csv now (needs water)
        """
        if opts is None:
            opts = {}
        _flush_reapply()
        fmt           = opts.get("fmt",           "csv")
        do_raw        = opts.get("raw",            True)
        do_summary    = opts.get("summary",        True)
        scope         = opts.get("scope",          "current")
        do_zone_comb  = opts.get("zone_combined",  False) or scope == "all"
        do_bni        = opts.get("bni_summary",    False)
        stats_design  = opts.get("stats_design", getattr(config, "stats_design", "factorial"))
        plot_order    = opts.get("plot_order", getattr(config, "plot_order", {}))
        config.stats_design = stats_design
        config.planned_comparisons = str(opts.get("planned_comparisons", "")).strip()
        config.plot_order = plot_order or {}
        config.experimental_unit = str(opts.get("experimental_unit", config.experimental_unit)).strip()
        config.unit_column = opts.get("unit_column", config.unit_column)
        config.unit_confirmed = bool(opts.get("unit_confirmed", config.unit_confirmed))
        qc_mode = opts.get("spectral_qc_mode", config.spectral_qc_mode)
        sdata["qc_mode"] = qc_mode
        config.spectral_qc_mode = qc_mode
        sdata["qc_policy"]["include_review_descriptive"] = bool(
            opts.get("include_review", False) and qc_mode == "require")
        if qc_mode == "require" and not _scan_qc_selected():
            if _HAS_TK:
                root = tk.Tk(); root.withdraw()
                messagebox.showwarning("Spectral QC incomplete",
                    "No QC-controlled export was written. " + status_txt.get_text() +
                    " You can choose CSV-only descriptive export instead.",
                    parent=root)
                root.destroy()
            return False

        name  = sdata["name"]
        M_use = state["M_use"]
        M_width = state.get("M_width_use")
        M_all = state.get("M_all_use") if state.get("M_all_use") is not None else M_use
        M_width_all = state.get("M_width_all_use")
        wsum = _water_shift_summary()
        primary_stat = "mean" if str(config.primary_stat).lower() == "mean" else "median"
        shift_norm_mode = _normalization_mode_label(
            getattr(config, "shift_normalization_mode", "water" if config.normalize_shift else "none"))
        width_norm_mode = _normalization_mode_label(
            getattr(config, "width_normalization_mode", "none"))
        shift_normalized = shift_norm_mode != "none"
        width_normalized = width_norm_mode != "none"

        config.output_dir.mkdir(parents=True, exist_ok=True)
        analysis_rois = _grouped_rois()

        def _save_df(df: pd.DataFrame, stem: str):
            """Save a DataFrame as CSV and/or Excel per fmt option."""
            if fmt in ("csv", "both") or stem.endswith("_ROIs_summary"):
                p = config.output_dir / f"{stem}.csv"
                df.to_csv(p, index=False)
                print(f"[SAVED] {p.name}  ({len(df)} rows)")
            if fmt in ("xlsx", "both"):
                try:
                    p = config.output_dir / f"{stem}.xlsx"
                    df.to_excel(p, index=False)
                    print(f"[SAVED] {p.name}")
                except Exception as exc:
                    print(f"[WARN] Excel export failed ({exc}); "
                          "install openpyxl with: pip install openpyxl")

        active_roi_csv_files = []

        def _roi_meta_dict(roi: dict):
            label = roi.get("roi_name") or roi.get("zone", "unlabelled")
            return {
                "sample": name,
                "measurement_source": sdata.get("measurement_source", "bmicro_csv"),
                "z_slice": sdata.get("z_slice"),
                "z_layer": sdata.get("z_layer", ""),
                "line_name": roi.get("line_name", roi.get("genotype", "")),
                "treatment": roi.get("treatment", ""),
                "sample_id": roi.get("sample_id", roi.get("plant", "")),
                "region": label,
                "roi_name": label,
                "image_id": roi.get("image_id", ""),
                "root_area": roi.get("root_area", ""),
                "ROI": roi.get("id", ""),
                "source_roi_ids": ";".join(map(str, roi.get(
                    "source_roi_ids", [roi.get("id", "")]))),
                "roi_pieces": roi.get("roi_pieces", 1),
            }

        def _qc_coverage(mask, metric):
            counts = spectral_qc_counts(mask, sdata.get("source_id_map"),
                                        sdata.get("qc_records", {}), metric,
                                        sdata.get("qc_policy", SPECTRAL_QC_DEFAULTS))
            fraction = (counts["accepted"] / counts["selected"]
                        if counts["selected"] else 0.0)
            return counts, fraction

        def _reference_coverage(mode, metric):
            mode = _normalization_mode_label(mode)
            if mode == "none":
                return 1.0
            mask = (state.get("water_mask") if mode == "water" else
                    (_internal_control_roi() or {}).get("mask"))
            return _qc_coverage(mask, metric)[1] if mask is not None else 0.0

        def _qc_summary_fields(mask):
            policy = sdata.get("qc_policy", SPECTRAL_QC_DEFAULTS)
            shift_counts, shift_fraction = _qc_coverage(mask, "shift")
            width_counts, width_fraction = _qc_coverage(mask, "width")
            shift_ref_fraction = _reference_coverage(shift_norm_mode, "shift")
            width_ref_fraction = _reference_coverage(width_norm_mode, "width")
            minimum = policy["minimum_roi_coverage"]
            h5_text = sdata.get("h5_path", "")
            fit_source = ("saved_evaluation" if h5_text and
                          bmicro_session_path(Path(h5_text)).is_file()
                          else "raw_reconstruction")
            raw_provenance_ready = raw_csv_inference_ready(policy, fit_source)
            qc_active = (qc_mode == "require" and policy.get("confirmed", False)
                         and policy.get("orientation_confirmed", False)
                         and raw_provenance_ready
                         and not policy.get("include_review_descriptive", False))
            return {
                "spectral_qc_mode": qc_mode,
                "spectral_qc_policy_confirmed": bool(policy.get("confirmed", False)),
                "qc_fit_source": fit_source,
                "qc_raw_csv_provenance_confirmed": bool(
                    policy.get("raw_csv_provenance_confirmed", False)),
                "qc_review_included_descriptive": bool(
                    policy.get("include_review_descriptive", False)),
                "spectral_qc_minimum_coverage": minimum,
                "qc_shift_selected": shift_counts["selected"],
                "qc_shift_accepted": shift_counts["accepted"],
                "qc_shift_review": shift_counts["review"],
                "qc_shift_rejected": shift_counts["rejected"],
                "qc_shift_unverified": shift_counts["unverified"],
                "qc_shift_review_pct": 100 * shift_counts["review"] / max(shift_counts["selected"], 1),
                "qc_shift_rejected_pct": 100 * shift_counts["rejected"] / max(shift_counts["selected"], 1),
                "qc_shift_unverified_pct": 100 * shift_counts["unverified"] / max(shift_counts["selected"], 1),
                "qc_shift_coverage": shift_fraction,
                "qc_shift_reference_coverage": shift_ref_fraction,
                "qc_shift_ready": bool(qc_active and shift_counts["accepted"] > 0 and
                                       shift_fraction >= minimum and
                                       shift_ref_fraction >= minimum),
                "qc_width_selected": width_counts["selected"],
                "qc_width_accepted": width_counts["accepted"],
                "qc_width_review": width_counts["review"],
                "qc_width_rejected": width_counts["rejected"],
                "qc_width_unverified": width_counts["unverified"],
                "qc_width_review_pct": 100 * width_counts["review"] / max(width_counts["selected"], 1),
                "qc_width_rejected_pct": 100 * width_counts["rejected"] / max(width_counts["selected"], 1),
                "qc_width_unverified_pct": 100 * width_counts["unverified"] / max(width_counts["selected"], 1),
                "qc_width_coverage": width_fraction,
                "qc_width_reference_coverage": width_ref_fraction,
                "qc_width_ready": bool(qc_active and M_width is not None and
                                       width_counts["accepted"] > 0 and
                                       width_fraction >= minimum and
                                       width_ref_fraction >= minimum),
            }

        def _annotate_qc_pixels(df):
            if df.empty or "source_csv_row" not in df.columns:
                return df
            source_ids = df["source_csv_row"] * sdata["csv_shape"][1] + df["source_csv_col"]
            records = sdata.get("qc_records", {})
            df["source_id"] = source_ids
            df["measurement_source"] = sdata.get("measurement_source", "bmicro_csv")
            df["spectral_qc_mode"] = qc_mode
            for metric in ("shift", "width"):
                df[f"{metric}_qc_status"] = [
                    spectral_qc_effective_status(
                        records.get(str(int(source_id)), {}), metric,
                        sdata.get("qc_policy", SPECTRAL_QC_DEFAULTS))
                    for source_id in source_ids]
                df[f"{metric}_qc_reason"] = [
                    records.get(str(int(source_id)), {}).get(f"{metric}_reasons", "")
                    for source_id in source_ids]
            return df

        def _save_qc_audit():
            id_map = sdata.get("source_id_map")
            if id_map is None:
                return
            source_ids = _selected_qc_ids()
            records = sdata.get("qc_records", {})
            source_cols = sdata["csv_shape"][1]
            memberships = {}
            roi_masks = [(str(roi.get("roi_name") or roi.get("zone", "")), roi["mask"])
                         for roi in analysis_rois]
            if state.get("water_mask") is not None:
                roi_masks.append((state.get("water_label", "water"),
                                  state["water_mask"]))
            for label, mask in roi_masks:
                for pixel_id in np.unique(id_map[np.asarray(mask, dtype=bool)]):
                    labels = memberships.setdefault(int(pixel_id), [])
                    if label not in labels:
                        labels.append(label)
            audit_rows = []
            for source_id in source_ids:
                row, col = divmod(source_id, source_cols)
                record = records.get(str(source_id), {})
                membership = memberships.get(source_id, [])
                audit_rows.append({
                    "sample": name, "source_id": source_id,
                    "source_csv_row": row, "source_csv_col": col,
                    "roi_memberships": "; ".join(membership),
                    "source_csv": Path(sdata.get("csv_path", "")).name,
                    "measurement_source": sdata.get("measurement_source", "bmicro_csv"),
                    "h5_x": "",
                    "h5_y": "",
                    "source_h5": Path(sdata.get("h5_path", "")).name,
                    "saved_evaluation": bmicro_session_path(Path(sdata["h5_path"])).name
                        if sdata.get("h5_path") else "",
                    "saved_evaluation_present": bool(sdata.get("h5_path") and
                        bmicro_session_path(Path(sdata["h5_path"])).is_file()),
                    "spectral_qc_mode": qc_mode,
                    "csv_shift_GHz": float(sdata["M_source_csv"][row, col]),
                    "csv_width_GHz": (float(sdata["M_width_source_csv"][row, col])
                        if sdata.get("M_width_source_csv") is not None and
                           sdata["M_width_source_csv"].shape == sdata["csv_shape"] else np.nan),
                    "h5_key": record.get("h5_key", ""),
                    **{key: record.get(key, "") for key in (
                        "shift_auto_status", "shift_status", "shift_reasons",
                        "shift_hard_invalid", "width_hard_invalid",
                        "shift_manual_reason", "shift_manual_at_utc",
                        "width_auto_status", "width_status", "width_reasons",
                        "width_manual_reason", "width_manual_at_utc",
                        "relative_rmse_max", "peak_to_residual_min", "hard_invalid",
                        "brillouin_local_snr_min",
                        "brillouin_fit_amplitude_to_background_min",
                        "rayleigh_fit_count", "rayleigh_expected_count",
                        "rayleigh_relative_rmse_max", "rayleigh_peak_to_residual_min",
                        "csv_shift_minus_fit_GHz", "csv_width_minus_fit_GHz",
                        "csv_shift_difference_alert", "csv_width_difference_alert")},
                    "shift_csv_eligibility": spectral_qc_effective_status(
                        record, "shift", sdata.get("qc_policy", SPECTRAL_QC_DEFAULTS)),
                    "width_csv_eligibility": spectral_qc_effective_status(
                        record, "width", sdata.get("qc_policy", SPECTRAL_QC_DEFAULTS)),
                    "fit_source": record.get("fit_source", ""),
                    "fit_provenance_note": record.get("fit_provenance_note", ""),
                    "source_correspondence_verified": record.get(
                        "source_correspondence_verified", False),
                    "qc_rule_version": record.get("qc_rule_version", ""),
                    "reconstructed_shift_GHz": record.get("reconstructed_shift_GHz", ""),
                    "reconstructed_width_GHz": record.get("reconstructed_width_GHz", ""),
                })
            pd.DataFrame(audit_rows).to_csv(
                config.output_dir / f"{name}_spectral_qc_pixels.csv", index=False)
            pd.DataFrame([{"sample": name, "spectral_qc_mode": qc_mode,
                           **sdata.get("qc_policy", SPECTRAL_QC_DEFAULTS),
                           "source_csv": Path(sdata.get("csv_path", "")).name,
                           "source_h5": Path(sdata.get("h5_path", "")).name}]).to_csv(
                config.output_dir / f"{name}_spectral_qc_policy.csv", index=False)

        _save_qc_audit()

        def _paired_values_from_maps(mask, shift_map, width_map):
            clean = np.asarray(mask, dtype=bool)
            shift_vals = shift_map[clean]
            if width_map is None:
                finite_shift = np.isfinite(shift_vals)
                return (shift_vals[finite_shift], np.array([], dtype=float),
                        int(clean.sum()), int(finite_shift.sum()), 0,
                        int(finite_shift.sum()))
            width_vals = width_map[clean]
            finite_shift = np.isfinite(shift_vals)
            finite_width = np.isfinite(width_vals)
            paired = finite_shift & finite_width
            return (shift_vals[finite_shift], width_vals[finite_width],
                    int(clean.sum()), int(finite_shift.sum()),
                    int(finite_width.sum()), int(paired.sum()))

        def _water_summary_for_map(shift_map):
            wm = state.get("water_mask")
            if wm is None:
                return _summary_values([])
            return _summary_values(_valid_values(shift_map, wm))

        def _internal_control_roi():
            for ref_roi in analysis_rois:
                labels = [
                    ref_roi.get("roi_name", ""),
                    ref_roi.get("zone", ""),
                    ref_roi.get("region", ""),
                ]
                if any(_is_internal_control_label(x) for x in labels):
                    return ref_roi
            return None

        def _reference_summary_for_map(data_map, mode):
            mode = _normalization_mode_label(mode)
            if mode == "none" or data_map is None:
                return _summary_values([]), "", ""
            if mode == "water":
                wm = state.get("water_mask")
                if wm is None:
                    return _summary_values([]), "water", "water"
                reference_name = state.get("water_label", "water")
                return (_summary_values(_ref_values(data_map, wm)),
                        reference_name, reference_name)
            ref_roi = _internal_control_roi()
            if ref_roi is None:
                return _summary_values([]), "internal_control_missing", ""
            label = ref_roi.get("roi_name") or ref_roi.get("zone") or "internal_control"
            return (_summary_values(_ref_values(data_map, ref_roi["mask"])),
                    label, ref_roi.get("id", ""))

        def _analysis_from_mode(primary_value, ref_summary, mode):
            mode = _normalization_mode_label(mode)
            if mode == "none":
                return primary_value, np.nan
            ref_primary = _primary_from_summary(ref_summary, primary_stat)
            norm_value = compute_normalised_value(primary_value, ref_primary)
            return norm_value, norm_value

        def _summary_rows_for_maps(shift_map, width_map, export_label,
                                   outlier_method, pct_removed):
            rows_local = []
            wsum_local = _water_summary_for_map(shift_map)
            shift_ref_sum, shift_ref_label, shift_ref_roi = _reference_summary_for_map(
                shift_map, shift_norm_mode)
            width_ref_sum, width_ref_label, width_ref_roi = _reference_summary_for_map(
                width_map, width_norm_mode)
            for roi in analysis_rois:
                vals, width_vals, n_pixels, n_shift_valid, n_width_valid, n_paired = (
                    _paired_values_from_maps(roi["mask"], shift_map, width_map))
                sm = _summary_values(vals)
                width_sm = _summary_values(width_vals)
                shift_primary = _primary_from_summary(sm, primary_stat)
                water_primary = _primary_from_summary(wsum_local, primary_stat)
                norm_shift = compute_water_normalised_shift(shift_primary, water_primary)
                shift_analysis_value, shift_normalized_value = _analysis_from_mode(
                    shift_primary, shift_ref_sum, shift_norm_mode)
                width_primary = _primary_from_summary(width_sm, primary_stat)
                width_analysis_value, width_normalized_value = _analysis_from_mode(
                    width_primary, width_ref_sum, width_norm_mode)
                norm_method, norm_p, norm_ok = _normality_result(vals)
                width_method, width_p, width_ok = _normality_result(width_vals)
                rows_local.append({
                    **_roi_meta_dict(roi),
                    "zone": roi["zone"],
                    "data_export": export_label,
                    "spectral_qc_mode": "all_data_no_outlier_or_spectral_qc",
                    "primary_statistic": primary_stat,
                    "shift_water_normalized": shift_normalized,
                    "shift_normalization_mode": shift_norm_mode,
                    "width_normalization_mode": width_norm_mode,
                    "n_pixels_selected": n_pixels,
                    "n_shift_valid_raw": n_shift_valid,
                    "n_width_valid_raw": n_width_valid,
                    "n_shift_width_paired": n_paired,
                    "n_shift": sm["n"],
                    "shift_mean_GHz": sm["mean"],
                    "shift_median_GHz": sm["median"],
                    "shift_primary_GHz": shift_primary,
                    "shift_sd_GHz": sm["sd"],
                    "shift_iqr_GHz": sm["iqr"],
                    "water_shift_mean_GHz": wsum_local["mean"],
                    "water_shift_median_GHz": wsum_local["median"],
                    "water_shift_primary_GHz": water_primary,
                    "water_normalized_shift": norm_shift,
                    "shift_normalization_factor_region": shift_ref_label,
                    "shift_normalization_factor_roi": shift_ref_roi,
                    "shift_normalization_factor_GHz": _primary_from_summary(shift_ref_sum, primary_stat),
                    "shift_normalized_value": shift_normalized_value,
                    "shift_analysis_value": shift_analysis_value,
                    "shift_normality_test": norm_method,
                    "shift_normality_p": norm_p,
                    "shift_normal_distribution": norm_ok,
                    "n_width": width_sm["n"],
                    "width_mean_GHz": width_sm["mean"],
                    "width_median_GHz": width_sm["median"],
                    "width_primary_GHz": width_primary,
                    "width_normalization_factor_region": width_ref_label,
                    "width_normalization_factor_roi": width_ref_roi,
                    "width_normalization_factor_GHz": _primary_from_summary(width_ref_sum, primary_stat),
                    "width_normalized_value": width_normalized_value,
                    "width_analysis_value": width_analysis_value,
                    "width_sd_GHz": width_sm["sd"],
                    "width_iqr_GHz": width_sm["iqr"],
                    "width_normality_test": width_method,
                    "width_normality_p": width_p,
                    "width_normal_distribution": width_ok,
                    "outlier_method": outlier_method,
                    "pct_removed": pct_removed,
                    "outlier_scope": "none (all data)",
                    "matrix_rotation_k": int(getattr(config, "rotate_k", 1)) % 4,
                    "flip_lr": bool(config.flip_lr),
                    "affine_warp_applied": bool(sdata.get("align_pairs_applied")),
                    "notes": state.get("notes", ""),
                })
            return rows_local

        # ── raw values per ROI ───────────────────────────────────────────────
        if do_raw:
            if not analysis_rois:
                print(f"[INFO] No ROIs to export for {name}.")
            for roi in analysis_rois:
                _S_r, _W_r = _roi_value_maps(roi["mask"])
                df_raw = _roi_pixel_table(roi["mask"], _S_r, _W_r,
                                          sdata.get("source_id_map"), sdata.get("csv_shape"))
                df_raw = _annotate_qc_pixels(df_raw)
                meta = _roi_meta_dict(roi)
                if not df_raw.empty:
                    for col, val in reversed(list(meta.items())):
                        if col in df_raw.columns:
                            df_raw[col] = val
                        else:
                            df_raw.insert(0, col, val)
                    df_raw.insert(len(meta), "data_export", "outlier_filtered")
                    stem = f"{name}_ROI{roi['id']}_{roi['zone']}"
                    _save_df(df_raw, stem)
                    if fmt in ("csv", "both"):
                        active_roi_csv_files.append(stem + ".csv")
                df_raw_all = _roi_pixel_table(roi["mask"], M_all, M_width_all,
                                              sdata.get("source_id_map"), sdata.get("csv_shape"))
                df_raw_all = _annotate_qc_pixels(df_raw_all)
                if not df_raw_all.empty:
                    for col, val in reversed(list(meta.items())):
                        if col in df_raw_all.columns:
                            df_raw_all[col] = val
                        else:
                            df_raw_all.insert(0, col, val)
                    df_raw_all.insert(len(meta), "data_export", "all_data_no_outlier_filter")
                    _save_df(
                        df_raw_all,
                        f"{name}_ROI{roi['id']}_{roi['zone']}_all_data")

            if state.get("water_mask") is not None:
                reference_name = state.get("water_label", "water")
                water_meta = {
                    "sample": name,
                    "line_name": state.get("current_genotype", "").strip(),
                    "treatment": state.get("current_treatment", "").strip(),
                    "sample_id": state.get("current_plant", "").strip(),
                    "region": reference_name,
                    "roi_name": reference_name,
                    "image_id": state.get("current_image_id", "").strip(),
                    "root_area": state.get("current_root_area", "").strip(),
                    "ROI": reference_name,
                }
                _S_w, _W_w = _roi_value_maps(state["water_mask"])
                df_water = _roi_pixel_table(state["water_mask"], _S_w, _W_w,
                                            sdata.get("source_id_map"), sdata.get("csv_shape"))
                df_water = _annotate_qc_pixels(df_water)
                if not df_water.empty:
                    for col, val in reversed(list(water_meta.items())):
                        df_water.insert(0, col, val)
                    df_water.insert(len(water_meta), "data_export", "outlier_filtered")
                    _save_df(df_water, f"{name}_water")
                df_water_all = _roi_pixel_table(state["water_mask"], M_all, M_width_all,
                                                sdata.get("source_id_map"), sdata.get("csv_shape"))
                df_water_all = _annotate_qc_pixels(df_water_all)
                if not df_water_all.empty:
                    for col, val in reversed(list(water_meta.items())):
                        df_water_all.insert(0, col, val)
                    df_water_all.insert(len(water_meta), "data_export", "all_data_no_outlier_filter")
                    _save_df(df_water_all, f"{name}_water_all_data")

        if do_raw:
            import json
            (config.output_dir / f"{name}_ROI_manifest.json").write_text(
                json.dumps({"sample": name,
                            "active_roi_csv_files": active_roi_csv_files}, indent=2),
                encoding="utf-8")

        # ── summary stats per ROI ────────────────────────────────────────────
        if do_summary:
            rows = []
            oi   = state.get("outlier_info", {})
            pre_iqr_shift_map = _qc_filter_matrix(M_all, "shift")
            pre_iqr_width_map = _qc_filter_matrix(M_width_all, "width")
            shift_ref_sum, shift_ref_label, shift_ref_roi = _reference_summary_for_map(
                M_use, shift_norm_mode)
            width_ref_sum, width_ref_label, width_ref_roi = _reference_summary_for_map(
                M_width, width_norm_mode)
            for roi in analysis_rois:
                vals, width_vals_paired, n_pixels, n_shift_valid, n_width_valid, n_paired = (
                    _paired_shift_width_values(roi["mask"]))
                sm = _summary_values(vals)
                width_sm = _summary_values(width_vals_paired)
                shift_primary = _primary_from_summary(sm, primary_stat)
                water_primary = _primary_from_summary(wsum, primary_stat)
                norm_shift = compute_water_normalised_shift(shift_primary, water_primary)
                shift_analysis_value, shift_normalized_value = _analysis_from_mode(
                    shift_primary, shift_ref_sum, shift_norm_mode)
                width_primary = _primary_from_summary(width_sm, primary_stat)
                width_analysis_value, width_normalized_value = _analysis_from_mode(
                    width_primary, width_ref_sum, width_norm_mode)
                norm_method, norm_p, norm_ok = _normality_result(vals)
                width_method, width_p, width_ok = _normality_result(width_vals_paired)
                meta = _roi_meta_dict(roi)
                shift_qc = spectral_qc_counts(
                    roi["mask"], sdata.get("source_id_map"),
                    sdata.get("qc_records", {}), "shift", sdata["qc_policy"])
                width_qc = spectral_qc_counts(
                    roi["mask"], sdata.get("source_id_map"),
                    sdata.get("qc_records", {}), "width", sdata["qc_policy"])
                include_review = bool(sdata["qc_policy"].get(
                    "include_review_descriptive", False))
                shift_eligible = (shift_qc["accepted"] +
                    (shift_qc["review"] if include_review else 0)
                    if qc_mode == "require" else n_pixels)
                width_eligible = (width_qc["accepted"] +
                    (width_qc["review"] if include_review else 0)
                    if qc_mode == "require" else n_pixels)
                selected_mask = np.asarray(roi["mask"], dtype=bool)
                shift_before_iqr = int(np.isfinite(pre_iqr_shift_map[selected_mask]).sum())
                width_before_iqr = (int(np.isfinite(
                    pre_iqr_width_map[selected_mask]).sum())
                    if pre_iqr_width_map is not None else 0)
                rows.append({
                    **meta,
                    "zone": roi["zone"],
                    **_qc_summary_fields(roi["mask"]),
                    "data_export": "outlier_filtered",
                    "primary_statistic": primary_stat,
                    "shift_water_normalized": shift_normalized,
                    "shift_normalization_mode": shift_norm_mode,
                    "width_normalization_mode": width_norm_mode,
                    "n_pixels_selected": n_pixels,
                    "n_shift_qc_excluded": max(0, n_pixels - shift_eligible),
                    "n_width_qc_excluded": (max(0, n_pixels - width_eligible)
                                            if M_width is not None else np.nan),
                    "n_shift_missing_after_qc": max(0, shift_eligible - shift_before_iqr),
                    "n_width_missing_after_qc": (max(0, width_eligible - width_before_iqr)
                                                  if M_width is not None else np.nan),
                    "n_shift_outlier_removed": max(0, shift_before_iqr - n_shift_valid),
                    "n_width_outlier_removed": (max(0, width_before_iqr - n_width_valid)
                                                if M_width is not None else np.nan),
                    "n_shift_valid_raw": n_shift_valid,
                    "n_width_valid_raw": n_width_valid,
                    "n_shift_width_paired": n_paired,
                    "n_shift": sm["n"],
                    "shift_mean_GHz": sm["mean"],
                    "shift_median_GHz": sm["median"],
                    "shift_primary_GHz": shift_primary,
                    "shift_sd_GHz": sm["sd"],
                    "shift_iqr_GHz": sm["iqr"],
                    "water_shift_mean_GHz": wsum["mean"],
                    "water_shift_median_GHz": wsum["median"],
                    "water_shift_primary_GHz": water_primary,
                    "water_normalized_shift": norm_shift,
                    "shift_normalization_factor_region": shift_ref_label,
                    "shift_normalization_factor_roi": shift_ref_roi,
                    "shift_normalization_factor_GHz": _primary_from_summary(shift_ref_sum, primary_stat),
                    "shift_normalized_value": shift_normalized_value,
                    "shift_analysis_value": shift_analysis_value,
                    "shift_normality_test": norm_method,
                    "shift_normality_p": norm_p,
                    "shift_normal_distribution": norm_ok,
                    "n_width": width_sm["n"],
                    "width_mean_GHz": width_sm["mean"],
                    "width_median_GHz": width_sm["median"],
                    "width_primary_GHz": width_primary,
                    "width_normalization_factor_region": width_ref_label,
                    "width_normalization_factor_roi": width_ref_roi,
                    "width_normalization_factor_GHz": _primary_from_summary(width_ref_sum, primary_stat),
                    "width_normalized_value": width_normalized_value,
                    "width_analysis_value": width_analysis_value,
                    "width_sd_GHz": width_sm["sd"],
                    "width_iqr_GHz": width_sm["iqr"],
                    "width_normality_test": width_method,
                    "width_normality_p": width_p,
                    "width_normal_distribution": width_ok,
                    "outlier_method": state["outlier_method"],
                    "pct_removed": oi.get("pct_removed", 0.0),
                    "outlier_scope": _outlier_scope(),
                    "pct_removed_roi": _pct_removed_roi(roi["mask"]),
                    "matrix_rotation_k": int(getattr(config, "rotate_k", 1)) % 4,
                    "flip_lr": bool(config.flip_lr),
                    "affine_warp_applied": bool(sdata.get("align_pairs_applied")),
                    "notes": state.get("notes", ""),
                })
            _save_df(pd.DataFrame(rows), f"{name}_ROIs_summary")
            rows_all = _summary_rows_for_maps(
                M_all, M_width_all, "all_data_no_outlier_filter",
                "none_all_data", 0.0)
            if rows_all:
                _save_df(pd.DataFrame(rows_all), f"{name}_ROIs_summary_all_data")

        # Save ROIs to sidecar JSON for session persistence
        _save_sidecar()

        def _draw_export_contours(axes):
            if state.get("water_mask") is not None:
                for _a2 in axes:
                    plot_source_pixel_markers(
                        _a2, state["water_mask"], sdata.get("source_id_map"),
                        WATER_COLOUR, size=8)
            for roi in analysis_rois:
                for _a2 in axes:
                    plot_source_pixel_markers(
                        _a2, roi["mask"], sdata.get("source_id_map"),
                        roi["colour"], size=8)

        def _show_export_image(axis, arr, *, cmap=None, vmin=None, vmax=None):
            """Draw overlay panels without stretching pixel geometry."""
            h, w = arr.shape[:2]
            kwargs = dict(aspect="equal", interpolation="nearest")
            if cmap is not None:
                kwargs.update(cmap=cmap, vmin=vmin, vmax=vmax)
            axis.imshow(arr, **kwargs)
            axis.set_xlim(-0.5, w - 0.5)
            axis.set_ylim(h - 0.5, -0.5)
            axis.set_aspect("equal", adjustable="box")
            try:
                axis.set_box_aspect(h / w)
            except Exception:
                pass
            axis.set_axis_off()

        def _save_overlay_figure(map_arr, title, out_name, vmin=None, vmax=None):
            bf_arr = sdata["bf_arr"]
            bf_h, bf_w = bf_arr.shape[:2]
            map_h, map_w = map_arr.shape[:2]
            width_ratios = [bf_w / max(bf_h, 1), map_w / max(map_h, 1)]
            fig_overlay = MplFigure(figsize=(10, 5), constrained_layout=True)
            FigureCanvasAgg(fig_overlay)
            ax_left, ax_right = fig_overlay.subplots(
                1, 2, gridspec_kw={"width_ratios": width_ratios})
            _show_export_image(ax_left, bf_arr)
            ax_left.set_title("Bright Field + ROIs", fontsize=9)
            _show_export_image(
                ax_right, map_arr, cmap=cmap_now, vmin=vmin, vmax=vmax)
            ax_right.set_title(title, fontsize=9)
            _draw_export_contours((ax_left, ax_right))
            fig_overlay.savefig(config.output_dir / out_name,
                                dpi=220, bbox_inches="tight",
                                facecolor="white")
            plt.close(fig_overlay)
            print(f"[SAVED] {out_name}")

        # Overlay images for shift and width maps
        cmap_now = _im_fc.get_cmap().name
        shift_vmin = state.get("shift_vmin", state.get("vmin"))
        shift_vmax = state.get("shift_vmax", state.get("vmax"))
        _save_overlay_figure(
            M_use,
            f"Brillouin Shift (GHz)  |  {state['outlier_method']}",
            f"{name}_shift_ROIs_overlay.png",
            vmin=shift_vmin,
            vmax=shift_vmax)

        if M_width is not None:
            wvmin = state.get("width_vmin")
            wvmax = state.get("width_vmax")
            if wvmin is None or wvmax is None:
                wvmin, wvmax = _auto_display_range(M_width, 0.0, 1.0)
            _save_overlay_figure(
                M_width,
                f"Brillouin Width/FWHM (GHz)  |  {state['outlier_method']}",
                f"{name}_width_ROIs_overlay.png",
                vmin=wvmin,
                vmax=wvmax)

        # ── optional post-processing steps ───────────────────────────────────
        if do_zone_comb:
            found = combine_by_zone(config.output_dir)
            if found:
                print(f"[COMBINE] Zones: {', '.join(found)}")
        if do_bni and config.water_enabled and shift_norm_mode == "water":
            compute_bni_summary(config.output_dir)
        if opts.get("run_stats", True):
            run_session_statistics(config.output_dir, design_mode=stats_design,
                                   plot_order=config.plot_order,
                                   experimental_unit=config.experimental_unit,
                                   unit_column=config.unit_column,
                                   unit_confirmed=config.unit_confirmed,
                                   planned_comparisons=config.planned_comparisons)
        return True

    # ── ROI sidecar (session persistence) ────────────────────────────────────

    def _export_stats_report(_e=None):
        """Save current ROI summaries and immediately regenerate statistics."""
        if state.get("phase") != "analysis":
            return
        status_txt.set_text("Preparing specimen-level statistical report...")
        fig.canvas.draw_idle()
        opts = _show_export_dialog()
        if opts is None:
            return
        opts.update({
            "raw": False,
            "summary": True,
            "scope": "all",
            "zone_combined": False,
            "bni_summary": False,
        })
        if opts.get("spectral_qc_mode") == "require" and not _confirm_experimental_unit():
            return
        if state.get("rois"):
            if not _export(opts):
                if not _HAS_TK:
                    return
                root = tk.Tk(); root.withdraw()
                descriptive = messagebox.askyesno(
                    "Spectral QC unavailable",
                    "Create a CSV-only descriptive report instead? "
                    "No pixels will be called QC-accepted and no p-values will be reported.",
                    parent=root)
                root.destroy()
                if not descriptive or not _export({**opts, "spectral_qc_mode": "csv_unverified",
                                                    "include_review": False}):
                    return
        else:
            config.planned_comparisons = str(opts.get("planned_comparisons", "")).strip()
            config.output_dir.mkdir(parents=True, exist_ok=True)
            run_session_statistics(
                config.output_dir,
                design_mode=opts.get("stats_design", getattr(config, "stats_design", "factorial")),
                plot_order=opts.get("plot_order", getattr(config, "plot_order", {})),
                experimental_unit=opts.get("experimental_unit", config.experimental_unit),
                unit_column=opts.get("unit_column", config.unit_column),
                unit_confirmed=opts.get("unit_confirmed", config.unit_confirmed),
                planned_comparisons=opts.get("planned_comparisons", ""))
        if _HAS_TK:
            _sr = tk.Tk(); _sr.withdraw()
            status_file = config.output_dir / "analysis_status.csv"
            status = (pd.read_csv(status_file).iloc[0].to_dict()
                      if status_file.exists() else {"status": "WITHHELD", "reason": "No report was generated."})
            if status.get("status") == "VALID":
                messagebox.showinfo("Statistical Report",
                                    "Statistical tables and figures were regenerated in:\n" +
                                    str(config.output_dir),
                                    parent=_sr)
            elif status.get("status") == "PARTIAL":
                messagebox.showwarning("Partial Statistical Report",
                                       "Some comparisons were estimable, but other outcomes or models "
                                       "were withheld. Check analysis_status.csv and model_assumptions.csv in:\n" +
                                       str(config.output_dir), parent=_sr)
            else:
                messagebox.showwarning("Descriptive Report Saved",
                                       "ROI values and audit tables were saved, but p-values are withheld.\n" +
                                       str(status.get("reason", status.get("warning",
                                           "Check analysis_status.csv."))) +
                                       "\n\nSee analysis_report.txt in:\n" + str(config.output_dir), parent=_sr)
            _sr.destroy()

    def _apply_metadata_to_existing_rois(_e=None):
        """Correct metadata on existing ROIs, then rewrite reports without redrawing masks."""
        if state.get("phase") != "analysis":
            return
        rois = state.get("rois", [])
        if not rois:
            status_txt.set_text("No ROIs to update. Draw or reload ROIs first.")
            fig.canvas.draw_idle()
            return

        current_zone = str(state.get("current_zone", "")).strip()
        sample_meta = {
            "line_name": str(state.get("current_genotype", "")).strip(),
            "treatment": str(state.get("current_treatment", "")).strip(),
            "sample_id": str(state.get("current_plant", "")).strip(),
            "image_id": str(state.get("current_image_id", "")).strip(),
            "root_area": str(state.get("current_root_area", "")).strip(),
        }

        existing_labels = sorted({
            str(roi.get("roi_name", roi.get("zone", ""))).strip()
            for roi in rois
        })
        existing_labels = [x for x in existing_labels if x]
        label_map = {}
        if current_zone and (len(rois) == 1 or len(existing_labels) <= 1):
            for old in existing_labels or [str(rois[0].get("zone", "unlabelled"))]:
                label_map[old] = current_zone
        elif _HAS_TK and len(existing_labels) > 1:
            label_result: list[dict | None] = [None]
            _root = tk.Tk(); _root.withdraw()
            dlg = tk.Toplevel(_root)
            dlg.title("Correct ROI Labels")
            dlg.resizable(False, False)
            dlg.configure(bg="#f5f5f5")
            dlg.grab_set()
            tk.Label(
                dlg,
                text="Edit ROI labels below. Leave unchanged labels as they are.",
                bg="#f5f5f5", fg="#333333",
                font=("Helvetica", 9, "bold")).grid(
                row=0, column=0, columnspan=2, sticky="w", padx=12, pady=(12, 6))
            entries = {}
            for row_i, old in enumerate(existing_labels, start=1):
                tk.Label(dlg, text=old, bg="#f5f5f5", fg="#555555").grid(
                    row=row_i, column=0, sticky="e", padx=8, pady=2)
                var = tk.StringVar(value=old)
                ent = tk.Entry(dlg, textvariable=var, width=24)
                ent.grid(row=row_i, column=1, sticky="w", padx=8, pady=2)
                entries[old] = var
            btn_frame = tk.Frame(dlg, bg="#f5f5f5")
            btn_frame.grid(row=len(existing_labels) + 1, column=0, columnspan=2, pady=10)

            def _ok_labels():
                label_result[0] = {
                    old: var.get().strip() or old
                    for old, var in entries.items()
                }
                dlg.destroy()

            tk.Button(btn_frame, text="Apply", command=_ok_labels,
                      bg="#27ae60", fg="white", width=10).pack(side=tk.LEFT, padx=6)
            tk.Button(btn_frame, text="Cancel", command=dlg.destroy,
                      width=10).pack(side=tk.LEFT, padx=6)
            dlg.wait_window()
            try:
                _root.destroy()
            except Exception:
                pass
            if label_result[0] is None:
                return
            label_map = label_result[0]
        elif current_zone:
            for old in existing_labels:
                label_map[old] = current_zone

        for roi in rois:
            roi.update(sample_meta)
            old_label = str(roi.get("roi_name", roi.get("zone", ""))).strip()
            if old_label in label_map:
                roi["zone"] = label_map[old_label]
                roi["roi_name"] = label_map[old_label]

        _save_sidecar()
        _redraw_all()
        _export({
            "fmt": "csv",
            "raw": False,
            "summary": True,
            "scope": "all",
            "zone_combined": False,
            "bni_summary": False,
            "stats_design": getattr(config, "stats_design", "factorial"),
            "plot_order": getattr(config, "plot_order", {}),
        })
        status_txt.set_text("Labels updated; ROI summary and statistical reports were rewritten.")
        fig.canvas.draw_idle()

    def _sidecar_path(name: str) -> Path:
        """Return the path for a sample's ROI sidecar JSON file."""
        return config.output_dir / f"{name}_rois.json"

    def _save_sidecar():
        """Serialise current ROIs, settings, and notes to a JSON sidecar file.

        Masks are stored as lists of (row, col) pixel coordinates so the file
        is human-readable and portable across image sizes.
        """
        _flush_reapply()
        import json, datetime
        name = sdata.get("name", "")
        if not name:
            return

        def _mask_to_coords(mask: np.ndarray) -> list:
            rows, cols = np.where(mask)
            return [int(r) for r in rows], [int(c) for c in cols]

        rois_out = []
        for roi in state.get("rois", []):
            rows, cols = _mask_to_coords(roi["mask"])
            rois_out.append({
                "id":     roi["id"],
                "zone":   roi["zone"],
                "roi_name": roi.get("roi_name", roi["zone"]),
                "line_name": roi.get("line_name", roi.get("genotype", "")),
                "treatment": roi.get("treatment", ""),
                "sample_id": roi.get("sample_id", roi.get("plant", "")),
                "image_id": roi.get("image_id", ""),
                "root_area": roi.get("root_area", ""),
                "colour": roi["colour"],
                "rows":   rows,
                "cols":   cols,
                "n_pixels": int(len(rows)),
            })

        water_out = None
        if state.get("water_mask") is not None:
            rows, cols = _mask_to_coords(state["water_mask"])
            water_out = {"rows": rows, "cols": cols}
        unverified_water_out = None
        if state.get("unverified_water_mask") is not None:
            rows, cols = _mask_to_coords(state["unverified_water_mask"])
            unverified_water_out = {"rows": rows, "cols": cols}

        data = {
            "version":        _VERSION,
            "sample_name":    name,
            "timestamp":      datetime.datetime.now().isoformat(),
            "img_h":          sdata.get("img_h", 0),
            "img_w":          sdata.get("img_w", 0),
            "outlier_method": state.get("outlier_method", "IQR"),
            "outlier_params": state.get("outlier_params", {}),
            "vmin":           state.get("vmin", 0.0),
            "vmax":           state.get("vmax", 1.0),
            "shift_vmin":     state.get("shift_vmin", state.get("vmin", 0.0)),
            "shift_vmax":     state.get("shift_vmax", state.get("vmax", 1.0)),
            "width_vmin":     state.get("width_vmin"),
            "width_vmax":     state.get("width_vmax"),
            "intensity_vmin": state.get("intensity_vmin"),
            "intensity_vmax": state.get("intensity_vmax"),
            "flip_lr":        config.flip_lr,
            "matrix_rotation_k": int(getattr(config, "rotate_k", 1)) % 4,
            "align_pairs":    sdata.get("align_pairs_applied", []),
            "outlier_scope":  _outlier_scope(),
            "spectral_qc_mode": sdata.get("qc_mode", "csv_unverified"),
            "spectral_qc_policy": sdata.get("qc_policy", {}),
            "spectral_qc_records": sdata.get("qc_records", {}),
            "spectral_qc_source_csv": Path(sdata.get("csv_path", "")).name,
            "spectral_qc_source_shape": list(sdata.get("csv_shape", ())),
            "spectral_qc_h5": Path(sdata.get("h5_path", "")).name,
            "spectral_qc_source_signature": sdata.get("qc_source_signature"),
            "normalize_shift": config.normalize_shift,
            "shift_normalization_mode": getattr(config, "shift_normalization_mode", "water" if config.normalize_shift else "none"),
            "width_normalization_mode": getattr(config, "width_normalization_mode", "none"),
            "primary_stat":    config.primary_stat,
            "notes":          state.get("notes", ""),
            "current_zone":    state.get("current_zone", ""),
            "current_genotype": state.get("current_genotype", ""),
            "current_treatment": state.get("current_treatment", ""),
            "current_plant":     state.get("current_plant", ""),
            "current_image_id":  state.get("current_image_id", ""),
            "current_root_area":  state.get("current_root_area", ""),
            "water_mask":     water_out,
            "water_label":    state.get("water_label", ""),
            "unverified_water_mask": unverified_water_out,
            "rois":           rois_out,
        }
        config.output_dir.mkdir(parents=True, exist_ok=True)
        p = _sidecar_path(name)
        with open(p, "w") as f:
            import json
            json.dump(data, f, indent=2)
        print(f"[SIDECAR] Saved → {p.name}")

    def _load_sidecar(name: str) -> bool:
        """Load ROIs from a sidecar JSON file if one exists.

        Returns True if ROIs were loaded, False otherwise.
        Offers the user a choice via messagebox before overwriting the current state.
        """
        import json
        p = _sidecar_path(name)
        if not p.exists():
            return False
        if not _HAS_TK and not _batch_flag.get("on"):
            return False
        try:
            with open(p) as f:
                data = json.load(f)
        except Exception as exc:
            print(f"[SIDECAR] Could not read {p.name}: {exc}")
            return False

        saved_n = len(data.get("rois", []))
        ts = data.get("timestamp", "unknown")[:19].replace("T", " ")
        if _batch_flag.get("on"):
            answer = True
        else:
            _lr = tk.Tk(); _lr.withdraw()
            answer = messagebox.askyesno(
                "Reload Previous Session?",
                f"Found saved ROIs for '{name}':\n"
                f"  {saved_n} ROI(s) from {ts}\n\n"
                "Reload this session instead of starting fresh?\n"
                "(Clicking No will start with a blank canvas.)",
                parent=_lr)
            try:
                _lr.destroy()
            except Exception:
                pass

        if not answer:
            return False

        if (data.get("spectral_qc_source_csv") == Path(sdata.get("csv_path", "")).name
                and data.get("spectral_qc_source_shape") == list(sdata.get("csv_shape", ()))
                and data.get("spectral_qc_h5") == Path(sdata.get("h5_path", "")).name
                and data.get("spectral_qc_source_signature")
                    == _qc_source_signature()):
            sdata["qc_records"] = data.get("spectral_qc_records", {})
            sdata["qc_policy"] = {**SPECTRAL_QC_DEFAULTS,
                                   **data.get("spectral_qc_policy", {})}
            sdata["qc_mode"] = data.get("spectral_qc_mode", "csv_unverified")
            sdata["qc_source_signature"] = data["spectral_qc_source_signature"]
        elif data.get("spectral_qc_records"):
            print("[QC] Saved pixel decisions were not restored: source files changed.")

        # Reconstruct masks from coordinate lists
        H = sdata.get("img_h", 0)
        W = sdata.get("img_w", 0)
        if H == 0 or W == 0:
            return False

        _pairs = data.get("align_pairs") or []
        if len(_pairs) >= 3 and sdata.get("source_ids_raw") is not None:
            sdata["align_pairs_applied"] = _pairs
            sdata["source_id_map"] = build_source_id_map(
                sdata["source_ids_raw"], sdata["bf_arr"].shape, config.flip_lr, _pairs)
            _apply_outlier()
            print(f"[SIDECAR] Re-applied affine warp from {len(_pairs)} saved landmark pairs")

        loaded_rois = []
        max_id = 0
        for r in data.get("rois", []):
            mask = np.zeros((H, W), dtype=bool)
            rows = r.get("rows", [])
            cols = r.get("cols", [])
            if rows and cols:
                mask[rows, cols] = True
            mask = _canonical_roi_mask(mask, state.get("M_use"))
            mask = _collapse_roi_mask(mask)
            roi_id = int(r.get("id", max_id + 1))
            max_id = max(max_id, roi_id)
            loaded_rois.append({
                "id":     roi_id,
                "zone":   r.get("zone", "unlabelled"),
                "roi_name": r.get("roi_name", r.get("zone", "unlabelled")),
                "line_name": r.get("line_name", r.get("genotype", "")),
                "treatment": r.get("treatment", ""),
                "sample_id": r.get("sample_id", r.get("plant", "")),
                "image_id": r.get("image_id", ""),
                "root_area": r.get("root_area", ""),
                "colour": r.get("colour", COLOUR_CYCLE[(roi_id - 1) % len(COLOUR_CYCLE)]),
                "mask":   mask,
            })

        state["rois"]   = loaded_rois
        state["roi_id"] = max_id

        def _restore_water_coords(saved):
            mask = np.zeros((H, W), dtype=bool)
            rows, cols = saved.get("rows", []), saved.get("cols", [])
            if rows and cols:
                mask[rows, cols] = True
            mask = _canonical_roi_mask(mask, state.get("M_use"))
            return _collapse_roi_mask(mask)

        water_data = data.get("water_mask")
        saved_water_label = _explicit_water_roi_label(data.get("water_label"))
        if water_data is not None:
            if saved_water_label:
                state["water_mask"] = _restore_water_coords(water_data)
                state["water_label"] = saved_water_label
            else:
                state["unverified_water_mask"] = _restore_water_coords(water_data)
                print("[SIDECAR] Old Water ROI has no water/buffer label; "
                      "excluded from reference calculations. Redraw it with an explicit label.")
        elif data.get("unverified_water_mask") is not None:
            state["unverified_water_mask"] = _restore_water_coords(
                data["unverified_water_mask"])

        state["notes"] = data.get("notes", "")
        state["current_zone"] = data.get("current_zone", "")
        if not state["current_zone"]:
            loaded_labels = {
                str(roi.get("roi_name", roi.get("zone", ""))).strip()
                for roi in loaded_rois
            }
            loaded_labels = {x for x in loaded_labels if x}
            if len(loaded_labels) == 1:
                state["current_zone"] = next(iter(loaded_labels))
        state["current_genotype"] = data.get("current_genotype", "")
        state["current_treatment"] = data.get("current_treatment", "")
        state["current_plant"] = data.get("current_plant", "")
        state["current_image_id"] = data.get("current_image_id", "")
        state["current_root_area"] = data.get("current_root_area", "")
        for tb, key in (
            (tb_zone, "current_zone"),
            (tb_genotype, "current_genotype"),
            (tb_treatment, "current_treatment"),
            (tb_plant, "current_plant"),
            (tb_image_id, "current_image_id"),
            (tb_root_area, "current_root_area"),
            (notes_tb, "notes"),
        ):
            try:
                tb.set_val(state.get(key, ""))
            except Exception:
                pass

        # Restore vmin/vmax from sidecar
        state["shift_vmin"] = data.get("shift_vmin", data.get("vmin", state["vmin"]))
        state["shift_vmax"] = data.get("shift_vmax", data.get("vmax", state["vmax"]))
        state["width_vmin"] = data.get("width_vmin", state.get("width_vmin"))
        state["width_vmax"] = data.get("width_vmax", state.get("width_vmax"))
        state["intensity_vmin"] = data.get("intensity_vmin", state.get("intensity_vmin"))
        state["intensity_vmax"] = data.get("intensity_vmax", state.get("intensity_vmax"))
        src = _current_scale_source()
        state["vmin"] = state.get(f"{src}_vmin", state["vmin"])
        state["vmax"] = state.get(f"{src}_vmax", state["vmax"])
        _im_fc.set_clim(state["vmin"], state["vmax"])
        _refresh_scale_controls()

        print(f"[SIDECAR] Loaded {len(loaded_rois)} ROI(s) from {p.name}")
        return True

    # ── sample loading ────────────────────────────────────────────────────────

    def load_sample(idx):
        _cancel_reapply()
        _invalidate_preview()
        s      = config.samples[idx]
        if not s.get("h5_path"):
            s["h5_path"] = matching_h5_for_shift(Path(s["csv_path"]))
        print(f"\n[SUITE] Sample {idx+1}/{len(config.samples)}: {s['name']}")
        bf_arr = np.array(Image.open(s["bf_img"]).convert("RGB"))
        M_raw = load_numeric_matrix(s["csv_path"], skiprows=2)[0]
        M_source_csv = M_raw.copy()
        csv_shape = M_raw.shape
        # Rotate by k x 90 degrees CCW to match the bright-field orientation
        # (launcher option / --rotate; k=1 matches the vendor export used in development).
        _rk = int(getattr(config, "rotate_k", 1)) % 4
        M_raw    = np.rot90(M_raw, k=_rk)
        M_width_raw = None
        M_width_clean = None
        width_oi = {}
        M_intensity_raw = None
        M_intensity_clean = None
        intensity_oi = {}
        if s.get("width_csv_path"):
            M_width_raw = load_numeric_matrix(s["width_csv_path"], skiprows=2)[0]
            M_width_source_csv = M_width_raw.copy()
            M_width_raw = np.rot90(M_width_raw, k=_rk)
        else:
            M_width_source_csv = None
        if s.get("intensity_csv_path"):
            M_intensity_raw, _ = load_numeric_matrix(s["intensity_csv_path"])
            M_intensity_raw = np.rot90(M_intensity_raw, k=_rk)
        M1       = np.fliplr(M_raw) if config.flip_lr else M_raw
        M_use, align_info = align_matrix_to_image(M1, bf_arr.shape)
        display_source_shape = (M1.T.shape if align_info.get("transposed") else M1.shape)
        M_clean, oi = remove_outliers_iqr(M_use, factor=3.0)
        M_width_use = None
        M_intensity_use = None
        if M_width_raw is not None:
            W1 = np.fliplr(M_width_raw) if config.flip_lr else M_width_raw
            M_width_use, _ = align_matrix_to_image(W1, bf_arr.shape)
            M_width_clean, width_oi = remove_outliers_iqr(M_width_use, factor=3.0)
        if M_intensity_raw is not None:
            I1 = np.fliplr(M_intensity_raw) if config.flip_lr else M_intensity_raw
            M_intensity_use, _ = align_matrix_to_image(I1, bf_arr.shape)
            M_intensity_clean, intensity_oi = remove_outliers_iqr(M_intensity_use, factor=3.0)

        sdata.update({
            "name":  s["name"],
            "M_raw": M_raw,
            "M_source_csv": M_source_csv,
            "M_width_raw": M_width_raw,
            "M_width_source_csv": M_width_source_csv,
            "M_intensity_raw": M_intensity_raw,
            "M_display_source_shape": display_source_shape,
            "z_slice": s.get("z_slice"),
            "z_layer": s.get("z_layer", ""),
            "bf_path": str(s["bf_img"]),
            "bf_is_shift_png": s["bf_img"].stem == s["csv_path"].stem,
            "h5_path": str(s["h5_path"]) if s.get("h5_path") else "",
            "csv_path": str(s["csv_path"]),
            "qc_records": {},
            "qc_policy": {**SPECTRAL_QC_DEFAULTS,
                          "include_review_descriptive": False},
            "qc_mode": config.spectral_qc_mode,
            "measurement_source": "bmicro_csv",
            "qc_source_signature": None,
            "bf_arr": bf_arr,
            "img_h": bf_arr.shape[0],
            "img_w": bf_arr.shape[1],
        })
        sdata["csv_shape"] = csv_shape
        sdata["source_ids_raw"] = np.rot90(
            np.arange(int(np.prod(csv_shape)), dtype=float).reshape(csv_shape), k=_rk)
        sdata["align_pairs_applied"] = []
        sdata["source_id_map"] = build_source_id_map(
            sdata["source_ids_raw"], bf_arr.shape, config.flip_lr)

        flat  = M_clean[~np.isnan(M_clean)]
        vmin2 = float(np.percentile(flat, 2))  if flat.size else 0.0
        vmax2 = float(np.percentile(flat, 98)) if flat.size else 1.0

        for _art in state.get("align_markers", []):
            try:
                _art.remove()
            except Exception:
                pass
        if _scale_locked.get("shift", False) and _locked_scale_values["shift"][0] is not None:
            _locked_vmin, _locked_vmax = _locked_scale_values["shift"]
        else:
            _locked_vmin, _locked_vmax = vmin2, vmax2
        state.clear()
        state.update(_fresh_state(M_clean, _locked_vmin, _locked_vmax))
        state["shift_vmin"] = _locked_vmin
        state["shift_vmax"] = _locked_vmax
        wvmin2, wvmax2 = _auto_display_range(M_width_clean, 0.0, 1.0) if M_width_clean is not None else (None, None)
        if _scale_locked.get("width", False) and _locked_scale_values["width"][0] is not None:
            wvmin2, wvmax2 = _locked_scale_values["width"]
        state["width_vmin"] = wvmin2
        state["width_vmax"] = wvmax2
        ivmin2, ivmax2 = _auto_display_range(M_intensity_clean, 0.0, 1.0) if M_intensity_clean is not None else (None, None)
        if _scale_locked.get("intensity", False) and _locked_scale_values["intensity"][0] is not None:
            ivmin2, ivmax2 = _locked_scale_values["intensity"]
        state["intensity_vmin"] = ivmin2
        state["intensity_vmax"] = ivmax2
        state["M_display_source_shape"] = display_source_shape
        state["outlier_info"] = oi
        state["M_width_use"] = M_width_clean
        state["M_intensity_use"] = M_intensity_clean
        state["M_all_use"] = M_use
        state["M_width_all_use"] = M_width_use
        state["M_intensity_all_use"] = M_intensity_use
        state["width_outlier_info"] = width_oi
        state["intensity_outlier_info"] = intensity_oi

        # keep the outlier method chosen in the GUI across samples
        state["outlier_method"] = _outlier_choice["method"]
        state["outlier_params"] = dict(_outlier_choice["params"])
        _apply_outlier()
        oi = state.get("outlier_info", oi)
        loaded_sidecar = _load_sidecar(s["name"])
        linked_from_z = False
        if not loaded_sidecar:
            linked_from_z = _apply_z_template(s)

        radio_mode.set_active(0)
        radio_draw_target.set_active(0)
        if not loaded_sidecar and not linked_from_z:
            tb_zone.set_val("")
            for tb in (tb_genotype, tb_treatment, tb_plant, tb_root_area, tb_image_id, notes_tb):
                try:
                    tb.set_val("")
                except Exception:
                    pass
        elif linked_from_z:
            for tb, key in (
                (tb_zone, "current_zone"),
                (tb_genotype, "current_genotype"),
                (tb_treatment, "current_treatment"),
                (tb_plant, "current_plant"),
                (tb_image_id, "current_image_id"),
                (tb_root_area, "current_root_area"),
                (notes_tb, "notes"),
            ):
                try:
                    tb.set_val(state.get(key, ""))
                except Exception:
                    pass
            status_txt.set_text("Linked Z ROIs applied from the previous slice.")
        s_radius.set_val(0)
        s_expand.set_val(0)
        for _lb in (line_brush_fc, line_brush_bf):
            _lb.set_data([], [])
        for _lp in (line_poly_fc, line_poly_bf):
            _lp.set_data([], [])

        _clear_cs("bf"); _clear_cs("fc")
        _set_image(_im_bf, ax, bf_arr)
        _set_fc_image(_current_map())
        _update_qc_overlay()
        _im_fc.set_clim(state["vmin"], state["vmax"])
        cbar.set_label(_current_map_label(), color=_TXT_DIM, fontsize=7)
        ax.set_axis_off(); ax_fc.set_axis_off()
        _update_draw_target_title()
        _refresh_scale_controls()
        outlier_pct.set_text(f"removed: {oi.get('pct_removed', 0):.2f}%")

        n_total = len(config.samples)
        width_note = " + width" if M_width_clean is not None else ""
        intensity_note = " + intensity" if M_intensity_clean is not None else ""
        h5_note = " | H5 linked" if s.get("h5_path") else " | H5 not found"
        z_note = f" | {s.get('z_layer')}" if s.get("z_layer") else ""
        title_txt.set_text(
            f"Sample {idx+1} of {n_total}:  {s['name']}{z_note}{width_note}{intensity_note}{h5_note}  "
            "  (close window when done)")
        _enter_analysis_phase()
        _refresh_water_button()
        _redraw_all()
        if state.get("unverified_water_mask") is not None:
            status_txt.set_text(
                "Saved Water ROI had no water/buffer label; it is excluded. "
                "Label and redraw a reference only if a real water/buffer region exists.")
            fig.canvas.draw_idle()
        elif linked_from_z:
            status_txt.set_text("Linked Z ROIs applied from the previous slice.")
            fig.canvas.draw_idle()

    def _align_apply(_e=None):
        """Apply affine warp to align Brillouin data to BF coordinates.

        Only relevant when drawing on BF.  If the user is drawing on the
        Brillouin map, warping that image would distort their drawing surface,
        so we skip the warp and just use standard resize-only alignment.
        """
        pairs = state.get("align_pairs", [])
        if len(pairs) < 3:
            status_txt.set_text(
                f"Need ≥3 pairs (have {len(pairs)}).  "
                "Click more landmarks.")
            fig.canvas.draw_idle()
            return
        draw_target = state.get("draw_target", "brillo")
        if draw_target == "brillo":
            # Drawing on Brillouin map: warp would distort the drawing surface.
            # Use resize-only alignment and note this to the user.
            print("[ALIGN] Draw target is Brillouin map — skipping warp "
                  "to preserve drawing surface.  Switch to 'Draw on Brightfield' "
                  "to use affine warp alignment.")
            status_txt.set_text(
                "Warp skipped: drawing on Brillouin map.  "
                "Switch to 'Draw on Brightfield' to use warp alignment.")
            _clear_align_markers()
            _enter_analysis_phase()
            return
        print(f"[ALIGN] Affine warp from {len(pairs)} pairs …")
        M_warped = warp_matrix_to_bf(
            pairs, sdata["bf_arr"].shape, sdata["M_raw"], config.flip_lr)
        sdata["align_pairs_applied"] = [[[float(v) for v in p[0]], [float(v) for v in p[1]]]
                                        for p in pairs]
        sdata["source_id_map"] = build_source_id_map(
            sdata["source_ids_raw"], sdata["bf_arr"].shape, config.flip_lr, pairs)
        _ofn = _METHOD_FN[state.get("outlier_method", "IQR")]
        _oparams = state.get("outlier_params", {})
        M_clean, oi = _ofn(M_warped, **_oparams)
        W_warped = None
        M_width_clean = None
        I_warped = None
        M_intensity_clean = None
        if sdata.get("M_width_raw") is not None:
            W_warped = warp_matrix_to_bf(
                pairs, sdata["bf_arr"].shape, sdata["M_width_raw"], config.flip_lr)
            M_width_clean, _ = _ofn(W_warped, **_oparams)
        if sdata.get("M_intensity_raw") is not None:
            I_warped = warp_matrix_to_bf(
                pairs, sdata["bf_arr"].shape, sdata["M_intensity_raw"], config.flip_lr)
            M_intensity_clean, _ = _ofn(I_warped, **_oparams)
        flat  = M_clean[~np.isnan(M_clean)]
        vmin2 = float(np.percentile(flat, 2))  if flat.size else 0.0
        vmax2 = float(np.percentile(flat, 98)) if flat.size else 1.0
        state["M_use"]        = M_clean
        state["M_width_use"]  = M_width_clean
        state["M_intensity_use"] = M_intensity_clean
        state["M_all_use"]    = M_warped
        state["M_width_all_use"] = W_warped
        state["M_intensity_all_use"] = I_warped
        state["M_display_source_shape"] = M_clean.shape
        sdata["M_display_source_shape"] = M_clean.shape
        state["outlier_info"] = oi
        if _scale_locked.get("shift", False) and _locked_scale_values["shift"][0] is not None:
            vmin2, vmax2 = _locked_scale_values["shift"]
        state["shift_vmin"] = vmin2
        state["shift_vmax"] = vmax2
        state["vmin"] = vmin2
        state["vmax"] = vmax2
        wvmin2, wvmax2 = _auto_display_range(M_width_clean, 0.0, 1.0) if M_width_clean is not None else (None, None)
        if _scale_locked.get("width", False) and _locked_scale_values["width"][0] is not None:
            wvmin2, wvmax2 = _locked_scale_values["width"]
        state["width_vmin"] = wvmin2
        state["width_vmax"] = wvmax2
        ivmin2, ivmax2 = _auto_display_range(M_intensity_clean, 0.0, 1.0) if M_intensity_clean is not None else (None, None)
        if _scale_locked.get("intensity", False) and _locked_scale_values["intensity"][0] is not None:
            ivmin2, ivmax2 = _locked_scale_values["intensity"]
        state["intensity_vmin"] = ivmin2
        state["intensity_vmax"] = ivmax2
        _clear_align_markers()
        _enter_analysis_phase()

    def _align_skip(_e=None):
        print("[ALIGN] Skipping alignment (resize-only).")
        _clear_align_markers()
        _enter_analysis_phase()

    def _align_reset(_e=None):
        _clear_align_markers()
        state["align_pairs"] = []
        state["align_next"]  = "bf"
        if _align_pair_count_var[0] is not None:
            _align_pair_count_var[0].set("Pairs recorded: 0  (need ≥ 3)")
        status_txt.set_text(
            "ALIGNMENT reset.  Click a landmark on the BF image (left).")
        fig.canvas.draw_idle()

    def _clear_align_markers():
        for art in state.get("align_markers", []):
            try:
                art.remove()
            except Exception:
                pass
        state["align_markers"] = []
        fig.canvas.draw_idle()

    # Use button_press_event for the "Improve Alignment" button so it fires on
    # the first click even if the figure window was not yet focused.
    def _on_al_here_press(event):
        if (event.button == 1
                and ax_al_here.get_visible()
                and event.inaxes is ax_al_here):
            _enter_align_phase()
    fig.canvas.mpl_connect("button_press_event", _on_al_here_press)

    # ── navigation ───────────────────────────────────────────────────────────

    def _go_previous(_e=None):
        if state.get("phase") == "analysis" and state.get("rois"):
            _save_sidecar()
        prev = sample_idx[0] - 1
        if prev < 0:
            status_txt.set_text("Already at the first sample.")
            fig.canvas.draw_idle()
            return
        sample_idx[0] = prev
        load_sample(prev)

    def _advance(do_export=True):
        if do_export and state.get("phase") == "analysis":
            opts = _show_export_dialog()
            if opts is None:
                return          # user cancelled
            if not _export(opts):
                return
        elif state.get("phase") == "analysis" and state.get("rois"):
            _save_sidecar()
        _capture_z_template()
        nxt = sample_idx[0] + 1
        if nxt >= len(config.samples):
            print("\n[SUITE] All samples done — closing window.")
            plt.close(fig)
            return
        sample_idx[0] = nxt
        load_sample(nxt)

    btn_apply.on_clicked(apply_roi)
    btn_undo.on_clicked(undo)
    btn_clear.on_clicked(clear_all)
    btn_next.on_clicked(lambda _e: _advance(do_export=True))
    btn_skip.on_clicked(lambda _e: _advance(do_export=False))
    btn_prev_sample.on_clicked(_go_previous)
    btn_update_labels.on_clicked(_apply_metadata_to_existing_rois)
    btn_fig.on_clicked(_export_pub_figure)
    btn_stats.on_clicked(_export_stats_report)
    btn_zlink.on_clicked(_toggle_zlink)

    radio_mode.on_clicked(lambda lbl: state.update({"mode": lbl}))
    def _on_roi_label_change(text):
        def snapshot():
            button = () if btn_water is None else (
                btn_water.label.get_text(), btn_water.label.get_color(),
                btn_water.ax.get_facecolor(), btn_water.color)
            return button, status_txt.get_text()
        before = snapshot()
        state["current_zone"] = text
        if (state.get("water_roi_mode") and
                not _explicit_water_roi_label(text)):
            state["water_roi_mode"] = False
            _cancel_active_roi_drawing()
            status_txt.set_text("Water ROI mode cancelled: label must be water or buffer.")
        _refresh_water_button()
        if snapshot() != before:
            fig.canvas.draw_idle()

    tb_zone.on_text_change(_on_roi_label_change)
    tb_genotype.on_text_change(lambda t: state.update({"current_genotype": t}))
    tb_treatment.on_text_change(lambda t: state.update({"current_treatment": t}))
    tb_plant.on_text_change(lambda t: state.update({"current_plant": t}))
    tb_image_id.on_text_change(lambda t: state.update({"current_image_id": t}))
    tb_root_area.on_text_change(lambda t: state.update({"current_root_area": t}))
    notes_tb.on_text_change(lambda t: state.update({"notes": t}))
    s_radius.on_changed(lambda v: state.update({"brush_radius": int(v)}))
    s_expand.on_changed(lambda v: state.update({"expand_px": int(v)}))

    # ── mouse events ─────────────────────────────────────────────────────────

    def on_press(event):
        if event.button != 1:
            return
        if _toolbar_nav_active():
            _cancel_active_roi_drawing()
            return   # in navigate/zoom mode: let matplotlib toolbar handle pan/zoom
        H, W = sdata.get("img_h", 0), sdata.get("img_w", 0)
        if H == 0:
            return

        if spectrum_mode[0] and state.get("phase") == "analysis" and event.inaxes is ax_fc:
            pix = nearest_pixel(event.xdata, event.ydata, H, W)
            ids = sdata.get("source_id_map")
            if pix is None or ids is None:
                return
            x, y = pix
            source_id = int(ids[y, x])
            if source_id < 0:
                status_txt.set_text("This display pixel has no acquired source pixel.")
                fig.canvas.draw_idle()
                return
            csv_shape = tuple(sdata["csv_shape"])
            row, col = divmod(source_id, csv_shape[1])
            h5_text = sdata.get("h5_path", "")
            if not h5_text or not Path(h5_text).is_file():
                status_txt.set_text("No exact-title BMicro H5 found beside this CSV or in RawData.")
                fig.canvas.draw_idle()
                return
            repetition_match = re.search(
                r"_BMrep(\d+)_", config.samples[sample_idx[0]]["csv_path"].stem)
            repetition = repetition_match.group(1) if repetition_match else "0"
            try:
                key, raw_frame = read_bmicro_pixel(
                    Path(h5_text), csv_shape, row, col, sdata.get("z_slice"),
                    repetition=repetition)
                import h5py
                with h5py.File(h5_text, "r") as handle:
                    attrs = handle[f"Brillouin/{repetition}/payload"].attrs
                    nx = int(np.ravel(attrs["resolution-x"])[0])
                    ny = int(np.ravel(attrs["resolution-y"])[0])
                source_x, source_y, layout = bmicro_csv_indices(
                    csv_shape, (nx, ny), row, col)
            except (OSError, KeyError, ValueError, IndexError, RuntimeError) as exc:
                status_txt.set_text(f"Pixel inspection unavailable: {exc}")
                fig.canvas.draw_idle()
                return
            try:
                evaluated = inspect_bmicro_spectrum(
                    Path(h5_text), key, repetition=repetition,
                    policy=sdata["qc_policy"])
                spectrum_note = ""
            except (OSError, KeyError, ValueError, IndexError, RuntimeError) as exc:
                evaluated = None
                spectrum_note = str(exc)
            csv_shift = float(sdata["M_source_csv"][row, col])
            width_source = sdata.get("M_width_source_csv")
            csv_width = (float(width_source[row, col]) if width_source is not None
                         and width_source.shape == csv_shape else None)
            record = sdata.get("qc_records", {}).get(str(source_id))
            if (record is None or
                (evaluated is not None and
                 record.get("fit_source") != evaluated.get("fit_source"))):
                if evaluated is not None:
                    record = spectral_qc_from_evaluation(
                        evaluated, csv_shift, csv_width, sdata["qc_policy"],
                        mapping_inferred="inferred" in layout)
                else:
                    record = {"shift_auto_status": "unverified", "shift_status": "unverified",
                              "width_auto_status": "unverified" if csv_width is not None else "not_applicable",
                              "width_status": "unverified" if csv_width is not None else "not_applicable",
                              "shift_reasons": spectrum_note, "width_reasons": spectrum_note,
                              "hard_invalid": False}
                record.update({"source_id": source_id, "source_csv_row": row,
                               "source_csv_col": col, "h5_key": key,
                               "csv_shift_GHz": csv_shift, "csv_width_GHz": csv_width})
                sdata["qc_records"][str(source_id)] = record
                sdata["qc_source_signature"] = _qc_source_signature()
                _save_sidecar()
                _update_qc_overlay()
            pop, (a_cam, a_spec) = plt.subplots(1, 2, figsize=(11, 6.2))
            detector = (evaluated.get("detector_frame") if evaluated else None)
            if detector is None:
                detector = raw_frame
            a_cam.imshow(np.asarray(detector).T, origin="lower", cmap="gray", aspect="auto")
            a_cam.set_title("Raw detector frame")
            a_cam.set_xlabel("Camera pixel"); a_cam.set_ylabel("Camera pixel")
            if evaluated is None:
                import textwrap
                a_spec.text(0.5, 0.5, "\n".join(textwrap.wrap(spectrum_note, 52)),
                            ha="center", va="center", transform=a_spec.transAxes,
                            fontsize=9)
                a_spec.set_axis_off()
            else:
                a_spec.plot(evaluated["frequency_GHz"], evaluated["spectrum"],
                            color="tab:blue", lw=1, label="Measured")
                for fx, fy, label, color in evaluated["curves"]:
                    a_spec.plot(fx, fy, color=color, lw=1, label=label)
                handles, labels = a_spec.get_legend_handles_labels()
                if handles:
                    unique = dict(zip(labels, handles))
                    a_spec.legend(unique.values(), unique.keys(), fontsize=8)
                a_spec.set_xlabel("Calibrated frequency (GHz)")
                a_spec.set_ylabel("Spectral intensity (a.u.)")
                a_spec.set_title("Reconstructed diagnostic fit (not original BMicro export)"
                                 if evaluated.get("fit_source") == "raw_reconstruction"
                                 else "Saved BMicro Brillouin and Rayleigh spectrum")
            csv_values = []
            for label, matrix in (("CSV shift", sdata.get("M_source_csv")),
                                  ("CSV width", sdata.get("M_width_source_csv"))):
                if matrix is not None and row < matrix.shape[0] and col < matrix.shape[1]:
                    value = matrix[row, col]
                    if np.isfinite(value):
                        csv_values.append(f"{label} {value:.5g} GHz")
            fit_values = []
            mismatches = []
            if evaluated is not None:
                fit_label = ("Reconstructed" if evaluated.get("fit_source") == "raw_reconstruction"
                             else "Saved BMicro")
                fit_values = [f"{fit_label} {name} {value:.5g} GHz"
                              for name, value in evaluated["values_GHz"].items()]
                for name, matrix in (("shift", sdata.get("M_source_csv")),
                                     ("width", sdata.get("M_width_source_csv"))):
                    if matrix is not None and name in evaluated["values_GHz"]:
                        csv_value = matrix[row, col]
                        fit_value = evaluated["values_GHz"][name]
                        difference = fit_value - csv_value
                        if (np.isfinite(difference) and
                            abs(difference) > sdata["qc_policy"]["maximum_map_disagreement_GHz"]):
                            mismatches.append(f"{name} {difference:+.4g} GHz")
            title = (f"CSV ({row}, {col}) -> H5 x={source_x}, y={source_y}, "
                     f"key={key}, slice={sdata.get('z_slice')} [{layout}]\n"
                     + " | ".join(csv_values))
            if fit_values:
                title += "\n" + " | ".join(fit_values)
            if evaluated is not None and evaluated.get("fit_source") == "raw_reconstruction":
                orientation = ("none", "90 CW", "180", "90 CCW")[
                    evaluated["reconstruction_rotation_quarters"]]
                temperature = evaluated["reconstruction_calibration_temperature_C"]
                temperature_label = (f"{temperature} C" if isinstance(temperature, (int, float))
                                     else str(temperature))
                title += ("\nNEW raw-H5 fit: " + evaluated["reconstruction_setup"] +
                          f" | {orientation} | calibration {temperature_label}" +
                          " | Brillouin " + evaluated["reconstruction_brillouin_windows_GHz"] +
                          " GHz | Rayleigh " + evaluated["reconstruction_rayleigh_windows_GHz"] + " GHz")
            pop.suptitle(title, fontsize=9)
            if mismatches or "inferred" in layout:
                raw_reconstruction = bool(evaluated and
                                          evaluated.get("fit_source") == "raw_reconstruction")
                note = (("Advisory: CSV vs new fit " if raw_reconstruction else
                         "CSV vs saved BMicro fit ") + ", ".join(mismatches) +
                        ("; not an exact original-fit check." if raw_reconstruction else
                         "; verify file and pixel identity.")
                        if mismatches else
                        "Transposed CSV orientation is inferred, not verified; check pixel identity.")
                pop.text(0.5, 0.325, note, ha="center",
                         color="darkorange" if raw_reconstruction else "darkred", fontsize=8)

            qc_status = pop.text(0.03, 0.285, "", fontsize=8, va="top")

            def _show_pixel_qc():
                metric = metric_radio.value_selected.lower()
                current = sdata["qc_records"][str(source_id)]
                reason = current.get(f"{metric}_reasons", "") or "No automatic flags"
                eligibility = spectral_qc_effective_status(
                    current, metric, sdata.get("qc_policy", SPECTRAL_QC_DEFAULTS))
                provenance = ("; raw-fit CSV provenance unverified"
                              if current.get("fit_source") == "raw_reconstruction" and
                              not sdata["qc_policy"].get("raw_csv_provenance_confirmed") else "")
                qc_status.set_text(
                    f"{metric.title()} fit QC: {current.get(f'{metric}_status', 'unverified')} "
                    f"(automatic: {current.get(f'{metric}_auto_status', 'unverified')})\n"
                    f"Descriptive QC: {eligibility}{provenance}\n"
                    f"Reasons: {reason[:135]}\n"
                    f"Source: {current.get('fit_provenance_note', 'unverified')[:100]}")
                pop.canvas.draw_idle()

            metric_ax = pop.add_axes([0.03, 0.055, 0.17, 0.16])
            metric_radio = RadioButtons(metric_ax, ("shift", "width"))
            metric_radio.on_clicked(lambda _: _show_pixel_qc())
            reason_ax = pop.add_axes([0.34, 0.19, 0.61, 0.055])
            reason_box = TextBox(reason_ax, "Note (optional)  ")
            decision_feedback = pop.text(0.34, 0.155, "", fontsize=8, va="bottom")

            def _record_pixel_decision(decision):
                metric = metric_radio.value_selected.lower()
                try:
                    if decision == "accepted" and not sdata["qc_policy"].get("confirmed"):
                        raise ValueError("Save QC settings before accepting a fitted peak.")
                    updated = manual_spectral_qc_decision(
                        sdata["qc_records"][str(source_id)], metric,
                        decision, reason_box.text)
                except ValueError as exc:
                    decision_feedback.set_text(f"Not saved: {exc}")
                    decision_feedback.set_color("#a62020")
                    status_txt.set_text(f"QC decision not saved: {exc}")
                    pop.canvas.draw_idle()
                    fig.canvas.draw_idle()
                    return
                sdata["qc_records"][str(source_id)] = updated
                sdata["qc_mode"] = "require"
                config.spectral_qc_mode = "require"
                _save_sidecar()
                _redraw_all()
                _show_pixel_qc()
                decision_feedback.set_text(
                    f"Saved {metric}: {decision}. The other parameter is unchanged.")
                decision_feedback.set_color("#176b32")
                status_txt.set_text(f"Saved {metric} QC for source pixel {source_id}: {decision}.")
                pop.canvas.draw_idle()
                fig.canvas.draw_idle()

            decision_buttons = []
            for decision, x0, colour in (("accepted", 0.34, "#d9edda"),
                                          ("review", 0.55, "#fff2cf"),
                                          ("rejected", 0.76, "#f8d9d9")):
                button_ax = pop.add_axes([x0, 0.065, 0.18, 0.075])
                button = Button(button_ax, decision.title(), color=colour)
                button.on_clicked(lambda _event, value=decision: _record_pixel_decision(value))
                decision_buttons.append(button)
            pop._qc_widgets = (metric_radio, reason_box, decision_buttons)
            _show_pixel_qc()
            pop.tight_layout(rect=(0, 0.35, 1, 0.82))
            pop.show()
            return

        # ── alignment phase ──────────────────────────────────────────────────
        if state.get("phase") == "align":
            nx = state.get("align_next", "bf")
            if nx == "bf" and event.inaxes is ax:
                pix = nearest_pixel(event.xdata, event.ydata, H, W)
                if pix is None:
                    return
                xi, yi = pix
                n    = len(state["align_pairs"]) + 1
                art, = ax.plot([xi], [yi], marker="o", markersize=8,
                               color="#ffcc00", zorder=8)
                txt  = ax.text(xi + 3, yi - 3, str(n), color="#ffcc00",
                               fontsize=8, fontweight="bold")
                state["align_markers"].extend([art, txt])
                state["_align_bf_tmp"] = (xi, yi)
                state["align_next"]    = "brillo"
                status_txt.set_text(
                    f"Pair {n}: BF point set.  "
                    "Now click the SAME point on the heatmap (right).")
                fig.canvas.draw_idle()

            elif nx == "brillo" and event.inaxes is ax_fc:
                pix = nearest_pixel(event.xdata, event.ydata, H, W)
                if pix is None:
                    return
                xi, yi = pix
                bf_pt  = state.pop("_align_bf_tmp", None)
                if bf_pt is None:
                    return
                n    = len(state["align_pairs"]) + 1
                art, = ax_fc.plot([xi], [yi], marker="o", markersize=8,
                                  color="#ffcc00", zorder=8)
                txt  = ax_fc.text(xi + 3, yi - 3, str(n), color="#ffcc00",
                                  fontsize=8, fontweight="bold")
                state["align_markers"].extend([art, txt])
                state["align_pairs"].append((bf_pt, (xi, yi)))
                state["align_next"] = "bf"
                np_ = len(state["align_pairs"])
                msg = (f"{np_} pair(s) recorded — ready.  Add more or Apply Warp."
                       if np_ >= 3
                       else f"{np_} pair(s) recorded.  {3 - np_} more needed.")
                if _align_pair_count_var[0] is not None:
                    _align_pair_count_var[0].set(f"Pairs recorded: {np_}" +
                        ("  ✓ ready" if np_ >= 3 else f"  (need {3 - np_} more)"))
                status_txt.set_text(msg)
                fig.canvas.draw_idle()
            return

        # ── analysis phase — draw on whichever image the user selected ──────
        draw_target = state.get("draw_target", "brillo")
        active_draw_ax = ax if draw_target == "bf" else ax_fc
        if event.inaxes is not active_draw_ax:
            return

        mode = state.get("mode", "Brush")
        is_w = state.get("water_roi_mode", False)

        if mode == "Brush":
            state["drawing"] = True
            state["verts"]   = [(event.xdata, event.ydata)]
            _active_lines()[0].set_data([event.xdata], [event.ydata])

        elif mode == "Pick" and not is_w:
            pix = nearest_pixel(event.xdata, event.ydata, H, W)
            if pix is None:
                return
            xi, yi = pix
            if state.get("delete_mode"):
                _remove_nearest_pick(xi, yi)
                return
            if state["pick_mask"] is None:
                state["pick_mask"] = np.zeros((H, W), dtype=bool)
            r = int(state.get("brush_radius", 0))
            stamp_disk(state["pick_mask"], xi, yi, r)
            art, = active_draw_ax.plot([xi], [yi], marker="o", markersize=6, color="red")
            state["pick_artists"].append(art)
            state["pick_points"].append([xi, yi, r, art])
            n_picked = int(np.asarray(state["pick_mask"], dtype=bool).sum())
            status_txt.set_text(
                f"Pick ROI: {n_picked} pixel(s) selected. Press Apply ROI or Enter to save.")
            fig.canvas.draw_idle()

        elif mode in ("Ellipse", "Ellipse Ring"):
            if state["ellipse_start"] is None:
                state["ellipse_start"]    = (float(event.xdata),
                                              float(event.ydata))
                state["_ellipse_pending"] = None
                _rm_ellipse_previews()
            else:
                x1, y1 = state["ellipse_start"]
                x2, y2 = float(event.xdata), float(event.ydata)
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                rx, ry = abs(x2 - x1) / 2, abs(y2 - y1) / 2
                state["_ellipse_pending"] = (cx, cy, rx, ry)
                state["ellipse_start"]    = None
                _rm_ellipse_previews()
                apply_roi()

        else:  # Polygon
            state["verts"].append((float(event.xdata), float(event.ydata)))
            xs, ys = zip(*state["verts"])
            _active_lines()[1].set_data(xs, ys)
            _fast_refresh()

    def _remove_nearest_pick(xi, yi):
        pts = state.get("pick_points", [])
        if not pts:
            return
        j = min(range(len(pts)),
                key=lambda k: (pts[k][0] - xi) ** 2 + (pts[k][1] - yi) ** 2)
        _, _, _, art = pts.pop(j)
        try:
            art.remove()
        except Exception:
            pass
        H, W = sdata["img_h"], sdata["img_w"]
        state["pick_mask"] = np.zeros((H, W), dtype=bool)
        for (xk, yk, rk, _) in pts:
            stamp_disk(state["pick_mask"], xk, yk, rk)
        state["pick_artists"] = [pp[3] for pp in pts if pp[3]]
        fig.canvas.draw_idle()

    def on_motion(event):
        if event.xdata is None:
            return
        if _toolbar_nav_active():
            _cancel_active_roi_drawing()
            return   # in navigate/zoom mode: let matplotlib handle pan/zoom
        H, W = sdata.get("img_h", 0), sdata.get("img_w", 0)
        if H == 0:
            return

        draw_target = state.get("draw_target", "brillo")
        active_draw_ax = ax if draw_target == "bf" else ax_fc
        if (state.get("mode") == "Brush"
                and state.get("drawing")
                and event.inaxes is active_draw_ax):
            state["verts"].append((event.xdata, event.ydata))
            xs, ys = zip(*state["verts"])
            _active_lines()[0].set_data(xs, ys)
            _fast_refresh()

        if (state.get("mode") in ("Ellipse", "Ellipse Ring")
                and state.get("ellipse_start") is not None
                and event.inaxes is active_draw_ax):
            x1, y1 = state["ellipse_start"]
            _update_ellipse_preview(x1, y1, event.xdata, event.ydata)

    def on_release(event):
        if event.button != 1:
            return
        if _toolbar_nav_active():
            _cancel_active_roi_drawing()
            return   # releasing a zoom/pan drag must not finalise an ROI
        H, W = sdata.get("img_h", 0), sdata.get("img_w", 0)
        if H == 0:
            return

        if (state.get("mode") == "Brush" and state.get("drawing")):
            state["drawing"] = False
            if not state.get("verts"):
                return
            mask = np.zeros((H, W), dtype=bool)
            r    = int(state.get("brush_radius", 0))
            stamp_brush_path(mask, state["verts"], r)
            state["verts"] = []
            _active_lines()[0].set_data([], [])
            _finalise_roi(mask, is_water=state.get("water_roi_mode", False))

        elif state.get("mode") == "Polygon":
            if (getattr(event, "dblclick", False)
                    and len(state.get("verts", [])) >= 3):
                mask = polygon_to_mask(state["verts"], H, W)
                state["verts"] = []
                _active_lines()[1].set_data([], [])
                _finalise_roi(mask,
                              is_water=state.get("water_roi_mode", False))

    _text_fields = (tb_zone, tb_genotype, tb_treatment, tb_plant, tb_root_area,
                    tb_image_id, notes_tb, tb_vmin, tb_vmax)

    def _editing_text():
        return any(box.capturekeystrokes for box in _text_fields)

    # Scope the default shortcut filter to this window. Matplotlib otherwise
    # interprets P/O/R as pan, zoom and home before the ROI tools receive them.
    _manager = getattr(fig.canvas, "manager", None)
    _default_key_id = getattr(_manager, "key_press_handler_id", None)
    if _default_key_id is not None:
        from matplotlib.backend_bases import key_press_handler

        def _canvas_key(event):
            if _editing_text() or (event.key or "").lower() in ("p", "o", "r"):
                return
            key_press_handler(event, fig.canvas, getattr(fig.canvas, "toolbar", None))

        fig.canvas.mpl_disconnect(_default_key_id)
        _manager.key_press_handler_id = fig.canvas.mpl_connect("key_press_event", _canvas_key)

    def on_key(event):
        if event.key is None or _editing_text():
            return
        k = event.key.lower()

        if k == "shift":
            state["shift_down"] = True
            return
        if k == "d":
            state["delete_mode"] = not state.get("delete_mode", False)
            return
        if k == "w" and config.water_enabled:
            _toggle_water()
            return

        mode_map = {"b": 0, "p": 1, "o": 2, "e": 3, "r": 4}
        if k in mode_map:
            radio_mode.set_active(mode_map[k])
            return

        if k in ("enter", "return"):
            if state.get("phase") == "align":
                _align_apply()
            else:
                apply_roi()
            return

        if k == "escape":
            state["ellipse_start"]    = None
            state["_ellipse_pending"] = None
            _rm_ellipse_previews()
            state["verts"] = []
            _active_lines()[1].set_data([], [])
            if state.get("water_roi_mode"):
                _toggle_water()
            state.pop("_align_bf_tmp", None)
            status_txt.set_text("")
            fig.canvas.draw_idle()
            return

        if k in ("ctrl+z", "ctrl+shift+z"):
            undo()

    def on_key_release(event):
        if event.key and event.key.lower() == "shift":
            state["shift_down"] = False

    fig.canvas.mpl_connect("button_press_event",   on_press)
    fig.canvas.mpl_connect("motion_notify_event",  on_motion)
    fig.canvas.mpl_connect("button_release_event", on_release)
    fig.canvas.mpl_connect("key_press_event",      on_key)
    fig.canvas.mpl_connect("key_release_event",    on_key_release)

    # bootstrap: load the first sample
    load_sample(0)
    plt.show()

    # ── post-processing (runs after window closes) ────────────────────────────
    # Zone-combining and BNI summary are now triggered per-export dialog choice;
    # run them here only if any combined files don't yet exist.
    has_combined = any(
        f.name.startswith("combined_brillouin_")
        for f in config.output_dir.glob("*.csv")
        if config.output_dir.exists()
    )
    if not has_combined and config.output_dir.exists():
        found_zones = combine_by_zone(config.output_dir)
        if found_zones:
            print(f"[SUITE] Auto-combined zones: {', '.join(found_zones)}")
        if config.water_enabled and _normalization_mode_label(getattr(config, "shift_normalization_mode", "water")) == "water":
            bni_path = config.output_dir / "BNI_summary.csv"
            if not bni_path.exists():
                compute_bni_summary(config.output_dir)
    if config.output_dir.exists():
        run_session_statistics(
            config.output_dir,
            design_mode=getattr(config, "stats_design", "factorial"),
            plot_order=getattr(config, "plot_order", {}),
            experimental_unit=config.experimental_unit,
            unit_column=config.unit_column,
            unit_confirmed=config.unit_confirmed,
            planned_comparisons=config.planned_comparisons)
    print(f"\n[SUITE] Done.  Output → {config.output_dir}")


# ═══════════════════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="Brillouin Suite — standalone GUI for Brillouin microscopy analysis",
        epilog=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--folder", default=None,
        help="Data folder (skips launcher folder selection)")
    parser.add_argument(
        "--zones", nargs="+", default=None,
        help="Zone labels, space-separated (overrides defaults)")
    parser.add_argument(
        "--no-water", action="store_true",
        help="Disable water ROI / BNI")
    parser.add_argument(
        "--no-shift-normalization", action="store_true",
        help="Use raw Brillouin shift primary statistic instead of water-normalized shift")
    parser.add_argument(
        "--shift-normalization", choices=["none", "water", "internal_roi"], default=None,
        help="Shift normalization reference (default: water)")
    parser.add_argument(
        "--width-normalization", choices=["none", "water", "internal_roi"], default="none",
        help="Width/FWHM normalization reference (default: none)")
    parser.add_argument(
        "--primary-stat", choices=["median", "mean"], default="median",
        help="Primary statistic used for shift/width analysis (default: median)")
    parser.add_argument(
        "--stats-design", choices=["factorial", "crd"], default="factorial",
        help="Statistical design for exported reports (default: factorial)")
    parser.add_argument("--experimental-unit", default="",
                        help="Independently assigned specimen type, e.g. plant, animal or dish")
    parser.add_argument("--unit-column", choices=["sample_id", "sample"],
                        default="sample_id", help="Column identifying independent units")
    parser.add_argument("--confirm-independent-units", action="store_true",
                        help="Confirm that the selected unit IDs identify independently assigned units")
    parser.add_argument(
        "--roi-order", default="",
        help="Comma-separated ROI/region order for publication plots")
    parser.add_argument(
        "--line-order", default="",
        help="Comma-separated line/genotype order for publication plots")
    parser.add_argument(
        "--treatment-order", default="",
        help="Comma-separated treatment order for publication plots, e.g. control,cello,glu")
    parser.add_argument(
        "--flip", action="store_true",
        help="Flip matrices left-right (off by default, as in the launcher)")
    parser.add_argument(
        "--no-flip", action="store_true",
        help="Kept for backward compatibility; flipping is now off unless --flip is given")
    parser.add_argument(
        "--rotate", type=int, choices=[0, 1, 2, 3], default=None,
        help="np.rot90 k (default 1 for BMicro CSV)")
    parser.add_argument(
        "--outlier-scope", choices=["roi", "field"], default="roi",
        help="Apply the outlier filter to each ROI's values (roi, default) or to the whole field")
    parser.add_argument(
        "--output_dir", default=None,
        help="Output folder (default: <folder>/output)")
    args = parser.parse_args()

    if args.folder:
        folder = Path(args.folder).expanduser().resolve()
        samples = find_sample_triplets(folder)
        if not samples:
            raise SystemExit(f"[ERROR] No samples found in: {folder}")
        out = (Path(args.output_dir).resolve()
               if args.output_dir
               else folder / "output")
        cli_shift_norm = (
            args.shift_normalization
            if args.shift_normalization is not None
            else ("none" if args.no_shift_normalization else "water")
        )
        cfg = SessionConfig(
            samples       = samples,
            zones         = args.zones or list(DEFAULT_ZONES),
            water_enabled = not args.no_water,
            normalize_shift = cli_shift_norm != "none",
            shift_normalization_mode = cli_shift_norm,
            width_normalization_mode = args.width_normalization,
            primary_stat   = args.primary_stat,
            stats_design   = args.stats_design,
            experimental_unit = args.experimental_unit,
            unit_column = args.unit_column,
            unit_confirmed = args.confirm_independent_units,
            plot_order     = {
                "roi": args.roi_order,
                "line": args.line_order,
                "treatment": args.treatment_order,
            },
            flip_lr       = bool(args.flip) and not args.no_flip,
            rotate_k      = args.rotate if args.rotate is not None else 1,
            outlier_scope = args.outlier_scope,
            spectral_qc_mode = "csv_unverified",
            output_dir    = out,
        )
        run_suite(cfg)
    else:
        cfg = run_launcher()
        if cfg is None:
            print("[INFO] Launcher cancelled — nothing to do.")
            return
        run_suite(cfg)


if __name__ == "__main__":
    main()
