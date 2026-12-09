"""Statistical validation, spatial-confound audit and uncertainty for RIE.

This module deliberately asks harder questions than the basic validation report:

* Is the global working-vs-background separation better than a trivial
  "distance to the training cluster" baseline?
* Does the model still rank workings above their *immediate* surroundings
  (local enrichment), where the broad regional anomaly is controlled for?
* Are the observed matches unusual under a spatially compact null?
* How wide are the confidence intervals once spatial autocorrelation is
  respected with block bootstraps?
* Are the Random Forest probabilities calibrated, and which features carry the
  permutation signal?

All analyses are written to ``outputs/statistics`` as JSON/CSV plus a small
diagnostic figure.  The code is intentionally dependency-light (numpy, scipy,
pandas, scikit-learn, rasterio, geopandas) and every expensive step is bounded.
"""
from __future__ import annotations

import json
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import rasterio
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.stats import wilcoxon

from .engine import _load_yaml

DEFAULT_OUT = "outputs/statistics"
FEATURE_NAMES = [
    "B02", "B03", "B04", "B08", "B11", "B12", "NDVI", "NDWI",
    "RED_BLUE_RATIO", "NIR_RED_RATIO", "SWIR_RATIO", "SWIR_ND",
]


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------

def _resolve(root: Path, value: str | Path) -> Path:
    p = Path(value)
    return p if p.is_absolute() else root / p


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _read_score(path: Path) -> Tuple[np.ndarray, rasterio.Affine, object]:
    with rasterio.open(path) as src:
        arr = src.read(1).astype("float32")
        nodata = src.nodata
        transform = src.transform
        crs = src.crs
    if nodata is not None:
        arr = np.where(arr == nodata, np.nan, arr)
    arr[~np.isfinite(arr)] = np.nan
    return arr, transform, crs


def _load_workings(path: Path, crs) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return projected XY, lon, lat for representative working points."""
    import geopandas as gpd

    gdf = gpd.read_file(path)
    gdf = gdf.copy()
    gdf["geometry"] = gdf.geometry.representative_point()
    gdf_proj = gdf.to_crs(crs) if crs is not None else gdf
    gdf_wgs = gdf.to_crs(4326)
    xy = np.c_[
        gdf_proj.geometry.x.to_numpy(dtype=float),
        gdf_proj.geometry.y.to_numpy(dtype=float),
    ]
    lon = gdf_wgs.geometry.x.to_numpy(dtype=float)
    lat = gdf_wgs.geometry.y.to_numpy(dtype=float)
    return xy, lon, lat


def _pixel_coords(xy: np.ndarray, transform: rasterio.Affine) -> Tuple[np.ndarray, np.ndarray]:
    inv = ~transform
    cols, rows = inv * (xy[:, 0], xy[:, 1])
    return np.asarray(cols, dtype=float), np.asarray(rows, dtype=float)


def _sample_score(score: np.ndarray, transform: rasterio.Affine, xy: np.ndarray) -> np.ndarray:
    cols, rows = _pixel_coords(xy, transform)
    h, w = score.shape
    ri = np.floor(rows).astype(int)
    ci = np.floor(cols).astype(int)
    inside = (ri >= 0) & (ri < h) & (ci >= 0) & (ci < w)
    out = np.full(len(xy), np.nan, dtype=float)
    if np.any(inside):
        out[inside] = score[ri[inside], ci[inside]]
    return out


def _valid_sample(score: np.ndarray, transform: rasterio.Affine,
                  target: int = 40000) -> Dict[str, np.ndarray]:
    """Stratified-by-stride sample of valid pixels, returned with projected XY."""
    valid_total = int(np.isfinite(score).sum())
    if valid_total == 0:
        return {"vals": np.array([]), "x": np.array([]), "y": np.array([]),
                "rows": np.array([], dtype=int), "cols": np.array([], dtype=int)}
    step = max(1, int(np.sqrt(valid_total / max(target, 1))))
    sub = score[::step, ::step]
    r, c = np.nonzero(np.isfinite(sub))
    r = r * step
    c = c * step
    vals = score[r, c].astype(float)
    x = transform.c + (c + 0.5) * transform.a
    y = transform.f + (r + 0.5) * transform.e
    return {"vals": vals, "x": np.asarray(x, float), "y": np.asarray(y, float),
            "rows": r, "cols": c, "step": np.array([step])}


def _auc(pos: Sequence[float], neg: Sequence[float]) -> Optional[float]:
    """Tie-aware Mann-Whitney AUC (probability a positive outranks a negative)."""
    pos = np.asarray(pos, dtype=float)
    neg = np.asarray(neg, dtype=float)
    pos = pos[np.isfinite(pos)]
    neg = neg[np.isfinite(neg)]
    if len(pos) == 0 or len(neg) == 0:
        return None
    combined = np.concatenate([pos, neg])
    order = np.argsort(combined, kind="mergesort")
    ranks = np.empty(len(combined), dtype=float)
    sorted_vals = combined[order]
    i = 0
    while i < len(sorted_vals):
        j = i
        while j + 1 < len(sorted_vals) and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    n_pos = len(pos)
    n_neg = len(neg)
    return float((ranks[:n_pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _capture_pct(vals: Sequence[float], threshold: float) -> float:
    vals = np.asarray(vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return float("nan")
    return float(np.mean(vals >= threshold) * 100.0)


def _block_codes(xy: np.ndarray, block_m: float) -> np.ndarray:
    keys = np.c_[
        np.floor(xy[:, 0] / block_m).astype(np.int64),
        np.floor(xy[:, 1] / block_m).astype(np.int64),
    ]
    _, codes = np.unique(keys, axis=0, return_inverse=True)
    return codes.astype(int)


def _ci(values: Sequence[float], lo: float = 2.5, hi: float = 97.5) -> Tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return float("nan"), float("nan")
    return float(np.percentile(arr, lo)), float(np.percentile(arr, hi))


def _r(x: Optional[float], n: int = 6) -> Optional[float]:
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(v):
        return None
    return round(v, n)


def _holm(pvals: Sequence[float]) -> List[float]:
    p = np.asarray(pvals, dtype=float)
    out = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    if ok.any():
        idx = np.flatnonzero(ok)
        order = idx[np.argsort(p[ok])]
        m = len(order)
        adj = np.empty(m)
        running = 0.0
        for rank, i in enumerate(order):
            val = min(1.0, p[i] * (m - rank))
            running = max(running, val)
            adj[rank] = running
        for rank, i in enumerate(order):
            out[i] = adj[rank]
    return [float(x) if np.isfinite(x) else None for x in out]


# ---------------------------------------------------------------------------
# Spatial confound audit
# ---------------------------------------------------------------------------

def _distance_decay(ctx: Dict, threshold: float) -> Dict:
    work_scores = ctx["work_scores"]
    work_xy = ctx["work_xy"]
    bg_vals = ctx["bg_vals"]
    bg_x = ctx["bg_x"]
    bg_y = ctx["bg_y"]

    centroid = work_xy.mean(axis=0)
    dist_w = np.hypot(work_xy[:, 0] - centroid[0], work_xy[:, 1] - centroid[1]) / 1000.0
    dist_bg = np.hypot(bg_x - centroid[0], bg_y - centroid[1]) / 1000.0

    bins = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0]
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (dist_bg >= lo) & (dist_bg < hi)
        if not np.any(m):
            continue
        v = bg_vals[m]
        rows.append({
            "distance_km_lo": lo,
            "distance_km_hi": hi,
            "n_pixels": int(m.sum()),
            "mean_score": _r(np.mean(v)),
            "median_score": _r(np.median(v)),
            "p90_score": _r(np.percentile(v, 90)),
            "p95_score": _r(np.percentile(v, 95)),
        })

    bg_local = bg_vals[dist_bg <= 2.0]
    dist_local = dist_bg[dist_bg <= 2.0]
    dist_thr = float(np.percentile(dist_bg, 5.0))
    dist_capture = float(np.mean(dist_w <= dist_thr) * 100.0) if len(dist_w) else float("nan")

    return {
        "workings_centroid_utm": [round(float(centroid[0]), 2), round(float(centroid[1]), 2)],
        "distance_decay": rows,
        "global": {
            "n_workings": int(len(work_scores)),
            "n_background": int(len(bg_vals)),
            "model_auc": _r(_auc(work_scores, bg_vals), 4),
            "distance_only_auc": _r(_auc(-dist_w, -dist_bg), 4),
            "model_capture_pct_top5": _r(_capture_pct(work_scores, threshold), 2),
            "distance_only_capture_pct_top5": _r(dist_capture, 2),
            "distance_threshold_km": _r(dist_thr, 3),
        },
        "local_2km": {
            "n_background": int(len(bg_local)),
            "model_auc": _r(_auc(work_scores, bg_local), 4),
            "distance_only_auc": _r(_auc(-dist_w, -dist_local), 4),
        },
        "interpretation": (
            "The score map is strongly distance-decayed around the training cluster. "
            "A trivial distance-to-cluster baseline is therefore a necessary control: "
            "global AUC/lift alone cannot distinguish a mineral signature from spatial "
            "proximity to the labelled site. The local 2 km and annulus results are the "
            "defensible tests of within-district discrimination."
        ),
    }


# ---------------------------------------------------------------------------
# Local enrichment / annulus test
# ---------------------------------------------------------------------------

def _local_enrichment(ctx: Dict, threshold: float, n_perm: int = 999,
                      seed: int = 42) -> Dict:
    rng = np.random.default_rng(seed)
    score = ctx["score"]
    transform = ctx["transform"]
    work_xy = ctx["work_xy"]
    work_scores = ctx["work_scores"]
    bg_vals = ctx["bg_vals"]
    bg_x = ctx["bg_x"]
    bg_y = ctx["bg_y"]
    n_work = len(work_scores)
    tree = cKDTree(work_xy)

    dmin, _ = tree.query(np.c_[bg_x, bg_y])
    dmin_km = dmin / 1000.0

    rings = [(0.1, 0.3), (0.3, 0.5), (0.5, 1.0), (1.0, 2.0)]
    ring_rows = []
    for lo, hi in rings:
        m = (dmin_km >= lo) & (dmin_km < hi)
        n = int(m.sum())
        if n == 0:
            continue
        vals = bg_vals[m]
        obs = float(np.mean(work_scores))
        null = np.array([rng.choice(vals, size=n_work, replace=True).mean()
                         for _ in range(n_perm)])
        p = float((1 + np.sum(null >= obs)) / (n_perm + 1))
        ring_rows.append({
            "ring_km": f"{lo:g}-{hi:g}",
            "n_background": n,
            "background_mean": _r(float(np.mean(vals))),
            "background_median": _r(float(np.median(vals))),
            "background_p95": _r(float(np.percentile(vals, 95))),
            "working_mean": _r(obs),
            "working_minus_background": _r(obs - float(np.mean(vals))),
            "enrichment_ratio": _r(obs / max(float(np.mean(vals)), 1e-9), 3),
            "paired_auc_working_vs_ring": _r(_auc(work_scores, vals), 4),
            "permutation_p_working_higher": _r(p, 4),
        })

    # Per-working annulus background, computed on the full-resolution raster.
    h, w = score.shape
    radii_m = (300.0, 1000.0)
    excl_m = 100.0
    per_work = []
    all_work_tree = cKDTree(work_xy)
    for i, (x, y) in enumerate(work_xy):
        col, row = (~transform) * (x, y)
        rad_px = int(np.ceil(radii_m[1] / abs(transform.a)))
        r0 = max(0, int(np.floor(row)) - rad_px)
        r1 = min(h, int(np.floor(row)) + rad_px + 1)
        c0 = max(0, int(np.floor(col)) - rad_px)
        c1 = min(w, int(np.floor(col)) + rad_px + 1)
        if r1 <= r0 or c1 <= c0:
            continue
        sub = score[r0:r1, c0:c1]
        rr, cc = np.mgrid[r0:r1, c0:c1]
        px = transform.c + (cc + 0.5) * transform.a
        py = transform.f + (rr + 0.5) * transform.e
        d_self = np.hypot(px - x, py - y)
        ring = (d_self >= radii_m[0]) & (d_self < radii_m[1]) & np.isfinite(sub)
        if not np.any(ring):
            continue
        d_all, _ = all_work_tree.query(np.c_[px[ring], py[ring]])
        keep = d_all > excl_m
        vals = sub[ring][keep]
        if len(vals) < 20:
            continue
        per_work.append({
            "working_index": i + 1,
            "working_score": _r(float(work_scores[i])),
            "local_background_mean_0.3_1.0km": _r(float(np.mean(vals))),
            "local_background_n": int(len(vals)),
            "local_enrichment": _r(float(work_scores[i] - np.mean(vals))),
        })

    summary = {}
    if per_work:
        pw = pd.DataFrame(per_work)
        enrich = pw["local_enrichment"].to_numpy(dtype=float)
        blocks = _block_codes(work_xy[:len(enrich)], 200.0)
        unb = np.unique(blocks)
        groups = {b: enrich[blocks == b] for b in unb}
        boot = []
        for _ in range(2000):
            pick = rng.choice(unb, size=len(unb), replace=True)
            boot.append(float(np.mean(np.concatenate([groups[b] for b in pick]))))
        ci_lo, ci_hi = _ci(boot)
        try:
            wstat, wp = wilcoxon(pw["working_score"], pw["local_background_mean_0.3_1.0km"],
                                 zero_method="wilcox")
            wp = float(wp)
        except Exception:
            wstat, wp = None, None
        summary.update({
            "n_workings_with_local_background": int(len(pw)),
            "median_local_background": _r(float(np.median(pw["local_background_mean_0.3_1.0km"]))),
            "median_local_enrichment": _r(float(np.median(enrich))),
            "mean_local_enrichment": _r(float(np.mean(enrich))),
            "mean_local_enrichment_ci95": [_r(ci_lo), _r(ci_hi)],
            "wilcoxon_stat": _r(wstat, 3),
            "wilcoxon_p": _r(wp, 6),
            "note": "Per-working annuli overlap because all workings lie in one cluster; the Wilcoxon p-value is therefore optimistic.",
        })

    # Local random-point null: are the exact working pixels more anomalous than
    # random valid pixels in the same district?
    centroid = work_xy.mean(axis=0)
    dist_bg = np.hypot(bg_x - centroid[0], bg_y - centroid[1]) / 1000.0
    local_vals = bg_vals[dist_bg <= 1.5]
    if len(local_vals) >= n_work:
        obs = float(np.mean(work_scores))
        null = np.array([rng.choice(local_vals, size=n_work, replace=True).mean()
                         for _ in range(1999)])
        summary["local_random_mean"] = _r(float(np.mean(null)))
        summary["local_random_p95"] = _r(float(np.percentile(null, 95)))
        summary["local_random_p_empirical"] = _r(float((1 + np.sum(null >= obs)) / 2000.0), 4)

    return {
        "rings": ring_rows,
        "per_working": per_work,
        "summary": summary,
        "method": (
            "Background pixels are binned by distance to the nearest known working. "
            "The paired AUC compares working scores with ring pixels; the permutation "
            "p-value asks whether the observed working mean is higher than random draws "
            "of the same size from that ring."
        ),
    }


# ---------------------------------------------------------------------------
# Spatial null
# ---------------------------------------------------------------------------

def _spatial_null(ctx: Dict, threshold: float, n_perm: int = 499,
                  seed: int = 42) -> Dict:
    rng = np.random.default_rng(seed)
    work_scores = ctx["work_scores"]
    bg_vals = ctx["bg_vals"]
    bg_x = ctx["bg_x"]
    bg_y = ctx["bg_y"]
    n_work = len(work_scores)
    obs_mean = float(np.mean(work_scores))
    obs_capture = float(_capture_pct(work_scores, threshold))

    # Compact-cluster null: draw a random valid centre, then n_work valid pixels
    # within 1.2 km.  This preserves local clustering much better than iid draws.
    tree = cKDTree(np.c_[bg_x, bg_y])
    null_mean, null_capture = [], []
    attempts = 0
    while len(null_mean) < n_perm and attempts < n_perm * 20:
        attempts += 1
        k = int(rng.integers(len(bg_x)))
        idx = tree.query_ball_point([bg_x[k], bg_y[k]], r=1200.0)
        if len(idx) < n_work:
            continue
        sel = rng.choice(idx, size=n_work, replace=False)
        v = bg_vals[np.asarray(sel)]
        null_mean.append(float(np.mean(v)))
        null_capture.append(float(np.mean(v >= threshold) * 100.0))
    compact = {}
    null_rows = []
    if len(null_mean) >= 50:
        nm = np.asarray(null_mean)
        nc = np.asarray(null_capture)
        null_rows = [{"mean_score": _r(float(a)), "capture_pct": _r(float(b))}
                     for a, b in zip(nm, nc)]
        compact = {
            "n_valid_permutations": int(len(nm)),
            "observed_mean": _r(obs_mean),
            "null_mean": _r(float(np.mean(nm))),
            "null_sd": _r(float(np.std(nm))),
            "null_p95": _r(float(np.percentile(nm, 95))),
            "z_mean": _r(float((obs_mean - np.mean(nm)) / max(np.std(nm), 1e-9)), 3),
            "p_mean_empirical": _r(float((1 + np.sum(nm >= obs_mean)) / (len(nm) + 1)), 4),
            "observed_capture_pct": _r(obs_capture),
            "null_capture_mean": _r(float(np.mean(nc))),
            "null_capture_p95": _r(float(np.percentile(nc, 95))),
            "p_capture_empirical": _r(float((1 + np.sum(nc >= obs_capture)) / (len(nc) + 1)), 4),
        }

    # Global random-pixel null: keeps the marginal score distribution but ignores
    # spatial structure.  It is reported as a less conservative comparison.
    gm = np.array([rng.choice(bg_vals, size=n_work, replace=True).mean() for _ in range(1999)])
    gc = np.array([np.mean(rng.choice(bg_vals, size=n_work, replace=True) >= threshold) * 100.0
                   for _ in range(1999)])
    global_null = {
        "n_permutations": int(len(gm)),
        "observed_mean": _r(obs_mean),
        "null_mean": _r(float(np.mean(gm))),
        "null_sd": _r(float(np.std(gm))),
        "p_mean_empirical": _r(float((1 + np.sum(gm >= obs_mean)) / 2000.0), 4),
        "observed_capture_pct": _r(obs_capture),
        "null_capture_mean": _r(float(np.mean(gc))),
        "p_capture_empirical": _r(float((1 + np.sum(gc >= obs_capture)) / 2000.0), 4),
    }

    return {
        "compact_cluster": compact,
        "global_random_pixels": global_null,
        "null_distribution": null_rows,
        "method": (
            "The compact-cluster null draws a random valid centre and the same number "
            "of valid pixels within 1.2 km, preserving local clustering. The global "
            "null draws iid valid pixels; it is optimistic because the score map is "
            "spatially autocorrelated."
        ),
    }


# ---------------------------------------------------------------------------
# Block-bootstrap confidence intervals
# ---------------------------------------------------------------------------

def _bootstrap(ctx: Dict, threshold: float, n_boot: int = 2000,
               seed: int = 42) -> Dict:
    rng = np.random.default_rng(seed)
    work_scores = np.asarray(ctx["work_scores"], dtype=float)
    work_xy = ctx["work_xy"]
    bg_vals = np.asarray(ctx["bg_vals"], dtype=float)
    bg_x = ctx["bg_x"]
    bg_y = ctx["bg_y"]

    work_blocks = _block_codes(work_xy, 200.0)
    unb_w = np.unique(work_blocks)
    groups_w = {b: work_scores[work_blocks == b] for b in unb_w}

    means, medians, caps = [], [], []
    for _ in range(n_boot):
        pick = rng.choice(unb_w, size=len(unb_w), replace=True)
        v = np.concatenate([groups_w[b] for b in pick])
        means.append(float(np.mean(v)))
        medians.append(float(np.median(v)))
        caps.append(float(np.mean(v >= threshold) * 100.0))

    def pack(name, est, vals, unit):
        lo, hi = _ci(vals)
        return {
            "metric": name,
            "estimate": _r(est),
            "ci95_low": _r(lo),
            "ci95_high": _r(hi),
            "unit": unit,
            "n_boot": int(len(vals)),
            "block_m": 200 if name.startswith("working") or name.startswith("capture") else None,
        }

    metrics = [
        pack("working_score_mean", float(np.mean(work_scores)), means, "score"),
        pack("working_score_median", float(np.median(work_scores)), medians, "score"),
        pack("working_capture_pct_top5", float(np.mean(work_scores >= threshold) * 100.0),
             caps, "%"),
    ]

    # Background block bootstrap for AUC / lift (500 m blocks, capped reps).
    bg_blocks = _block_codes(np.c_[bg_x, bg_y], 500.0)
    unb_b = np.unique(bg_blocks)
    groups_b = {b: bg_vals[bg_blocks == b] for b in unb_b}
    n_auc = min(600, max(200, n_boot // 4))
    aucs, lifts = [], []
    for _ in range(n_auc):
        pw = rng.choice(unb_w, size=len(unb_w), replace=True)
        w = np.concatenate([groups_w[b] for b in pw])
        pb = rng.choice(unb_b, size=len(unb_b), replace=True)
        b = np.concatenate([groups_b[x] for x in pb])
        aucs.append(_auc(w, b))
        if np.mean(b) > 0:
            lifts.append(float(np.mean(w) / np.mean(b)))
    if aucs:
        lo, hi = _ci(aucs)
        metrics.append({
            "metric": "auc_workings_vs_background", "estimate": _r(_auc(work_scores, bg_vals)),
            "ci95_low": _r(lo), "ci95_high": _r(hi), "unit": "AUC", "n_boot": int(len(aucs)),
            "block_m": 500,
        })
    if lifts:
        lo, hi = _ci(lifts)
        metrics.append({
            "metric": "score_lift_at_workings",
            "estimate": _r(float(np.mean(work_scores) / max(np.mean(bg_vals), 1e-9)), 3),
            "ci95_low": _r(lo, 3), "ci95_high": _r(hi, 3), "unit": "x", "n_boot": int(len(lifts)),
            "block_m": 500,
        })

    # Threshold uncertainty from a block bootstrap of valid pixels.
    vs = _valid_sample(ctx["score"], ctx["transform"], target=50000)
    if len(vs["vals"]) > 0:
        v_blocks = _block_codes(np.c_[vs["x"], vs["y"]], 1000.0)
        unb_v = np.unique(v_blocks)
        groups_v = {b: vs["vals"][v_blocks == b] for b in unb_v}
        qs = []
        for _ in range(400):
            pick = rng.choice(unb_v, size=len(unb_v), replace=True)
            v = np.concatenate([groups_v[b] for b in pick])
            qs.append(float(np.quantile(v, 0.95)))
        lo, hi = _ci(qs)
        metrics.append({
            "metric": "score_threshold_q95", "estimate": _r(threshold),
            "ci95_low": _r(lo), "ci95_high": _r(hi), "unit": "score", "n_boot": int(len(qs)),
            "block_m": 1000,
        })

    return {"metrics": metrics, "n_boot": n_boot, "seed": seed}


# ---------------------------------------------------------------------------
# Repeated spatial-block model benchmark
# ---------------------------------------------------------------------------

def _features_from_samples(samples: pd.DataFrame) -> List[str]:
    return [c for c in FEATURE_NAMES if c in samples.columns]


def _calibration_slope_intercept(prob: np.ndarray, y: np.ndarray) -> Tuple[Optional[float], Optional[float]]:
    from sklearn.linear_model import LogisticRegression

    if len(np.unique(y)) < 2:
        return None, None
    p = np.clip(np.asarray(prob, dtype=float), 1e-6, 1 - 1e-6)
    z = np.log(p / (1 - p)).reshape(-1, 1)
    try:
        lr = LogisticRegression(C=np.inf, solver="lbfgs", max_iter=1000)
        lr.fit(z, y.astype(int))
        return float(lr.coef_[0, 0]), float(lr.intercept_[0])
    except Exception:
        return None, None


def _reliability_points(prob: np.ndarray, y: np.ndarray) -> List[Tuple[float, int]]:
    return [(float(p), int(t)) for p, t in zip(prob, y)]


def _ece_from_points(points: List[Tuple[float, int]], n_bins: int = 10) -> Tuple[Optional[float], List[Dict]]:
    if not points:
        return None, []
    df = pd.DataFrame(points, columns=["p", "y"])
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    df["bin"] = np.clip(np.digitize(df["p"], bins) - 1, 0, n_bins - 1)
    rows = []
    ece = 0.0
    total = len(df)
    for b in range(n_bins):
        sub = df[df["bin"] == b]
        if len(sub) == 0:
            continue
        mp = float(sub["p"].mean())
        obs = float(sub["y"].mean())
        n = int(len(sub))
        ece += abs(obs - mp) * n / total
        rows.append({
            "bin": b,
            "bin_lo": round(float(bins[b]), 3),
            "bin_hi": round(float(bins[b + 1]), 3),
            "n": n,
            "mean_predicted": round(mp, 4),
            "observed_positive_rate": round(obs, 4),
        })
    return float(ece), rows


def _model_benchmark(ctx: Dict, repeats: int = 5, folds: int = 5,
                     seed: int = 42, n_perm_importance: int = 5) -> Dict:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    samples = ctx["samples"]
    features = ctx["features"]
    X = samples[features].to_numpy(dtype=float)
    y = samples["label"].to_numpy(dtype=int)
    rows_idx = samples["row"].to_numpy(dtype=float)
    cols_idx = samples["col"].to_numpy(dtype=float)
    tr = ctx["transform"]
    x_m = tr.c + (cols_idx + 0.5) * tr.a
    y_m = tr.f + (rows_idx + 0.5) * tr.e
    center = ctx["work_xy"].mean(axis=0)
    dist_to_cluster = np.hypot(x_m - center[0], y_m - center[1]) / 1000.0

    # A fixed unlabelled local-background reference set.  Training negatives are
    # spread across the whole AOI (only a handful fall within 2 km), so a
    # local-AUC estimate needs background pixels drawn from the district itself.
    local_mask_bg = (np.hypot(ctx["bg_x"] - center[0], ctx["bg_y"] - center[1]) <= 2000.0)
    local_xy = np.c_[ctx["bg_x"][local_mask_bg], ctx["bg_y"][local_mask_bg]]
    if len(local_xy):
        dmin_work, _ = cKDTree(ctx["work_xy"]).query(local_xy)
        local_xy = local_xy[dmin_work > 300.0]
    if len(local_xy) > 900:
        local_xy = local_xy[:: max(1, len(local_xy) // 900)]
    stack_path = ctx["root"] / ctx["config"]["input"].get(
        "feature_stack", "data/features/satellite/khetri_feature_stack.tif")
    X_local = np.empty((0, len(features)))
    if len(local_xy) and stack_path.exists():
        X_local = _sample_stack(stack_path, local_xy)
        ok_local = np.all(np.isfinite(X_local), axis=1) & ~np.all(X_local == 0, axis=1)
        X_local = X_local[ok_local]
        local_xy = local_xy[ok_local]
    local_ok = len(X_local) >= 50

    # 25 px ~ 250 m blocks, matching the existing baseline split.
    block_keys = (np.floor(rows_idx / 25).astype(np.int64) * 100000
                  + np.floor(cols_idx / 25).astype(np.int64))
    _, groups = np.unique(block_keys, return_inverse=True)

    runs: List[Dict] = []
    perm_rows: List[Dict] = []
    reliability: List[Tuple[float, int]] = []

    for rep in range(repeats):
        sgkf = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed + rep)
        for fold, (train_idx, test_idx) in enumerate(sgkf.split(X, y, groups=groups)):
            Xtr, Xte = X[train_idx], X[test_idx]
            ytr, yte = y[train_idx], y[test_idx]
            if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
                continue
            pos_test = yte == 1
            local_ok_fold = bool(pos_test.sum() >= 5 and local_ok)


            models: Dict[str, Dict] = {}

            rf = RandomForestClassifier(
                n_estimators=250, class_weight="balanced", min_samples_leaf=3,
                random_state=seed, n_jobs=-1,
            )
            rf.fit(Xtr, ytr)
            p_rf = rf.predict_proba(Xte)[:, 1]
            pl_rf = rf.predict_proba(X_local)[:, 1] if local_ok_fold else np.array([])
            models["RandomForest"] = {"prob": p_rf, "local_pred": pl_rf,
                                      "calibrated": True, "brier": True}

            lr = Pipeline([
                ("scale", StandardScaler()),
                ("lr", LogisticRegression(max_iter=2000, class_weight="balanced")),
            ])
            lr.fit(Xtr, ytr)
            p_lr = lr.predict_proba(Xte)[:, 1]
            pl_lr = lr.predict_proba(X_local)[:, 1] if local_ok_fold else np.array([])
            models["LogisticRegression"] = {"prob": p_lr, "local_pred": pl_lr,
                                            "calibrated": True, "brier": True}

            # Single-index spectral baseline, orientation chosen on train AUC.
            fi = features.index("SWIR_RATIO") if "SWIR_RATIO" in features else 0
            raw = Xte[:, fi].astype(float)
            train_auc = _auc(Xtr[ytr == 1, fi], Xtr[ytr == 0, fi])
            if train_auc is not None and train_auc < 0.5:
                raw = -raw
            raw_local = X_local[:, fi].astype(float) if local_ok_fold else np.array([])
            if train_auc is not None and train_auc < 0.5 and len(raw_local):
                raw_local = -raw_local
            models["SWIR_RATIO_only"] = {"prob": raw, "local_pred": raw_local,
                                         "calibrated": False, "brier": False}

            # Distance-only spatial baseline.
            train_center = np.array([x_m[train_idx][ytr == 1].mean(), y_m[train_idx][ytr == 1].mean()])
            d_test = np.hypot(x_m[test_idx] - train_center[0], y_m[test_idx] - train_center[1])
            d_local = np.hypot(local_xy[:, 0] - train_center[0], local_xy[:, 1] - train_center[1]) if local_ok_fold else np.array([])
            models["Distance_only"] = {"prob": -d_test, "local_pred": -d_local,
                                       "calibrated": False, "brier": False}

            for name, m in models.items():
                pred = np.asarray(m["prob"], dtype=float)
                # Capture uses a top-5% threshold on the test fold's own scores.
                thr = float(np.quantile(pred, 0.95))
                cap = float(np.mean(pred[pos_test] >= thr) * 100.0) if pos_test.any() else float("nan")
                auc_global = _auc(pred[pos_test], pred[~pos_test])
                auc_local = None
                if local_ok_fold and len(m["local_pred"]):
                    auc_local = _auc(pred[pos_test], m["local_pred"])
                brier = None
                slope, intercept = None, None
                if m["brier"]:
                    p_cal = np.clip(pred, 0, 1)
                    brier = float(np.mean((p_cal - yte) ** 2))
                    slope, intercept = _calibration_slope_intercept(p_cal, yte)
                if name == "RandomForest":
                    reliability.extend(_reliability_points(np.clip(pred, 0, 1), yte))

                runs.append({
                    "repeat": rep,
                    "fold": fold,
                    "model": name,
                    "n_train": int(len(train_idx)),
                    "n_test": int(len(test_idx)),
                    "n_test_positive": int(pos_test.sum()),
                    "n_local_background_reference": int(len(X_local)) if local_ok_fold else 0,
                    "auc_global": _r(auc_global, 4),
                    "auc_local_2km": _r(auc_local, 4),
                    "capture_pct_top5": _r(cap, 2),
                    "capture_lift_top5": _r(cap / 5.0, 3),
                    "brier": _r(brier, 4),
                    "calibration_slope": _r(slope, 3),
                    "calibration_intercept": _r(intercept, 3),
                })

            # Permutation importance on the held-out fold for the RF.
            if pos_test.any() and (~pos_test).any():
                base = _auc(p_rf[pos_test], p_rf[~pos_test])
                if base is not None:
                    rng = np.random.default_rng(seed + 1000 * rep + fold)
                    for j, feat in enumerate(features):
                        drops = []
                        for _ in range(n_perm_importance):
                            Xp = Xte.copy()
                            Xp[:, j] = rng.permutation(Xp[:, j])
                            pp = rf.predict_proba(Xp)[:, 1]
                            a = _auc(pp[pos_test], pp[~pos_test])
                            if a is not None:
                                drops.append(base - a)
                        if drops:
                            perm_rows.append({
                                "repeat": rep, "fold": fold, "feature": feat,
                                "importance": float(np.mean(drops)),
                            })

    runs_df = pd.DataFrame(runs)
    model_names = ["RandomForest", "LogisticRegression", "SWIR_RATIO_only", "Distance_only"]
    metric_cols = ["auc_global", "auc_local_2km", "capture_pct_top5", "capture_lift_top5",
                   "brier", "calibration_slope", "calibration_intercept"]
    summary = []
    for name in model_names:
        sub = runs_df[runs_df["model"] == name]
        if sub.empty:
            continue
        row = {"model": name, "n_runs": int(len(sub))}
        for col in metric_cols:
            vals = sub[col].dropna().to_numpy(dtype=float)
            if len(vals) == 0:
                row[f"{col}_mean"] = None
                row[f"{col}_sd"] = None
                row[f"{col}_ci95"] = None
            else:
                lo, hi = _ci(vals)
                row[f"{col}_mean"] = _r(float(np.mean(vals)), 4)
                row[f"{col}_sd"] = _r(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4)
                row[f"{col}_ci95"] = [_r(lo, 4), _r(hi, 4)]
        summary.append(row)

    # Paired tests across folds/repeats.
    paired = []
    for metric in ["auc_global", "auc_local_2km", "capture_pct_top5"]:
        if "RandomForest" not in set(runs_df["model"]):
            continue
        pivot = runs_df.pivot_table(index=["repeat", "fold"], columns="model", values=metric)
        for base in ["LogisticRegression", "SWIR_RATIO_only", "Distance_only"]:
            if "RandomForest" not in pivot.columns or base not in pivot.columns:
                continue
            pair = pivot[["RandomForest", base]].dropna()
            if len(pair) < 5:
                p = None
                stat = None
            else:
                diff = pair["RandomForest"].to_numpy() - pair[base].to_numpy()
                if np.allclose(diff, 0):
                    stat, p = 0.0, 1.0
                else:
                    try:
                        stat, p = wilcoxon(pair["RandomForest"], pair[base], zero_method="wilcox")
                        stat, p = float(stat), float(p)
                    except Exception:
                        stat, p = None, None
            paired.append({
                "metric": metric,
                "comparison": f"RandomForest_vs_{base}",
                "n_pairs": int(len(pair)),
                "median_difference": _r(float(np.median(pair["RandomForest"] - pair[base])), 4) if len(pair) else None,
                "wilcoxon_stat": _r(stat, 3),
                "p_value": _r(p, 6),
            })
    # Holm correction within each metric.
    for metric in {x["metric"] for x in paired}:
        idx = [i for i, x in enumerate(paired) if x["metric"] == metric]
        adj = _holm([paired[i]["p_value"] if paired[i]["p_value"] is not None else np.nan for i in idx])
        for i, a in zip(idx, adj):
            paired[i]["p_value_holm"] = _r(a, 6)

    # Permutation importance summary.
    perm_summary = []
    if perm_rows:
        pdf = pd.DataFrame(perm_rows)
        for feat, sub in pdf.groupby("feature"):
            vals = sub["importance"].to_numpy(dtype=float)
            perm_summary.append({
                "feature": feat,
                "permutation_importance_mean": _r(float(np.mean(vals)), 5),
                "permutation_importance_sd": _r(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 5),
                "n": int(len(vals)),
            })
        perm_summary.sort(key=lambda x: -x["permutation_importance_mean"])
        for rank, row in enumerate(perm_summary, start=1):
            row["rank"] = rank
    impurity = []
    imp_path = ctx["root"] / "outputs/reports/rie_khetri_satellite_rf_spatial_feature_importance.csv"
    if imp_path.exists():
        try:
            idf = pd.read_csv(imp_path)
            impurity = [
                {"feature": str(r["feature"]), "impurity_importance": _r(float(r["importance"]), 5)}
                for _, r in idf.iterrows()
            ]
        except Exception:
            impurity = []

    ece, reliability_rows = _ece_from_points(reliability, n_bins=10)

    return {
        "cv": {
            "scheme": "repeated stratified spatial-block cross-validation",
            "block_px": 25,
            "block_m_approx": 250,
            "repeats": repeats,
            "folds_requested": folds,
            "runs_completed": int(len(runs_df)),
        },
        "models": summary,
        "paired_tests": paired,
        "local_background_note": (
            "Local AUC uses a fixed unlabelled background reference within 2 km, excluding "
            "300 m around known workings. Distance to the training cluster remains a confound; "
            "the annulus-matched rings in local_enrichment are the cleaner local test."
        ),
        "calibration": {
            "brier_mean": next((m.get("brier_mean") for m in summary if m["model"] == "RandomForest"), None),
            "ece_10bin": _r(ece, 4),
            "reliability": reliability_rows,
            "note": (
                "Brier/ECE are computed on the balanced training distribution (50% positive), "
                "not on real deposit prevalence. Scores are class-balanced model probabilities "
                "and should be treated as a relative prospectivity index."
            ),
        },
        "feature_importance": {
            "permutation": perm_summary,
            "impurity": impurity,
            "note": (
                "Permutation importance is measured on held-out spatial blocks (AUC drop), "
                "so it is less optimistic than impurity importance. It still reflects the "
                "single positive cluster and is not a physical attribution."
            ),
        },
    }


# ---------------------------------------------------------------------------
# Random-forest tree-vote uncertainty
# ---------------------------------------------------------------------------

def _sample_stack(stack_path: Path, xy: np.ndarray) -> np.ndarray:
    with rasterio.open(stack_path) as src:
        return np.array([v for v in src.sample(zip(xy[:, 0].tolist(), xy[:, 1].tolist()))],
                        dtype=float)


def _forest_uncertainty(ctx: Dict, n_background: int = 6000) -> Dict:
    model_path = ctx["root"] / ctx["config"]["input"].get(
        "model_path", "models/baseline/rie_khetri_satellite_rf_spatial_baseline.joblib")
    stack_path = ctx["root"] / ctx["config"]["input"].get(
        "feature_stack", "data/features/satellite/khetri_feature_stack.tif")
    if not model_path.exists() or not stack_path.exists():
        return {"available": False, "reason": "model or feature stack not found"}

    import joblib
    try:
        model = joblib.load(model_path)
    except Exception as exc:
        return {"available": False, "reason": f"could not load model: {exc}"}
    if not hasattr(model, "estimators_"):
        return {"available": False, "reason": "model is not a tree ensemble"}

    work_xy = ctx["work_xy"]
    work_scores = ctx["work_scores"]
    Xw = _sample_stack(stack_path, work_xy)
    ok_w = np.all(np.isfinite(Xw), axis=1) & ~np.all(Xw == 0, axis=1)
    Xw = Xw[ok_w]
    ws = work_scores[ok_w]

    bg_xy = np.c_[ctx["bg_x"], ctx["bg_y"]][:n_background]
    Xb = _sample_stack(stack_path, bg_xy)
    ok_b = np.all(np.isfinite(Xb), axis=1) & ~np.all(Xb == 0, axis=1)
    Xb = Xb[ok_b]

    if len(Xw) == 0 or len(Xb) == 0:
        return {"available": False, "reason": "no valid feature samples"}

    X = np.vstack([Xw, Xb])
    tree_p = np.array([t.predict_proba(X)[:, 1] for t in model.estimators_], dtype=float)
    mean_p = tree_p.mean(axis=0)
    std_p = tree_p.std(axis=0)
    n_w = len(Xw)
    corr = None
    if len(mean_p) > 2 and np.std(mean_p) > 0 and np.std(std_p) > 0:
        corr = float(np.corrcoef(mean_p, std_p)[0, 1])

    per_work = []
    for i in range(n_w):
        per_work.append({
            "working_index": i + 1,
            "score_map": _r(float(ws[i])),
            "tree_mean": _r(float(mean_p[i])),
            "tree_std": _r(float(std_p[i])),
            "n_trees": int(tree_p.shape[0]),
        })

    # Per-detection tree-vote uncertainty, sampled *inside* each zone polygon.
    # Centroids are not used: a large irregular zone can have a centroid outside
    # the zone or on a low-score pixel, which would understate its score badly.
    per_det = []
    det = ctx["detections"]
    zones_path = ctx["root"] / ctx["config"].get("output", {}).get(
        "directory", "outputs/detections") / ctx["config"].get("output", {}).get(
        "zones_geojson", "mineral_detection_zones.geojson")
    if len(det) and zones_path.exists():
        try:
            import geopandas as gpd
            from shapely import contains_xy
            zones = gpd.read_file(zones_path)
            if zones.crs is not None and ctx["crs"] is not None:
                zones = zones.to_crs(ctx["crs"])
            transform = ctx["transform"]
            rng = np.random.default_rng(ctx["seed"])
            per_zone = {}
            for _, zrow in zones.iterrows():
                tid = str(zrow.get("target_id"))
                geom = zrow.geometry
                if geom is None or geom.is_empty:
                    continue
                minx, miny, maxx, maxy = geom.bounds
                c0 = int(np.floor((minx - transform.c) / transform.a))
                c1 = int(np.ceil((maxx - transform.c) / transform.a))
                r0 = int(np.floor((maxy - transform.f) / transform.e))
                r1 = int(np.ceil((miny - transform.f) / transform.e))
                stride = max(1, int(np.sqrt(max(1, (c1 - c0) * (r1 - r0)) / 4000)))
                rows, cols = np.mgrid[r0:r1:stride, c0:c1:stride]
                xs = transform.c + (cols + 0.5) * transform.a
                ys = transform.f + (rows + 0.5) * transform.e
                inside = contains_xy(geom, xs, ys)
                if not inside.any():
                    continue
                xs = np.asarray(xs)[inside]
                ys = np.asarray(ys)[inside]
                if len(xs) > 120:
                    pick = rng.choice(len(xs), size=120, replace=False)
                    xs, ys = xs[pick], ys[pick]
                Xz = _sample_stack(stack_path, np.c_[xs, ys])
                ok_z = np.all(np.isfinite(Xz), axis=1) & ~np.all(Xz == 0, axis=1)
                if not ok_z.any():
                    continue
                tz = np.array([t.predict_proba(Xz[ok_z])[:, 1]
                               for t in model.estimators_], dtype=float)
                mp = tz.mean(axis=0)
                per_zone[tid] = {
                    "tree_mean": _r(float(np.mean(mp))),
                    "tree_std": _r(float(np.mean(tz.std(axis=0)))),
                    "tree_std_between_pixels": _r(float(np.std(mp))),
                    "n_pixels_sampled": int(ok_z.sum()),
                    "n_trees": int(tz.shape[0]),
                }
            for _, drow in det.iterrows():
                tid = str(drow.get("target_id"))
                if tid in per_zone:
                    rec = {"target_id": tid,
                           "zone_score_mean": _r(float(drow.get("score_mean", np.nan)))}
                    rec.update(per_zone[tid])
                    per_det.append(rec)
        except Exception:
            per_det = []

    return {
        "available": True,
        "n_trees": int(tree_p.shape[0]),
        "n_workings": int(n_w),
        "n_background": int(len(Xb)),
        "working_tree_std_mean": _r(float(np.mean(std_p[:n_w]))),
        "background_tree_std_mean": _r(float(np.mean(std_p[n_w:]))),
        "background_tree_std_p95": _r(float(np.percentile(std_p[n_w:], 95))),
        "correlation_mean_score_vs_tree_std": _r(corr, 3),
        "by_working": per_work,
        "by_detection": per_det,
        "note": (
            "Tree-vote spread measures model instability (epistemic uncertainty), not "
            "geological uncertainty. A low spread means the trees agree; it does not mean "
            "the prediction is correct. Per-detection values are sampled inside the true "
            "zone polygons, not at their centroids."
        ),
    }


# ---------------------------------------------------------------------------
# Context loading and orchestration
# ---------------------------------------------------------------------------

def _load_context(root: Path, config_path: Path, seed: int = 42) -> Dict:
    import geopandas as gpd  # noqa: F401  (ensures a clear error if missing)

    config = _load_yaml(config_path)
    icfg = config.get("input", {}) or {}
    map_path = _resolve(root, icfg.get("prospectivity_map", "outputs/maps/rie_khetri_satellite_prospectivity.tif"))
    samples_path = _resolve(root, icfg.get("training_samples", "data/processed/training_samples/khetri_satellite_training_samples.csv"))
    workings_path = _resolve(root, icfg.get("workings", "data/processed/ngdr/ngdr_copper_workings.gpkg"))

    score, transform, crs = _read_score(map_path)
    valid = np.isfinite(score)
    xy_all, lon_all, lat_all = _load_workings(workings_path, crs)
    scores_all = _sample_score(score, transform, xy_all)
    ok = np.isfinite(scores_all)
    work_xy = xy_all[ok]
    work_scores = scores_all[ok]
    work_lon = lon_all[ok]
    work_lat = lat_all[ok]

    samples = pd.read_csv(samples_path, encoding="utf-8-sig")
    features = _features_from_samples(samples)

    vs = _valid_sample(score, transform, target=40000)
    out_dir = _resolve(root, config.get("output", {}).get("directory", "outputs/detections"))
    det_path = out_dir / config.get("output", {}).get("targets_csv", "mineral_detections.csv")
    detections = pd.read_csv(det_path) if det_path.exists() else pd.DataFrame()

    return {
        "root": root,
        "config": config,
        "config_path": config_path,
        "score": score,
        "transform": transform,
        "crs": crs,
        "valid_fraction": float(valid.sum() / valid.size),
        "valid_pixels": int(valid.sum()),
        "total_pixels": int(valid.size),
        "work_xy": work_xy,
        "work_scores": work_scores,
        "work_lon": work_lon,
        "work_lat": work_lat,
        "workings_total": int(len(xy_all)),
        "workings_scorable": int(len(work_scores)),
        "bg_vals": vs["vals"],
        "bg_x": vs["x"],
        "bg_y": vs["y"],
        "samples": samples,
        "features": features,
        "detections": detections,
        "seed": seed,
    }


def _plot(report: Dict, path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=140)
    ax = axes[0, 0]
    dd = report["spatial_confound"]["distance_decay"]
    if dd:
        centers = [(r["distance_km_lo"] + r["distance_km_hi"]) / 2 for r in dd]
        ax.plot(centers, [r["mean_score"] for r in dd], marker="o", color="#4c78a8")
        ax.set_xlabel("Distance to working centroid (km)")
        ax.set_ylabel("Mean prospectivity score")
        ax.set_title("Spatial decay of the score map")
        ax.set_ylim(0, 1)

    ax = axes[0, 1]
    rings = report["local_enrichment"]["rings"]
    if rings:
        labels = [r["ring_km"] for r in rings]
        bg = [r["background_mean"] for r in rings]
        ax.bar(labels, bg, color="#72b7b2", alpha=0.8, label="ring background")
        obs = report["local_enrichment"]["summary"].get("median_local_enrichment")
        ax.axhline(rings[0]["working_mean"], color="#e45756", ls="--", label="working mean")
        ax.set_xlabel("Distance ring from nearest working (km)")
        ax.set_ylabel("Mean score")
        ax.set_title("Local annulus enrichment")
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8)

    ax = axes[1, 0]
    nil = report["spatial_null"]["compact_cluster"]
    if nil:
        # Reconstruct a small histogram from the reported statistics is impossible;
        # draw the observed/null summary as bars instead.
        ax.bar(["Null\nmean", "Null\np95", "Observed"], [nil["null_mean"], nil["null_p95"], nil["observed_mean"]],
               color=["#9aa4b2", "#9aa4b2", "#e45756"])
        ax.set_ylim(0, 1)
        ax.set_ylabel("Mean score")
        ax.set_title(f"Compact-cluster null (p={nil['p_mean_empirical']})")

    ax = axes[1, 1]
    rel = report["model_benchmark"]["calibration"].get("reliability", [])
    if rel:
        ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
        ax.plot([r["mean_predicted"] for r in rel], [r["observed_positive_rate"] for r in rel],
                marker="o", color="#f58518")
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Observed positive rate")
        ax.set_title("Random-forest reliability (balanced labels)")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

    plt.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def run_statistics(root: Path, config_path: Path, seed: int = 42,
                   n_boot: int = 2000, benchmark_repeats: int = 5,
                   benchmark_folds: int = 5) -> Dict:
    root = Path(root)
    warnings.filterwarnings("ignore", category=FutureWarning)
    cfg = _load_yaml(config_path)
    out_dir = root / DEFAULT_OUT
    _ensure_dir(out_dir)

    ctx = _load_context(root, config_path, seed=seed)
    score = ctx["score"]
    valid = np.isfinite(score)
    threshold = float(np.quantile(score[valid], 0.95))

    confound = _distance_decay(ctx, threshold)
    local = _local_enrichment(ctx, threshold, seed=seed)
    null = _spatial_null(ctx, threshold, seed=seed)
    null_dist = null.pop("null_distribution", [])
    boot = _bootstrap(ctx, threshold, n_boot=n_boot, seed=seed)
    bench = _model_benchmark(ctx, repeats=benchmark_repeats, folds=benchmark_folds, seed=seed)
    unc = _forest_uncertainty(ctx)

    work_span_km = None
    if len(ctx["work_xy"]) > 1:
        dx = np.ptp(ctx["work_xy"][:, 0]) / 1000.0
        dy = np.ptp(ctx["work_xy"][:, 1]) / 1000.0
        work_span_km = [round(float(dx), 2), round(float(dy), 2)]

    report = {
        "engine": "RIE Statistical Validation & Uncertainty",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": str(config_path),
        "input": {
            "valid_pixels": ctx["valid_pixels"],
            "total_pixels": ctx["total_pixels"],
            "valid_fraction": _r(ctx["valid_fraction"], 4),
            "known_workings_total": ctx["workings_total"],
            "known_workings_scorable": ctx["workings_scorable"],
            "workings_extent_km": work_span_km,
            "training_samples": int(len(ctx["samples"])),
            "training_positive": int((ctx["samples"]["label"] == 1).sum()),
            "features": ctx["features"],
            "threshold_q95": _r(threshold, 6),
            "note": (
                "All known workings occupy a single compact cluster. This is the dominant "
                "limitation and is the reason the audit below separates global from local "
                "discrimination."
            ),
        },
        "spatial_confound": confound,
        "local_enrichment": local,
        "spatial_null": null,
        "bootstrap": boot,
        "model_benchmark": bench,
        "uncertainty": unc,
        "assumptions": [
            "Known copper workings are treated as reference evidence, not as an independent discovery test.",
            "The prospectivity score is a relative index; it is not a calibrated probability of a deposit.",
            "Block bootstrap and compact-cluster null respect spatial autocorrelation only approximately.",
            "The working cluster is small (~1.2 km across), so all global metrics are spatially confounded.",
            "Permutation p-values are one-sided and exploratory; no correction is applied across every analysis in the report.",
        ],
        "limitations": [
            "Only one positive cluster exists; no blind-area or out-of-district generalisation test is possible with these labels.",
            "A distance-to-cluster baseline can match or exceed the model's global AUC, so global AUC/lift must not be over-interpreted.",
            "Local annuli overlap and are not independent; the Wilcoxon p-value for per-working enrichment is optimistic.",
            "Calibration is measured on a balanced training distribution, not on real deposit prevalence.",
            "Tree-vote spread measures model instability, not geological uncertainty.",
            "The q=0.95 detection threshold remains a choice; see the robustness sensitivity analysis.",
        ],
    }

    report_path = out_dir / "statistics_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Companion tables
    pd.DataFrame(confound["distance_decay"]).to_csv(out_dir / "distance_decay.csv", index=False)
    pd.DataFrame(local["rings"]).to_csv(out_dir / "local_enrichment_rings.csv", index=False)
    pd.DataFrame(local["per_working"]).to_csv(out_dir / "local_enrichment_by_working.csv", index=False)
    pd.DataFrame(boot["metrics"]).to_csv(out_dir / "bootstrap_ci.csv", index=False)
    pd.DataFrame(null_dist).to_csv(out_dir / "spatial_null_distribution.csv", index=False)
    pd.DataFrame(bench["models"]).to_csv(out_dir / "model_benchmark.csv", index=False)
    pd.DataFrame(bench["paired_tests"]).to_csv(out_dir / "model_benchmark_paired_tests.csv", index=False)
    pd.DataFrame(bench["feature_importance"]["permutation"]).to_csv(out_dir / "feature_permutation_importance.csv", index=False)
    pd.DataFrame(bench["calibration"]["reliability"]).to_csv(out_dir / "calibration_reliability.csv", index=False)
    if unc.get("available"):
        pd.DataFrame(unc["by_working"]).to_csv(out_dir / "uncertainty_by_working.csv", index=False)
        pd.DataFrame(unc["by_detection"]).to_csv(out_dir / "uncertainty_by_detection.csv", index=False)

    try:
        _plot(report, out_dir / "statistics_plot.png")
        report["outputs"] = {
            "report_json": str(report_path),
            "distance_decay_csv": str(out_dir / "distance_decay.csv"),
            "local_enrichment_csv": str(out_dir / "local_enrichment_rings.csv"),
            "bootstrap_csv": str(out_dir / "bootstrap_ci.csv"),
            "null_distribution_csv": str(out_dir / "spatial_null_distribution.csv"),
            "benchmark_csv": str(out_dir / "model_benchmark.csv"),
            "feature_importance_csv": str(out_dir / "feature_permutation_importance.csv"),
            "plot_png": str(out_dir / "statistics_plot.png"),
        }
    except Exception as exc:  # pragma: no cover - plotting is best effort
        report["plot_error"] = str(exc)
        report["outputs"] = {"report_json": str(report_path)}

    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
