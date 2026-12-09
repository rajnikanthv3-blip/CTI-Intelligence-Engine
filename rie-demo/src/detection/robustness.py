"""Robustness, held-out and sensitivity analysis for the RIE detection engine.

Three questions are answered here:

1. Held-out workings - if a known copper working (and the positive samples
   around it) is removed from training, does the model still score it highly?
2. Threshold / zone-size sensitivity - how much do the detections move when the
   quantile or the minimum zone size changes?
3. Applicability domain - are the detected pixels inside the feature envelope
   of the training samples, or are they extrapolations?

The analysis is deliberately conservative.  The labelled positives in this
prototype occupy a single ~1 km2 cluster, so spatial leakage cannot be removed
completely; results are an upper bound on true out-of-area generalisation.
"""
from __future__ import annotations

import json
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.warp import transform as warp_transform
from scipy import ndimage
from scipy.spatial import cKDTree

from .engine import MineralDetectionEngine, _confidence_from_score, _load_yaml

DEFAULT_WORKINGS = "data/processed/ngdr/ngdr_copper_workings.gpkg"
DEFAULT_SAMPLES = "data/processed/training_samples/khetri_satellite_training_samples.csv"
DEFAULT_OUT = "outputs/robustness"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _resolve(root: Path, value: str) -> Path:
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


def _read_coarse_features(stack_path: Path, downsample: int) -> Tuple[np.ndarray, rasterio.Affine, np.ndarray]:
    """Read a decimated feature stack and a valid mask (finite, not all-zero)."""
    with rasterio.open(stack_path) as src:
        out_h = max(1, src.height // downsample)
        out_w = max(1, src.width // downsample)
        arr = src.read(out_shape=(src.count, out_h, out_w), resampling=Resampling.nearest).astype("float32")
        transform = src.transform * Affine.scale(src.width / out_w, src.height / out_h)
        crs = src.crs
    flat = arr.reshape(arr.shape[0], -1).T
    valid = np.all(np.isfinite(flat), axis=1) & ~np.all(flat == 0, axis=1)
    return arr, transform, valid.reshape(out_h, out_w)


def _sample_features(stack_path: Path, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    with rasterio.open(stack_path) as src:
        vals = np.array([v for v in src.sample(zip(xs.tolist(), ys.tolist()))], dtype="float32")
    return vals


def _load_workings(path: Path, crs) -> Tuple[np.ndarray, object]:
    import geopandas as gpd

    gdf = gpd.read_file(path)
    gdf = gdf.copy()
    gdf["geometry"] = gdf.geometry.representative_point()
    if crs is not None and str(gdf.crs) != str(crs):
        gdf = gdf.to_crs(crs)
    xy = np.c_[gdf.geometry.x.to_numpy(dtype=float), gdf.geometry.y.to_numpy(dtype=float)]
    return xy, gdf


def _workings_to_lonlat(xy: np.ndarray, crs) -> Tuple[np.ndarray, np.ndarray]:
    if crs is not None and getattr(crs, "is_projected", False):
        lons, lats = warp_transform(crs, "EPSG:4326", xy[:, 0].tolist(), xy[:, 1].tolist())
        return np.asarray(lats), np.asarray(lons)
    return xy[:, 1], xy[:, 0]


def _pixel_coords(xy: np.ndarray, transform: rasterio.Affine) -> Tuple[np.ndarray, np.ndarray]:
    inv = ~transform
    cols, rows = inv * (xy[:, 0], xy[:, 1])
    return np.asarray(cols), np.asarray(rows)


def _auc(pos: np.ndarray, neg: np.ndarray) -> Optional[float]:
    pos = np.asarray(pos, dtype=float)
    neg = np.asarray(neg, dtype=float)
    pos = pos[np.isfinite(pos)]
    neg = neg[np.isfinite(neg)]
    if len(pos) == 0 or len(neg) == 0:
        return None
    # Mann-Whitney U with average ranks (ties get average rank).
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


def _make_model(seed: int):
    from sklearn.ensemble import RandomForestClassifier

    return RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        min_samples_leaf=3,
        random_state=seed,
        n_jobs=-1,
    )


def _score_coarse(model, arr: np.ndarray, valid: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    flat = arr.reshape(arr.shape[0], -1).T
    valid_flat = valid.ravel()
    scores = np.full(flat.shape[0], np.nan, dtype="float32")
    if valid_flat.any():
        scores[valid_flat] = model.predict_proba(flat[valid_flat])[:, 1].astype("float32")
    return scores.reshape(valid.shape), scores[valid_flat]


# ---------------------------------------------------------------------------
# Held-out workings
# ---------------------------------------------------------------------------

def _fold_workings(workings_xy: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    from sklearn.cluster import KMeans

    n_folds = max(2, min(n_folds, len(workings_xy)))
    km = KMeans(n_clusters=n_folds, random_state=seed, n_init=10).fit(workings_xy)
    # Relabel folds from west to east for a readable table.
    order = np.argsort(km.cluster_centers_[:, 0])
    remap = {int(old): new for new, old in enumerate(order)}
    return np.array([remap[int(f)] for f in km.labels_], dtype=int)


def evaluate_holdout(
    samples: pd.DataFrame,
    workings_xy: np.ndarray,
    workings_lonlat: Tuple[np.ndarray, np.ndarray],
    working_features: np.ndarray,
    features: List[str],
    arr: np.ndarray,
    valid: np.ndarray,
    coarse_transform: rasterio.Affine,
    n_folds: int = 5,
    buffer_m: int = 150,
    quantile: float = 0.95,
    seed: int = 42,
) -> Dict:
    pos = samples[samples["label"] == 1].reset_index(drop=True)
    neg = samples[samples["label"] == 0]
    working_folds = _fold_workings(workings_xy, n_folds, seed)

    # Map training pixel coordinates to projected metres for distance buffers.
    # The caller stores the raster transform on the samples frame attributes.
    raster_transform = samples.attrs["raster_transform"]
    pos_xy = np.c_[
        raster_transform.c + (pos["col"].to_numpy() + 0.5) * raster_transform.a,
        raster_transform.f + (pos["row"].to_numpy() + 0.5) * raster_transform.e,
    ]
    work_tree = cKDTree(workings_xy)
    _, pos_work_idx = work_tree.query(pos_xy)

    rng = np.random.default_rng(seed)
    folds: List[Dict] = []
    pooled_working: List[np.ndarray] = []
    pooled_pos: List[np.ndarray] = []
    pooled_bg: List[np.ndarray] = []

    for f in range(int(working_folds.max()) + 1):
        test_w = np.flatnonzero(working_folds == f)
        test_pos_mask = np.isin(pos_work_idx, test_w)
        test_pos = pos.loc[test_pos_mask]
        keep_pos_mask = ~test_pos_mask
        if buffer_m > 0 and len(test_w):
            dist, _ = cKDTree(workings_xy[test_w]).query(pos_xy)
            keep_pos_mask &= dist > buffer_m
        train = pd.concat([pos.loc[keep_pos_mask], neg], ignore_index=True)
        if train["label"].nunique() < 2 or len(test_pos) == 0 or len(test_w) == 0:
            continue

        model = _make_model(seed)
        model.fit(train[features].to_numpy(), train["label"].to_numpy())
        _, coarse_scores = _score_coarse(model, arr, valid)
        if len(coarse_scores) == 0:
            continue
        threshold = float(np.nanquantile(coarse_scores, quantile))
        bg = rng.choice(coarse_scores, size=min(20000, len(coarse_scores)), replace=False)

        ws = model.predict_proba(working_features[test_w])[:, 1]
        ps = model.predict_proba(test_pos[features].to_numpy())[:, 1]
        folds.append({
            "fold": f,
            "n_train_pos": int(keep_pos_mask.sum()),
            "n_train_total": int(len(train)),
            "n_test_workings": int(len(test_w)),
            "n_test_pos": int(len(test_pos)),
            "threshold": round(threshold, 6),
            "background_mean": round(float(np.mean(bg)), 6),
            "working_score_mean": round(float(np.mean(ws)), 6),
            "working_score_median": round(float(np.median(ws)), 6),
            "working_capture_pct": round(float(np.mean(ws >= threshold)) * 100, 2),
            "working_lift": round(float(np.mean(ws) / np.mean(bg)), 3),
            "pos_score_mean": round(float(np.mean(ps)), 6),
            "pos_capture_pct": round(float(np.mean(ps >= threshold)) * 100, 2),
            "pos_lift": round(float(np.mean(ps) / np.mean(bg)), 3),
            "auc_workings_vs_background": round(_auc(ws, bg), 4),
            "auc_pos_vs_background": round(_auc(ps, bg), 4),
        })
        pooled_working.append(np.asarray(ws))
        pooled_pos.append(np.asarray(ps))
        pooled_bg.append(np.asarray(bg))

    # Full-data baseline for comparison (same coarse scoring).
    model_all = _make_model(seed)
    model_all.fit(samples[features].to_numpy(), samples["label"].to_numpy())
    _, coarse_all = _score_coarse(model_all, arr, valid)
    threshold_all = float(np.nanquantile(coarse_all, quantile))
    bg_all = rng.choice(coarse_all, size=min(20000, len(coarse_all)), replace=False)
    ws_all = model_all.predict_proba(working_features)[:, 1]
    baseline = {
        "threshold": round(threshold_all, 6),
        "background_mean": round(float(np.mean(bg_all)), 6),
        "working_score_mean": round(float(np.mean(ws_all)), 6),
        "working_capture_pct": round(float(np.mean(ws_all >= threshold_all)) * 100, 2),
        "working_lift": round(float(np.mean(ws_all) / np.mean(bg_all)), 3),
        "auc_workings_vs_background": round(_auc(ws_all, bg_all), 4),
    }

    pooled = {}
    if pooled_working:
        pw = np.concatenate(pooled_working)
        pp = np.concatenate(pooled_pos)
        pb = np.concatenate(pooled_bg)
        pooled = {
            "n_workings": int(len(pw)),
            "working_score_mean": round(float(np.mean(pw)), 6),
            "working_score_median": round(float(np.median(pw)), 6),
            "auc_workings_vs_background": round(_auc(pw, pb), 4),
            "auc_pos_vs_background": round(_auc(pp, pb), 4),
            "working_capture_pct_mean": round(float(np.mean([x["working_capture_pct"] for x in folds])), 2),
            "working_capture_pct_min": round(float(np.min([x["working_capture_pct"] for x in folds])), 2),
            "working_capture_pct_max": round(float(np.max([x["working_capture_pct"] for x in folds])), 2),
        }

    return {
        "folds": folds,
        "baseline": baseline,
        "pooled": pooled,
        "folds_defined": int(working_folds.max()) + 1,
        "n_workings": int(len(workings_xy)),
        "n_positive_samples": int(len(pos)),
        "buffer_m": buffer_m,
    }


# ---------------------------------------------------------------------------
# Sensitivity
# ---------------------------------------------------------------------------

def _detection_points(detections) -> np.ndarray:
    return np.array([[d.centroid_lon, d.centroid_lat] for d in detections], dtype=float)


def _nearest_km(points_lonlat: np.ndarray, targets_lonlat: np.ndarray) -> np.ndarray:
    if len(points_lonlat) == 0 or len(targets_lonlat) == 0:
        return np.full(len(points_lonlat), np.nan)
    lat0 = float(np.mean(targets_lonlat[:, 1]))
    kx = 111.32 * np.cos(np.radians(lat0))
    ky = 110.57
    out = []
    for lon, lat in points_lonlat:
        d = np.sqrt(((targets_lonlat[:, 1] - lat) * ky) ** 2 + ((targets_lonlat[:, 0] - lon) * kx) ** 2)
        out.append(float(np.min(d)))
    return np.array(out)


def run_sensitivity(
    config: Dict,
    root: Path,
    score: np.ndarray,
    working_lonlat: Tuple[np.ndarray, np.ndarray],
    working_scores: np.ndarray,
    quantiles: Tuple[float, ...] = (0.90, 0.95, 0.99),
    min_pixels: Tuple[int, ...] = (4, 25),
) -> Tuple[List[Dict], Dict]:
    valid = np.isfinite(score)
    work_lon = np.asarray(working_lonlat[1])
    work_lat = np.asarray(working_lonlat[0])
    targets = np.c_[work_lon, work_lat]

    baseline_engine = MineralDetectionEngine(json.loads(json.dumps(config)), root=root).detect()
    base_thr = float(baseline_engine["summary"]["score_threshold_value"])
    baseline = {
        "mask": valid & (score >= base_thr),
        "points": _detection_points(baseline_engine["detections"]),
        "thr": base_thr,
    }
    rows: List[Dict] = []
    for q in quantiles:
        for mp in min_pixels:
            cfg = json.loads(json.dumps(config))
            cfg.setdefault("detection", {})["score_threshold_quantile"] = q
            cfg["detection"]["min_zone_pixels"] = mp
            engine = MineralDetectionEngine(cfg, root=root)
            result = engine.detect()
            det = result["detections"]
            summary = result["summary"]
            thr = float(summary["score_threshold_value"])
            mask = valid & (score >= thr)
            iou = float(np.logical_and(mask, baseline["mask"]).sum() / max(1, np.logical_or(mask, baseline["mask"]).sum()))
            pts = _detection_points(det)
            d_work = _nearest_km(pts, targets) if len(pts) else np.array([])
            d_base = _nearest_km(pts, baseline["points"]) if len(pts) and len(baseline["points"]) else np.array([])
            d_base_to_cfg = _nearest_km(baseline["points"], pts) if len(pts) and len(baseline["points"]) else np.array([])
            areas = np.array([d.area_ha for d in det], dtype=float) if det else np.array([])
            rows.append({
                "quantile": q,
                "min_zone_pixels": mp,
                "threshold": round(thr, 6),
                "n_detections": len(det),
                "total_area_ha": round(float(areas.sum()), 2) if len(areas) else 0.0,
                "median_area_ha": round(float(np.median(areas)), 4) if len(areas) else 0.0,
                "max_area_ha": round(float(areas.max()), 2) if len(areas) else 0.0,
                "mean_score": round(float(np.mean([d.score_mean for d in det])), 4) if det else None,
                "workings_captured_pct": round(float(np.mean(working_scores >= thr)) * 100, 2),
                "new_area_gt5km": int((d_work > 5).sum()) if len(d_work) else 0,
                "mask_iou_vs_baseline": round(iou, 4),
                "baseline_matched_pct": round(float(np.mean(d_base <= 1.0)) * 100, 1) if len(d_base) else None,
                "config_matched_pct": round(float(np.mean(d_base_to_cfg <= 1.0)) * 100, 1) if len(d_base_to_cfg) else None,
            })
    return rows, {"baseline_threshold": baseline["thr"] if baseline else None}


# ---------------------------------------------------------------------------
# Ranking strategies / zone-size diagnostic
# ---------------------------------------------------------------------------

def run_ranking_diagnostic(
    score: np.ndarray,
    transform: rasterio.Affine,
    workings_xy: np.ndarray,
    quantile: float = 0.95,
    min_pixels: int = 4,
    max_targets: int = 20,
) -> List[Dict]:
    valid = np.isfinite(score)
    thr = float(np.nanquantile(score, quantile))
    mask = valid & (score >= thr)
    labels, n = ndimage.label(mask, structure=np.ones((3, 3), dtype=np.uint8))
    if n == 0:
        return []
    counts = np.bincount(labels.ravel())[1:]
    means = ndimage.mean(np.where(mask, score, 0.0), labels, np.arange(1, n + 1))
    keep = np.flatnonzero(counts >= min_pixels) + 1
    if len(keep) == 0:
        return []

    work_cols, work_rows = _pixel_coords(workings_xy, transform)
    work_rows_i = np.floor(work_rows).astype(int)
    work_cols_i = np.floor(work_cols).astype(int)
    work_labels = labels[work_rows_i, work_cols_i]

    strategies = {
        "mean_score": means[keep - 1],
        "area": counts[keep - 1].astype(float),
        "area_x_mean": counts[keep - 1] * means[keep - 1],
        "sqrt_area_x_mean": np.sqrt(counts[keep - 1]) * means[keep - 1],
    }
    rows = []
    for name, weight in strategies.items():
        chosen = keep[np.argsort(-weight)[:max_targets]]
        areas = counts[chosen - 1] * 0.01
        captured = int(np.isin(work_labels, chosen).sum())
        rows.append({
            "strategy": name,
            "n_zones": int(len(chosen)),
            "total_area_ha": round(float(areas.sum()), 2),
            "median_area_ha": round(float(np.median(areas)), 4),
            "min_area_ha": round(float(areas.min()), 4),
            "max_area_ha": round(float(areas.max()), 2),
            "mean_score": round(float(means[chosen - 1].mean()), 4),
            "known_workings_inside_pct": round(captured / max(1, len(workings_xy)) * 100, 1),
        })
    return rows


def run_grid_preview(
    score: np.ndarray,
    transform: rasterio.Affine,
    workings_xy: np.ndarray,
    cell_px: int = 50,
    quantile: float = 0.95,
    max_targets: int = 20,
    min_valid_fraction: float = 0.8,
) -> Dict:
    """Preview a 500 m grid-cell target definition (recommended alternative)."""
    valid = np.isfinite(score)
    h, w = score.shape
    ph = (-h) % cell_px
    pw = (-w) % cell_px
    padded = np.pad(score, ((0, ph), (0, pw)), constant_values=np.nan)
    pvalid = np.pad(valid, ((0, ph), (0, pw)), constant_values=False)
    hh, ww = padded.shape
    blocks = padded.reshape(hh // cell_px, cell_px, ww // cell_px, cell_px)
    vblocks = pvalid.reshape(hh // cell_px, cell_px, ww // cell_px, cell_px)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        cell_mean = np.nanmean(blocks, axis=(1, 3))
        cell_valid = vblocks.mean(axis=(1, 3))
    cell_mean[cell_valid < min_valid_fraction] = np.nan
    flat = cell_mean[np.isfinite(cell_mean)]
    if len(flat) == 0:
        return {}
    thr = float(np.nanquantile(flat, quantile))
    rows, cols = np.nonzero(np.isfinite(cell_mean) & (cell_mean >= thr))
    if len(rows) == 0:
        return {}
    vals = cell_mean[rows, cols]
    order = np.argsort(-vals)[:max_targets]
    rows, cols, vals = rows[order], cols[order], vals[order]

    # Non-maximum suppression: keep cells at least 2 km apart (40 cells at 500 m).
    kept = []
    for r, c, v in zip(rows, cols, vals):
        if all(abs(r - rr) >= 4 or abs(c - cc) >= 4 for rr, cc, _ in kept):
            kept.append((int(r), int(c), float(v)))
    kept = kept[:max_targets]

    work_cols, work_rows = _pixel_coords(workings_xy, transform)
    work_cell_r = np.floor(work_rows / cell_px).astype(int)
    work_cell_c = np.floor(work_cols / cell_px).astype(int)
    captured = sum(1 for rr, cc, _ in kept
                   if np.any((work_cell_r == rr) & (work_cell_c == cc)))
    return {
        "cell_size_m": cell_px * abs(transform.a),
        "threshold": round(thr, 4),
        "n_targets": len(kept),
        "area_per_target_ha": round(cell_px * cell_px * abs(transform.a * transform.e) / 10000, 2),
        "mean_score": round(float(np.mean([v for _, _, v in kept])), 4) if kept else None,
        "known_workings_inside_pct": round(captured / max(1, len(workings_xy)) * 100, 1),
    }


# ---------------------------------------------------------------------------
# Applicability domain
# ---------------------------------------------------------------------------

def run_applicability(
    samples: pd.DataFrame,
    features: List[str],
    stack_path: Path,
    detections: pd.DataFrame,
    score: np.ndarray,
    transform: rasterio.Affine,
    crs,
    arr: np.ndarray,
    valid: np.ndarray,
    seed: int = 42,
) -> Dict:
    train = samples[features].to_numpy(dtype=float)
    sorted_train = np.sort(train, axis=0)
    n = len(train)

    def domain_fraction(values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        ranks = np.empty_like(values, dtype=float)
        for j in range(values.shape[1]):
            ranks[:, j] = np.searchsorted(sorted_train[:, j], values[:, j], side="left") / n
        inside = (ranks >= 0.01) & (ranks <= 0.99)
        return inside.sum(axis=1), ranks

    # Detection centroids
    det_rows = []
    if len(detections):
        xs, ys = warp_transform("EPSG:4326", crs, detections["centroid_lon"].tolist(),
                                detections["centroid_lat"].tolist())
        feats = _sample_features(stack_path, np.asarray(xs), np.asarray(ys))
        counts, ranks = domain_fraction(feats)
        for i, row in detections.reset_index(drop=True).iterrows():
            det_rows.append({
                "target_id": row["target_id"],
                "features_in_domain": int(counts[i]),
                "domain_pct": round(float(counts[i] / len(features) * 100), 1),
                "min_percentile": round(float(np.min(ranks[i])), 3),
                "max_percentile": round(float(np.max(ranks[i])), 3),
                "domain_flag": "inside" if counts[i] >= 10 else ("edge" if counts[i] >= 7 else "outside"),
            })

    # Top-5% area sample
    flat = arr.reshape(arr.shape[0], -1).T
    flat_valid = valid.ravel()
    rng = np.random.default_rng(seed)
    top_mask = valid & (score >= np.nanquantile(score, 0.95))
    top_idx = np.flatnonzero(top_mask.ravel())
    sample_idx = rng.choice(top_idx, size=min(20000, len(top_idx)), replace=False) if len(top_idx) else np.array([], dtype=int)
    if len(sample_idx):
        counts_top, _ = domain_fraction(flat[sample_idx])
        top_domain_pct = float(np.mean(counts_top >= 10) * 100)
    else:
        top_domain_pct = None

    return {
        "detections": det_rows,
        "top5_area_in_domain_pct": round(top_domain_pct, 1) if top_domain_pct is not None else None,
        "domain_rule": "at least 10 of 12 features inside the training 1st-99th percentile",
    }


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def run_robustness(
    root: Path,
    config_path: Path,
    n_folds: int = 5,
    buffer_m: int = 150,
    downsample: int = 4,
    seed: int = 42,
    quantile: float = 0.95,
) -> Dict:
    root = Path(root)
    config = _load_yaml(config_path)
    icfg = config.get("input", {}) or {}
    out_dir = _resolve(root, config.get("output", {}).get("directory", "outputs/detections"))
    rob_dir = root / DEFAULT_OUT
    _ensure_dir(rob_dir)

    stack_path = _resolve(root, icfg.get("feature_stack", "data/features/satellite/khetri_feature_stack.tif"))
    map_path = _resolve(root, icfg.get("prospectivity_map", "outputs/maps/rie_khetri_satellite_prospectivity.tif"))
    samples_path = _resolve(root, icfg.get("training_samples", DEFAULT_SAMPLES))
    workings_path = _resolve(root, icfg.get("workings", DEFAULT_WORKINGS))

    samples = pd.read_csv(samples_path, encoding="utf-8-sig")
    features = [c for c in samples.columns if c in
                ["B02", "B03", "B04", "B08", "B11", "B12", "NDVI", "NDWI",
                 "RED_BLUE_RATIO", "NIR_RED_RATIO", "SWIR_RATIO", "SWIR_ND"]]

    score, transform, crs = _read_score(map_path)
    samples.attrs["raster_transform"] = transform
    arr, coarse_transform, valid = _read_coarse_features(stack_path, downsample)

    # Coarse score map aligned with the decimated feature grid (for domain sampling).
    with rasterio.open(map_path) as src:
        score_coarse = src.read(1, out_shape=arr.shape[1:], resampling=Resampling.nearest).astype("float32")
        map_nodata = src.nodata
    if map_nodata is not None:
        score_coarse = np.where(score_coarse == map_nodata, np.nan, score_coarse)

    workings_xy, _ = _load_workings(workings_path, crs)
    working_features_all = _sample_features(stack_path, workings_xy[:, 0], workings_xy[:, 1])
    # Workings on all-zero fill have no usable features and cannot be scored.
    work_valid = np.all(np.isfinite(working_features_all), axis=1) & ~np.all(working_features_all == 0, axis=1)
    n_workings_total = int(len(workings_xy))
    n_workings_excluded = int((~work_valid).sum())
    workings_xy = workings_xy[work_valid]
    working_features = working_features_all[work_valid]
    work_lats, work_lons = _workings_to_lonlat(workings_xy, crs)

    # Score at known workings (full-resolution map).
    cols, rows = _pixel_coords(workings_xy, transform)
    work_scores = score[np.floor(rows).astype(int), np.floor(cols).astype(int)]

    holdout = evaluate_holdout(
        samples, workings_xy, (work_lats, work_lons), working_features, features,
        arr, valid, coarse_transform, n_folds=n_folds, buffer_m=buffer_m,
        quantile=quantile, seed=seed,
    )

    sensitivity, sens_meta = run_sensitivity(
        config, root, score, (work_lats, work_lons), work_scores,
    )
    ranking = run_ranking_diagnostic(score, transform, workings_xy, quantile=quantile)
    grid_preview = run_grid_preview(score, transform, workings_xy, cell_px=50, quantile=quantile)

    detections = pd.read_csv(out_dir / "mineral_detections.csv") if (out_dir / "mineral_detections.csv").exists() else pd.DataFrame()
    applicability = run_applicability(
        samples, features, stack_path, detections, score_coarse, transform, crs, arr, valid, seed=seed,
    )

    valid_pixels = int(np.isfinite(score).sum())
    total_pixels = int(score.size)
    report = {
        "engine": "RIE Robustness & Held-out Validation",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": str(config_path),
        "data_coverage": {
            "total_pixels": total_pixels,
            "valid_pixels": valid_pixels,
            "fill_or_nodata_pixels": total_pixels - valid_pixels,
            "valid_fraction": round(valid_pixels / total_pixels, 4),
            "known_workings_total": n_workings_total,
            "known_workings_scorable": int(len(workings_xy)),
            "known_workings_excluded_no_data": n_workings_excluded,
            "note": "All-zero Sentinel-2 fill pixels are masked as nodata; workings that fall on fill are excluded from scoring.",
        },
        "holdout": holdout,
        "sensitivity": {"rows": sensitivity, **sens_meta},
        "ranking_diagnostic": ranking,
        "grid_preview": grid_preview,
        "applicability_domain": applicability,
        "limitations": [
            "All labelled positives sit in a single ~1 km2 cluster around the known workings; spatial leakage cannot be fully removed.",
            "The leave-workings-out result is an upper bound on out-of-area generalisation, not a blind-area test.",
            "Known workings are reference evidence, not independent field discovery.",
            "All known workings occupy one compact cluster, so global AUC/lift is spatially confounded; see outputs/statistics for the distance-only baseline and local annulus test.",
            "The current default ranks zones by area x mean score with a 25-pixel minimum; mean-score ranking (kept in the diagnostic) favours isolated specks.",
        ],
    }

    report_path = rob_dir / "robustness_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.DataFrame(holdout["folds"]).to_csv(rob_dir / "holdout_folds.csv", index=False)
    pd.DataFrame(sensitivity).to_csv(rob_dir / "sensitivity.csv", index=False)
    pd.DataFrame(ranking).to_csv(rob_dir / "ranking_strategies.csv", index=False)
    pd.DataFrame(applicability["detections"]).to_csv(rob_dir / "applicability_domain.csv", index=False)

    # Small diagnostic plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=140)
        folds = holdout["folds"]
        if folds:
            labels = [f"F{x['fold']}" for x in folds]
            x = np.arange(len(folds))
            axes[0].bar(x - 0.2, [f["working_capture_pct"] for f in folds], width=0.4, label="held-out workings")
            axes[0].bar(x + 0.2, [f["pos_capture_pct"] for f in folds], width=0.4, label="held-out pixels")
            axes[0].axhline(5, color="gray", ls="--", lw=1, label="random (5%)")
            axes[0].set_xticks(x, labels)
            axes[0].set_ylabel("Captured in top 5% (%)")
            axes[0].set_ylim(0, 105)
            axes[0].set_title("Leave-workings-out capture")
            axes[0].legend(fontsize=7)

        if sensitivity:
            labels = [f"q={r['quantile']:.2f}\nmp={r['min_zone_pixels']}" for r in sensitivity]
            x = np.arange(len(sensitivity))
            axes[1].bar(x, [r["total_area_ha"] for r in sensitivity], color="#4c78a8")
            axes[1].set_xticks(x, labels, fontsize=6, rotation=0)
            axes[1].set_ylabel("Total detected area (ha)")
            axes[1].set_title("Threshold sensitivity")
        plt.tight_layout()
        fig.savefig(rob_dir / "robustness_plot.png", bbox_inches="tight")
        plt.close(fig)
        report["outputs"] = {
            "report_json": str(report_path),
            "holdout_csv": str(rob_dir / "holdout_folds.csv"),
            "sensitivity_csv": str(rob_dir / "sensitivity.csv"),
            "ranking_csv": str(rob_dir / "ranking_strategies.csv"),
            "applicability_csv": str(rob_dir / "applicability_domain.csv"),
            "plot_png": str(rob_dir / "robustness_plot.png"),
        }
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    except Exception as exc:  # pragma: no cover - plotting is best effort
        report["plot_error"] = str(exc)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report
