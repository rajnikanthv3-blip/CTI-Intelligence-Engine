from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform as warp_transform


@dataclass
class ValidationResult:
    passed: bool
    name: str
    detail: str


def _load_yaml(path: Path) -> Dict:
    import yaml

    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _read_score(path: Path) -> Tuple[np.ndarray, rasterio.Affine, object]:
    with rasterio.open(path) as src:
        arr = src.read(1).astype('float32')
        nodata = src.nodata
        transform = src.transform
        crs = src.crs
    if nodata is not None:
        arr = np.where(arr == nodata, np.nan, arr)
    return arr, transform, crs


def _load_working_points(geopackage: Path) -> Tuple[np.ndarray, np.ndarray, str]:
    import geopandas as gpd

    gdf = gpd.read_file(geopackage)
    if gdf.empty:
        return np.array([]), np.array([]), str(gdf.crs)
    # use representative points for polygons
    pts = gdf.geometry.representative_point()
    gdf = gdf.copy()
    gdf.geometry = pts
    # to WGS84 for reporting
    gdf84 = gdf.to_crs(4326)
    lons = gdf84.geometry.x.to_numpy(dtype=float)
    lats = gdf84.geometry.y.to_numpy(dtype=float)
    return lats, lons, str(gdf.crs)


def _sample_score_at_points(score: np.ndarray, transform, score_crs, lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    if len(lats) == 0:
        return np.array([], dtype=float)
    # transform lon/lat to score CRS
    if score_crs is not None and str(score_crs).upper() not in ('EPSG:4326', 'WGS84'):
        xs, ys = warp_transform('EPSG:4326', score_crs, lons.tolist(), lats.tolist())
    else:
        xs, ys = lons.tolist(), lats.tolist()
    inv = ~transform
    rows_cols = [inv * (x, y) for x, y in zip(xs, ys)]
    cols = np.array([rc[0] for rc in rows_cols])
    rows = np.array([rc[1] for rc in rows_cols])
    r_idx = np.floor(rows).astype(int)
    c_idx = np.floor(cols).astype(int)
    h, w = score.shape
    inside = (r_idx >= 0) & (r_idx < h) & (c_idx >= 0) & (c_idx < w)
    out = np.full(len(lats), np.nan, dtype=float)
    if np.any(inside):
        out[inside] = score[r_idx[inside], c_idx[inside]]
    return out


def _nearest_distance_km(lats_a, lons_a, lats_b, lons_b) -> np.ndarray:
    # simple haversine-ish euclidean in km (adequate for local area)
    if len(lats_a) == 0 or len(lats_b) == 0:
        return np.full(len(lats_a), np.nan)
    lat0 = float(np.nanmean(lats_b))
    kx = 111.32 * np.cos(np.radians(lat0))
    ky = 110.57
    d = []
    for la, lo in zip(lats_a, lons_a):
        dist = np.sqrt(((lats_b - la) * ky) ** 2 + ((lons_b - lo) * kx) ** 2)
        d.append(float(np.min(dist)))
    return np.array(d)


def _working_pixel_coords(transform, crs, lats, lons):
    if crs is not None and str(crs).upper() not in ('EPSG:4326', 'WGS84'):
        xs, ys = warp_transform('EPSG:4326', crs, list(lons), list(lats))
    else:
        xs, ys = list(lons), list(lats)
    inv = ~transform
    cols, rows = inv * (np.asarray(xs, dtype=float), np.asarray(ys, dtype=float))
    return np.asarray(cols), np.asarray(rows)


def _zone_working_distances_km(det, score, transform, crs, summary, workings_lats, workings_lons):
    """Geometry-aware distances between detections and known workings.

    Centroid distances are misleading for large zones: a 1,600 ha detection can
    contain dozens of workings while its centroid sits several km away. Distances
    are measured from the zone's actual pixels, capped at 6 km (enough to separate
    the 2 km / 5 km evidence classes).
    """
    import scipy.ndimage as nd

    n_work = len(workings_lats)
    n_det = len(det)
    union_km = np.full(n_work, np.nan)
    per_det = np.full((n_work, n_det), np.nan)
    if n_work == 0 or n_det == 0:
        return union_km, per_det

    thr = float(summary['score_threshold_value'])
    mask = np.isfinite(score) & (score >= thr)
    if not np.any(mask):
        return union_km, per_det

    wcols, wrows = _working_pixel_coords(transform, crs, workings_lats, workings_lons)
    h, w = score.shape
    inside_map = (wrows >= 0) & (wrows < h) & (wcols >= 0) & (wcols < w)

    py = abs(float(transform.e)) / 1000.0
    px = abs(float(transform.a)) / 1000.0
    sampling = (py, px)

    # Exact distance from each working to the union of all detected pixels.
    if np.any(inside_map):
        dist_union = nd.distance_transform_edt(~mask, sampling=sampling)
        r_idx = np.clip(np.floor(wrows[inside_map]).astype(int), 0, h - 1)
        c_idx = np.clip(np.floor(wcols[inside_map]).astype(int), 0, w - 1)
        union_km[inside_map] = dist_union[r_idx, c_idx]

    labels, n = nd.label(mask, structure=np.ones((3, 3), dtype=np.uint8))
    if n == 0:
        return union_km, per_det
    index = np.arange(1, n + 1)
    counts = np.asarray(nd.sum(np.ones_like(score, dtype=np.int32), labels, index=index))
    centroids = np.atleast_2d(nd.center_of_mass(mask.astype(np.uint8), labels, index=index))
    slices = nd.find_objects(labels)
    min_px = int(summary.get('min_zone_pixels', 4))
    comps = [(int(i + 1), float(centroids[i, 0]), float(centroids[i, 1]))
             for i in range(n) if counts[i] >= min_px]
    if not comps:
        return union_km, per_det

    dcols, drows = _working_pixel_coords(
        transform, crs,
        det['centroid_lat'].to_numpy(dtype=float),
        det['centroid_lon'].to_numpy(dtype=float),
    )
    # Search a 6 km halo around each zone so the 5 km class is reliable.
    pad = int(np.ceil(6.0 / max(min(px, py), 1e-6)))
    for j in range(n_det):
        if not np.isfinite(drows[j]) or not np.isfinite(dcols[j]):
            continue
        k = int(np.argmin([(drows[j] - r) ** 2 + (dcols[j] - c) ** 2 for _, r, c in comps]))
        lbl, _, _ = comps[k]
        sl = slices[lbl - 1]
        if sl is None:
            continue
        r0 = max(0, sl[0].start - pad)
        r1 = min(h, sl[0].stop + pad)
        c0 = max(0, sl[1].start - pad)
        c1 = min(w, sl[1].stop + pad)
        sub = labels[r0:r1, c0:c1] == lbl
        dist = nd.distance_transform_edt(~sub, sampling=sampling)
        local_r = wrows - r0
        local_c = wcols - c0
        local_in = (local_r >= 0) & (local_r < (r1 - r0)) & (local_c >= 0) & (local_c < (c1 - c0))
        vals = np.full(n_work, 6.0, dtype=float)
        if np.any(local_in):
            lr = np.clip(np.floor(local_r[local_in]).astype(int), 0, (r1 - r0) - 1)
            lc = np.clip(np.floor(local_c[local_in]).astype(int), 0, (c1 - c0) - 1)
            vals[local_in] = dist[lr, lc]
        per_det[:, j] = vals
    return union_km, per_det


def validate_detection_run(root: Path, config_path: Path) -> Dict:
    config = _load_yaml(config_path)
    out_dir = root / config['output'].get('directory', 'outputs/detections')
    csv_path = out_dir / config['output'].get('targets_csv', 'mineral_detections.csv')
    summary_path = out_dir / config['output'].get('summary_json', 'detection_summary.json')
    geojson_path = out_dir / config['output'].get('targets_geojson', 'mineral_detections.geojson')
    zones_path = out_dir / config['output'].get('zones_geojson', 'mineral_detection_zones.geojson')
    overlay_path = out_dir / config['output'].get('overlay_png', 'detection_overlay.png')
    prospectivity_path = root / config['input'].get('prospectivity_map', 'outputs/maps/rie_khetri_satellite_prospectivity.tif')
    workings_path = root / 'data/processed/ngdr/ngdr_copper_workings.gpkg'
    labels_path = root / 'data/labels/khetri_copper_working_labels.tif'
    model_metrics_path = root / 'outputs/reports/rie_khetri_satellite_rf_spatial_baseline_metrics.json'

    checks: List[ValidationResult] = []
    def add(ok: bool, name: str, detail: str):
        checks.append(ValidationResult(bool(ok), name, detail))

    # --- existence / format checks
    add(csv_path.exists(), 'detections_csv_exists', str(csv_path))
    add(summary_path.exists(), 'summary_json_exists', str(summary_path))
    add(geojson_path.exists(), 'detections_geojson_exists', str(geojson_path))
    add(overlay_path.exists(), 'overlay_png_exists', str(overlay_path))
    add(prospectivity_path.exists(), 'prospectivity_map_exists', str(prospectivity_path))

    det = pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame()
    summary = json.loads(summary_path.read_text(encoding='utf-8')) if summary_path.exists() else {}
    geo = json.loads(geojson_path.read_text(encoding='utf-8')) if geojson_path.exists() else {}

    required_cols = ['target_id','mineral_label','confidence','score_mean','score_max','score_median','score_std','score_p10','score_p90','pixel_count','area_ha','centroid_lat','centroid_lon','status']
    missing = [c for c in required_cols if c not in det.columns]
    add(len(missing) == 0, 'required_columns_present', f'missing={missing}')
    add(len(det) > 0, 'detections_non_empty', f'count={len(det)}')
    add(det['target_id'].is_unique if 'target_id' in det else False, 'target_ids_unique', f'unique={det["target_id"].is_unique if "target_id" in det else False}')
    if len(det) > 0 and not missing:
        add(det['score_mean'].between(0,1).all(), 'score_mean_in_0_1', f'min={det.score_mean.min():.4f} max={det.score_mean.max():.4f}')
        add(det['score_max'].between(0,1).all(), 'score_max_in_0_1', f'min={det.score_max.min():.4f} max={det.score_max.max():.4f}')
        add((det['score_max'] >= det['score_mean'] - 1e-6).all(), 'score_max_ge_mean', 'ok')
        add((det['pixel_count'] > 0).all() and (det['area_ha'] > 0).all(), 'positive_area', f'min_area_ha={det.area_ha.min():.4f}')
        add(det['centroid_lat'].between(20, 35).all() and det['centroid_lon'].between(70, 82).all(), 'coords_in_khetri_region', 'lat/lon within expected Rajasthan bounds')
        add(set(det['confidence'].unique()).issubset({'High','Medium','Low'}), 'confidence_labels_valid', str(sorted(det['confidence'].unique())))
        add((det['mineral_label'] == config.get('detection',{}).get('mineral_label')).all(), 'mineral_label_consistent', det['mineral_label'].iloc[0] if len(det) else '')

    dist_cols = ['score_median', 'score_std', 'score_p10', 'score_p90']
    if len(det) > 0 and set(dist_cols).issubset(det.columns):
        ordered = (
            (det['score_p10'] <= det['score_median'] + 1e-9)
            & (det['score_median'] <= det['score_p90'] + 1e-9)
            & (det['score_p10'] >= -1e-9)
            & (det['score_p90'] <= 1.0 + 1e-9)
            & (det['score_std'] >= 0)
        )
        add(bool(ordered.all()), 'zone_score_distribution_consistent',
            'p10 <= median <= p90, spread >= 0, percentiles inside 0-1')
    else:
        add(False, 'zone_score_distribution_consistent', 'missing distribution columns')

    # geojson checks
    if geo:
        feats = geo.get('features', [])
        add(len(feats) == 2 * len(det), 'geojson_feature_count_matches', f'features={len(feats)} detections={len(det)} (point+bbox per detection)')
        geom_types = sorted({f.get('geometry',{}).get('type') for f in feats})
        add(set(geom_types).issubset({'Point','Polygon'}), 'geojson_geometry_types_valid', str(geom_types))

    # true zone-polygon checks (one polygon per detection, not a bbox)
    add(zones_path.exists(), 'zone_polygons_exist', str(zones_path))
    if zones_path.exists():
        zones = json.loads(zones_path.read_text(encoding='utf-8'))
        zfeats = zones.get('features', [])
        add(len(zfeats) == len(det), 'zone_feature_count_matches', f'features={len(zfeats)} detections={len(det)}')
        ztypes = sorted({f.get('geometry', {}).get('type') for f in zfeats})
        add(set(ztypes).issubset({'Polygon', 'MultiPolygon'}), 'zone_geometry_types_valid', str(ztypes))
        zids = {f.get('properties', {}).get('target_id') for f in zfeats}
        add(zids == set(det['target_id']) if len(det) else False, 'zone_ids_match_detections',
            f'zone_ids={len(zids)} detection_ids={len(set(det["target_id"])) if len(det) else 0}')
        try:
            import geopandas as gpd
            zg = gpd.read_file(zones_path)
            zone_area = (zg.to_crs(32643).area / 10000.0).to_numpy()
            ref = det.set_index('target_id')['area_ha']
            diffs = [
                abs(float(zone_area[i]) - float(ref[tid])) / max(float(ref[tid]), 1e-9) * 100.0
                for i, tid in enumerate(zg['target_id'])
                if tid in ref.index
            ]
            maxdiff = max(diffs) if diffs else float('nan')
            add(maxdiff <= 10.0, 'zone_area_matches_detection',
                f'max area difference={maxdiff:.2f}% (polygon vs pixel count)')
        except Exception as exc:  # pragma: no cover - depends on optional geopandas
            add(False, 'zone_area_matches_detection', f'could not compute: {exc}')

    # --- score map stats
    score, transform, crs = _read_score(prospectivity_path)
    valid = np.isfinite(score)
    score_valid = score[valid]
    score_stats = {
        'valid_pixels': int(valid.sum()),
        'total_pixels': int(score.size),
        'valid_fraction': round(float(valid.sum() / score.size), 4),
        'min': float(np.nanmin(score)),
        'max': float(np.nanmax(score)),
        'mean': float(np.nanmean(score)),
        'p50': float(np.nanquantile(score, 0.50)),
        'p90': float(np.nanquantile(score, 0.90)),
        'p95': float(np.nanquantile(score, 0.95)),
        'p99': float(np.nanquantile(score, 0.99)),
    }
    add(score_stats['valid_pixels'] > 1_000_000, 'score_map_has_valid_pixels', str(score_stats['valid_pixels']))
    add(0.0 <= score_stats['min'] and score_stats['max'] <= 1.0, 'score_map_range_0_1', f"min={score_stats['min']:.4f} max={score_stats['max']:.4f}")
    add(0.05 <= score_stats['valid_fraction'] <= 1.0, 'score_map_valid_fraction', f"valid={score_stats['valid_fraction']:.3f} (fill/nodata masked)")

    # --- validation against known workings
    workings_lats, workings_lons, workings_crs = _load_working_points(workings_path)
    add(len(workings_lats) > 0, 'known_workings_loaded', f'count={len(workings_lats)} crs={workings_crs}')

    working_scores = _sample_score_at_points(score, transform, crs, workings_lats, workings_lons)
    ws_valid = working_scores[np.isfinite(working_scores)]
    unscorable = int(len(working_scores) - len(ws_valid))
    add(len(ws_valid) >= 0.5 * max(1, len(working_scores)), 'workings_scorable_fraction',
        f'{len(ws_valid)}/{len(working_scores)} workings on valid satellite data ({unscorable} on masked/no-data pixels)')

    # distance from workings to detected zone pixels (geometry-aware, not centroid-only)
    summary_obj = json.loads(summary_path.read_text(encoding='utf-8')) if summary_path.exists() else {}
    nearest_det_km, zone_working_km = _zone_working_distances_km(
        det, score, transform, crs, summary_obj, workings_lats, workings_lons,
    )
    nearest_work_km_for_det = (
        np.nanmin(zone_working_km, axis=0) if zone_working_km.size else np.array([])
    )

    # lift / capture curve using known working locations (hold-out proxy)
    capture = {}
    auc_proxy = None
    if len(ws_valid) > 0 and len(score_valid) > 0:
        # AUC proxy: P(score at random working > score at random background pixel)
        rng = np.random.default_rng(42)
        bg_sample = rng.choice(score_valid, size=min(20000, len(score_valid)), replace=False)
        w_sample = ws_valid
        # Mann-Whitney U style AUC
        # rank all
        combined = np.concatenate([w_sample, bg_sample])
        labels = np.concatenate([np.ones(len(w_sample)), np.zeros(len(bg_sample))])
        order = np.argsort(combined)
        ranks = np.empty_like(order, dtype=float)
        ranks[order] = np.arange(1, len(combined) + 1)
        n_pos = len(w_sample)
        n_neg = len(bg_sample)
        auc_proxy = float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))

        for pct in (1, 5, 10, 20):
            thr = float(np.nanquantile(score, 1 - pct / 100))
            captured = float((w_sample >= thr).mean())
            capture[f'top_{pct}pct'] = {
                'threshold': thr,
                'workings_captured_pct': round(captured * 100, 2),
                'lift_vs_random': round(captured / (pct / 100), 3),
            }

    # per-detection evidence
    if len(det) > 0:
        det = det.copy()
        det['nearest_working_km'] = np.round(nearest_work_km_for_det, 3)
        det['evidence_status'] = np.where(
            det['nearest_working_km'] <= 2.0, 'Near known working (<=2 km)',
            np.where(det['nearest_working_km'] <= 5.0, 'Moderately near working (2-5 km)', 'New-area detection (>5 km)')
        )

    detection_evidence = {
        'known_workings_count': int(len(workings_lats)),
        'scorable_workings_count': int(len(ws_valid)),
        'workings_unscorable_no_data': unscorable,
        'working_score_samples': int(len(ws_valid)),
        'capture_denominator': int(len(ws_valid)),
        'working_score_mean': float(np.nanmean(ws_valid)) if len(ws_valid) else None,
        'working_score_median': float(np.nanmedian(ws_valid)) if len(ws_valid) else None,
        'background_score_mean': float(np.nanmean(score)),
        'score_lift_at_workings': float(np.nanmean(ws_valid) / np.nanmean(score)) if len(ws_valid) and np.nanmean(score) > 0 else None,
        'auc_proxy_workings_vs_background': auc_proxy,
        'capture_curve': capture,
        'workings_within_2km_of_any_detection': int(np.sum(nearest_det_km <= 2.0)) if len(nearest_det_km) else 0,
        'workings_within_5km_of_any_detection': int(np.sum(nearest_det_km <= 5.0)) if len(nearest_det_km) else 0,
        'mean_nearest_detection_km_from_workings': float(np.nanmean(nearest_det_km)) if len(nearest_det_km) else None,
        'detections_near_known_working_2km': int((nearest_work_km_for_det <= 2.0).sum()) if len(nearest_work_km_for_det) else 0,
        'detections_new_area_gt5km': int((nearest_work_km_for_det > 5.0).sum()) if len(nearest_work_km_for_det) else 0,
        'detection_distance_method': 'minimum distance from zone pixels to workings (per-detection values capped at 6 km)',
    }

    # checks based on evidence
    if auc_proxy is not None:
        add(auc_proxy >= 0.6, 'auc_proxy_above_0_60', f'auc_proxy={auc_proxy:.4f} (workings vs background)')
    if capture.get('top_5pct'):
        add(capture['top_5pct']['lift_vs_random'] >= 1.0, 'top5pct_lift_ge_1', f"lift={capture['top_5pct']['lift_vs_random']}")
    if detection_evidence['score_lift_at_workings'] is not None:
        add(detection_evidence['score_lift_at_workings'] >= 1.0, 'working_score_lift_ge_1', f"lift={detection_evidence['score_lift_at_workings']:.3f}")

    # model baseline metrics (if present)
    model_metrics = {}
    if model_metrics_path.exists():
        model_metrics = json.loads(model_metrics_path.read_text(encoding='utf-8'))
        add(model_metrics.get('roc_auc', 0) >= 0.7, 'model_baseline_roc_auc_ge_0_70', f"roc_auc={model_metrics.get('roc_auc')}")
        add(model_metrics.get('precision', 0) >= 0.5, 'model_baseline_precision_ge_0_50', f"precision={model_metrics.get('precision')}")
        add(model_metrics.get('accuracy', 0) >= 0.6, 'model_baseline_accuracy_ge_0_60', f"accuracy={model_metrics.get('accuracy')}")

    passed = sum(1 for c in checks if c.passed)
    failed = sum(1 for c in checks if not c.passed)

    report = {
        'engine': 'RIE Mineral Detection Engine - Validation Report',
        'timestamp_utc': datetime.now(timezone.utc).isoformat(),
        'config': str(config_path),
        'overall_pass': failed == 0,
        'checks_passed': passed,
        'checks_failed': failed,
        'checks_total': len(checks),
        'checks': [asdict(c) for c in checks],
        'score_stats': score_stats,
        'detection_evidence': detection_evidence,
        'model_baseline_metrics': model_metrics,
        'detections_count': int(len(det)),
        'notes': [
            'This validates the prototype detection outputs against known copper workings (NGDR) and basic QA checks.',
            'AUC proxy compares model scores at known-working locations vs random background pixels (not a strict independent discovery test).',
            'Known workings were used as training/reference evidence in the baseline workflow; use independent field data for true external validation.',
            'Distances between detected zones and workings use the zone footprint, not centroids; per-detection values are capped at 6 km.',
        ],
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / 'validation_report.json'
    report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')

    # per-detection evidence csv
    if len(det) > 0:
        ev_cols = ['target_id','mineral_label','confidence','score_mean','score_max','centroid_lat','centroid_lon','area_ha','nearest_working_km','evidence_status']
        ev_cols = [c for c in ev_cols if c in det.columns]
        det[ev_cols].to_csv(out_dir / 'detection_evidence.csv', index=False)

    # checks csv
    pd.DataFrame([asdict(c) for c in checks]).to_csv(out_dir / 'validation_checks.csv', index=False)

    # save a small validation plot
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=140)

        # score distribution
        ax = axes[0]
        ax.hist(score_valid, bins=60, color='#4c78a8', alpha=0.7, label='All pixels')
        if len(ws_valid):
            ax.hist(ws_valid, bins=30, color='#f58518', alpha=0.7, label='Known workings (sampled)')
        ax.set_title('Score distribution')
        ax.set_xlabel('Prospectivity score')
        ax.set_ylabel('Count')
        ax.legend(fontsize=8)

        # capture curve
        ax = axes[1]
        if capture:
            xs = [1,5,10,20]
            ys = [capture[f'top_{p}pct']['workings_captured_pct'] for p in xs]
            ax.plot(xs, ys, marker='o', color='#e45756', label='RIE capture')
            ax.plot(xs, xs, '--', color='gray', label='Random')
            ax.set_title(f'Workings capture curve (AUC proxy={auc_proxy:.3f})' if auc_proxy is not None else 'Workings capture curve')
            ax.set_xlabel('Top area flagged (%)')
            ax.set_ylabel('Known workings captured (%)')
            ax.set_ylim(0, 100)
            ax.legend(fontsize=8)
        else:
            ax.text(0.5,0.5,'No capture data', ha='center', va='center')
            ax.axis('off')

        plt.tight_layout()
        fig.savefig(out_dir / 'validation_plot.png', bbox_inches='tight')
        plt.close(fig)
        report['outputs'] = {
            'report_json': str(report_path),
            'checks_csv': str(out_dir / 'validation_checks.csv'),
            'evidence_csv': str(out_dir / 'detection_evidence.csv'),
            'plot_png': str(out_dir / 'validation_plot.png'),
        }
        report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    except Exception as e:
        report['plot_error'] = str(e)
        report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')

    return report
