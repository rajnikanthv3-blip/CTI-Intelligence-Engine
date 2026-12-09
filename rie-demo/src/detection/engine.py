from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import rasterio
from rasterio.features import shapes as _shapes
from rasterio.transform import xy
from rasterio.warp import transform as _warp_transform
from rasterio.warp import transform_geom as _transform_geom


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Detection:
    target_id: str
    mineral_label: str
    confidence: str
    score_mean: float
    score_max: float
    score_median: float
    score_std: float
    score_p10: float
    score_p90: float
    pixel_count: int
    area_ha: float
    centroid_lat: float
    centroid_lon: float
    bbox_min_lon: float
    bbox_min_lat: float
    bbox_max_lon: float
    bbox_max_lat: float
    status: str

    def to_dict(self) -> Dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_yaml(path: Path) -> Dict:
    import yaml

    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _read_raster(path: Path, band: int = 1) -> Tuple[np.ndarray, rasterio.Affine, object, Optional[float]]:
    with rasterio.open(path) as src:
        arr = src.read(band).astype("float32")
        nodata = src.nodata
        transform = src.transform
        crs = src.crs
    if nodata is not None:
        arr = np.where(arr == nodata, np.nan, arr)
    return arr, transform, crs, nodata


def _read_feature_stack(path: Path, metadata_path: Optional[Path] = None) -> Tuple[np.ndarray, List[str], rasterio.Affine, object]:
    with rasterio.open(path) as src:
        data = src.read().astype("float32")  # (bands, rows, cols)
        descriptions = list(src.descriptions)
        transform = src.transform
        crs = src.crs
        nodata = src.nodata

    if nodata is not None:
        data = np.where(data == nodata, np.nan, data)

    # Resolve band names
    names: List[str] = []
    if metadata_path and metadata_path.exists():
        meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        names = list(meta.get("features", []))

    # Fallback to raster descriptions if valid
    if len(names) != data.shape[0]:
        if all(d for d in descriptions) and len(descriptions) == data.shape[0]:
            names = [str(d) for d in descriptions]
        else:
            names = [f"band_{i+1}" for i in range(data.shape[0])]

    return data, names, transform, crs


def _components(mask: np.ndarray) -> Tuple[np.ndarray, int]:
    """Label 8-connected components. Uses scipy if available (fast), else slow fallback."""
    try:
        from scipy import ndimage

        structure = np.ones((3, 3), dtype=np.uint8)
        labels, n = ndimage.label(mask.astype(np.uint8), structure=structure)
        return labels.astype(np.int32), int(n)
    except Exception:
        # Fallback: small-mask only (slow for large masks)
        labels = np.zeros(mask.shape, dtype=np.int32)
        n = 0
        rows, cols = np.nonzero(mask)
        for r0, c0 in zip(rows.tolist(), cols.tolist()):
            if labels[r0, c0] != 0:
                continue
            n += 1
            labels[r0, c0] = n
            stack = [(r0, c0)]
            while stack:
                r, c = stack.pop()
                rmin = max(0, r - 1)
                rmax = min(mask.shape[0] - 1, r + 1)
                cmin = max(0, c - 1)
                cmax = min(mask.shape[1] - 1, c + 1)
                for rr in range(rmin, rmax + 1):
                    for cc in range(cmin, cmax + 1):
                        if mask[rr, cc] and labels[rr, cc] == 0:
                            labels[rr, cc] = n
                            stack.append((rr, cc))
        return labels, n


def _pixel_area_ha(transform: rasterio.Affine) -> float:
    # transform.a = pixel width, transform.e = pixel height (negative for north-up)
    return abs(transform.a * transform.e) / 10000.0


def _pixel_to_lonlat(transform: rasterio.Affine, rows: np.ndarray, cols: np.ndarray, crs) -> Tuple[np.ndarray, np.ndarray]:
    xs, ys = rasterio.transform.xy(transform, rows, cols, offset="center")
    xs = np.array(xs, dtype=float)
    ys = np.array(ys, dtype=float)
    # If projected CRS, convert to EPSG:4326 for reporting
    if crs is not None and getattr(crs, "is_projected", False):
        from rasterio.warp import transform as warp_transform

        lons, lats = warp_transform(crs, "EPSG:4326", xs.tolist(), ys.tolist())
        return np.array(lats), np.array(lons)
    # Assume already lon/lat
    return ys, xs


def _confidence_from_score(score: float) -> str:
    if score >= 0.85:
        return "High"
    if score >= 0.65:
        return "Medium"
    return "Low"


def _status_from_score(score: float) -> str:
    if score >= 0.85:
        return "Priority detection"
    if score >= 0.65:
        return "Secondary detection"
    return "Low-confidence detection"


def _score_distribution(vals: np.ndarray) -> Dict[str, float]:
    """Robust within-zone score summary (median, spread, 10th/90th percentiles)."""
    vals = np.asarray(vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return {"score_median": 0.0, "score_std": 0.0, "score_p10": 0.0, "score_p90": 0.0}
    p10, p90 = np.percentile(vals, [10, 90])
    return {
        "score_median": round(float(np.median(vals)), 6),
        "score_std": round(float(np.std(vals)), 6),
        "score_p10": round(float(p10), 6),
        "score_p90": round(float(p90), 6),
    }


# ---------------------------------------------------------------------------
# Core engine
# ---------------------------------------------------------------------------

class MineralDetectionEngine:
    """Satellite-driven mineral prospectivity detection engine (prototype).

    It produces mineral detections with an identity label and confidence score.
    For this prototype the label is configured (e.g. copper-associated alteration)
    and the score comes from a prospectivity model/map.
    """

    def __init__(self, config: Dict, root: Optional[Path] = None):
        self.config = config
        self.root = Path(root) if root else Path.cwd()
        det_cfg = config.get("detection", {}) or {}
        self.icfg = config.get("input", {}) or {}
        self.ocfg = config.get("output", {}) or {}

        # thresholds
        self.quantile = float(det_cfg.get("score_threshold_quantile", 0.95))
        self.min_pixels = int(det_cfg.get("min_zone_pixels", 4))
        self.max_targets = int(det_cfg.get("max_targets", 20))
        self.ranking_strategy = str(det_cfg.get("ranking_strategy", "mean_score"))
        self.mineral_label = str(det_cfg.get("mineral_label", "Mineral prospectivity (prototype)"))
        self.background_label = str(det_cfg.get("background_label", "Background / low prospectivity"))

    def _resolve(self, p: Optional[str]) -> Optional[Path]:
        if not p:
            return None
        pp = Path(p)
        if not pp.is_absolute():
            pp = self.root / pp
        return pp

    def load_score_map(self) -> Tuple[np.ndarray, rasterio.Affine, object, str]:
        """Load prospectivity score map. Prefers precomputed map, else computes from model."""
        precomputed = self._resolve(self.icfg.get("prospectivity_map"))
        if precomputed and precomputed.exists():
            arr, transform, crs, _ = _read_raster(precomputed, band=1)
            score = np.clip(arr, 0, 1).astype("float32")
            score[~np.isfinite(arr)] = np.nan
            return score, transform, crs, f"precomputed:{precomputed}"

        # Compute from model + feature stack
        model_path = self._resolve(self.icfg.get("model_path"))
        stack_path = self._resolve(self.icfg.get("feature_stack"))
        meta_path = self._resolve(self.icfg.get("feature_metadata"))

        if not model_path or not model_path.exists():
            raise FileNotFoundError(
                "No prospectivity map found and model_path is missing. "
                f"Checked prospectivity_map={precomputed}, model_path={model_path}"
            )
        if not stack_path or not stack_path.exists():
            raise FileNotFoundError(f"Feature stack not found: {stack_path}")

        import joblib

        model = joblib.load(model_path)
        data, names, transform, crs = _read_feature_stack(stack_path, meta_path)

        # data shape: (bands, rows, cols)
        bands, rows, cols = data.shape
        # reorder/select features to match model if possible
        model_features = list(getattr(model, "feature_names_in_", names))
        name_to_idx = {n: i for i, n in enumerate(names)}
        missing = [n for n in model_features if n not in name_to_idx]
        if missing:
            raise ValueError(
                f"Feature stack is missing features required by model: {missing}. "
                f"Available: {names}"
            )
        idxs = [name_to_idx[n] for n in model_features]
        feat = np.stack([data[i] for i in idxs], axis=0)  # (n_features, rows, cols)

        # Flatten valid pixels
        flat = feat.reshape(len(model_features), -1).T  # (n, n_features)
        valid = np.all(np.isfinite(flat), axis=1)
        probs = np.full(flat.shape[0], np.nan, dtype="float32")
        if np.any(valid):
            # RandomForestClassifier: probability of positive class (1)
            pred = model.predict_proba(flat[valid])
            if pred.shape[1] == 2:
                probs[valid] = pred[:, 1].astype("float32")
            else:
                probs[valid] = pred.max(axis=1).astype("float32")

        score = probs.reshape(rows, cols)
        return score, transform, crs, f"model:{model_path}"

    def detect(self) -> Dict:
        score, transform, crs, source = self.load_score_map()

        valid = np.isfinite(score)
        if not np.any(valid):
            raise ValueError("Score map contains no valid pixels.")

        threshold = float(np.nanquantile(score, self.quantile))
        mask = valid & (score >= threshold)
        labels, n_components = _components(mask)

        px_ha = _pixel_area_ha(transform)
        detections: List[Detection] = []

        # Use scipy.ndimage for fast per-component stats when available
        try:
            from scipy import ndimage as _nd
            use_scipy = True
        except Exception:
            use_scipy = False

        if use_scipy and n_components > 0:
            index = np.arange(1, n_components + 1)
            counts = _nd.sum(np.ones_like(score, dtype=np.int32), labels, index=index)
            sums = _nd.sum(np.where(mask, score, 0.0), labels, index=index)
            maxs = _nd.maximum(np.where(mask, score, -np.inf), labels, index=index)
            # centroids (row, col)
            # weighted centroid via center_of_mass on score*mask per label
            weights = np.where(mask, score, 0.0).astype(float)
            coms = _nd.center_of_mass(weights, labels, index=index)
            # bounding boxes via find_objects
            slices = _nd.find_objects(labels)
            for i, k in enumerate(index.tolist()):
                count = int(counts[i])
                if count < self.min_pixels:
                    continue
                mean_score = float(sums[i] / max(count, 1))
                max_score = float(maxs[i])
                r_cent, c_cent = coms[i]
                sl = slices[i]
                if sl is None:
                    continue
                dist = _score_distribution(score[sl][labels[sl] == k])
                r0, r1 = int(sl[0].start), int(sl[0].stop)
                c0, c1 = int(sl[1].start), int(sl[1].stop)

                xs = []
                ys = []
                for row, col in [(r0, c0), (r0, c1), (r1, c0), (r1, c1)]:
                    x, y = xy(transform, row, col, offset="ul")
                    xs.append(x)
                    ys.append(y)
                cx, cy = xy(transform, float(r_cent), float(c_cent), offset="center")

                if crs is not None and getattr(crs, "is_projected", False):
                    from rasterio.warp import transform as warp_transform

                    (clon,), (clat,) = warp_transform(crs, "EPSG:4326", [cx], [cy])
                    lons, lats = warp_transform(crs, "EPSG:4326", xs, ys)
                else:
                    clon, clat = cx, cy
                    lons, lats = xs, ys

                detections.append(Detection(
                    target_id="",
                    mineral_label=self.mineral_label,
                    confidence=_confidence_from_score(mean_score),
                    score_mean=round(mean_score, 6),
                    score_max=round(max_score, 6),
                    **dist,
                    pixel_count=count,
                    area_ha=round(count * px_ha, 4),
                    centroid_lat=round(float(clat), 6),
                    centroid_lon=round(float(clon), 6),
                    bbox_min_lon=round(float(min(lons)), 6),
                    bbox_min_lat=round(float(min(lats)), 6),
                    bbox_max_lon=round(float(max(lons)), 6),
                    bbox_max_lat=round(float(max(lats)), 6),
                    status=_status_from_score(mean_score),
                ))
        else:
            # fallback per-component loop (only practical for small n)
            for k in range(1, n_components + 1):
                comp = labels == k
                count = int(comp.sum())
                if count < self.min_pixels:
                    continue
                rr, cc = np.nonzero(comp)
                vals = score[comp]
                mean_score = float(np.nanmean(vals))
                max_score = float(np.nanmax(vals))
                dist = _score_distribution(vals)
                w = vals.astype(float)
                wsum = w.sum() if w.sum() > 0 else float(len(w))
                r_cent = float(np.average(rr, weights=w))
                c_cent = float(np.average(cc, weights=w))
                r0, r1 = int(rr.min()), int(rr.max()) + 1
                c0, c1 = int(cc.min()), int(cc.max()) + 1
                xs, ys = [], []
                for row, col in [(r0, c0), (r0, c1), (r1, c0), (r1, c1)]:
                    x, y = xy(transform, row, col, offset="ul")
                    xs.append(x); ys.append(y)
                cx, cy = xy(transform, r_cent, c_cent, offset="center")
                if crs is not None and getattr(crs, "is_projected", False):
                    from rasterio.warp import transform as warp_transform
                    (clon,), (clat,) = warp_transform(crs, "EPSG:4326", [cx], [cy])
                    lons, lats = warp_transform(crs, "EPSG:4326", xs, ys)
                else:
                    clon, clat = cx, cy
                    lons, lats = xs, ys
                detections.append(Detection(
                    target_id="", mineral_label=self.mineral_label,
                    confidence=_confidence_from_score(mean_score),
                    score_mean=round(mean_score, 6), score_max=round(max_score, 6),
                    **dist,
                    pixel_count=count, area_ha=round(count * px_ha, 4),
                    centroid_lat=round(float(clat), 6), centroid_lon=round(float(clon), 6),
                    bbox_min_lon=round(float(min(lons)), 6), bbox_min_lat=round(float(min(lats)), 6),
                    bbox_max_lon=round(float(max(lons)), 6), bbox_max_lat=round(float(max(lats)), 6),
                    status=_status_from_score(mean_score),
                ))

        # Sort and rank. The default mean-score rule favours tiny specks; area-aware
        # strategies select coherent zones instead (see robustness diagnostics).
        def _rank_key(d: Detection):
            if self.ranking_strategy == "area":
                primary = d.area_ha
            elif self.ranking_strategy == "sqrt_area_x_mean":
                primary = float(np.sqrt(max(d.area_ha, 0.0))) * d.score_mean
            elif self.ranking_strategy == "mean_score":
                primary = d.score_mean
            else:  # area_x_mean
                primary = d.area_ha * d.score_mean
            return (-primary, -d.score_mean, -d.score_max, -d.pixel_count)

        detections.sort(key=_rank_key)
        detections = detections[: self.max_targets]
        for i, det in enumerate(detections, start=1):
            det.target_id = f"RIE-DET-{i:02d}"

        summary = {
            "engine": "RIE Mineral Detection Engine (prototype)",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "source": source,
            "mineral_label": self.mineral_label,
            "score_threshold_quantile": self.quantile,
            "score_threshold_value": threshold,
            "min_zone_pixels": self.min_pixels,
            "ranking_strategy": self.ranking_strategy,
            "total_detections": len(detections),
            "confidence_breakdown": {
                "High": sum(1 for d in detections if d.confidence == "High"),
                "Medium": sum(1 for d in detections if d.confidence == "Medium"),
                "Low": sum(1 for d in detections if d.confidence == "Low"),
            },
            "score_stats": {
                "valid_pixels": int(valid.sum()),
                "min": float(np.nanmin(score)),
                "max": float(np.nanmax(score)),
                "mean": float(np.nanmean(score)),
                "p95": float(np.nanquantile(score, 0.95)),
            },
            "crs": str(crs),
            "note": (
                "Prototype detection output. Scores indicate model-derived prospectivity "
                "based on satellite spectral features; they are not confirmation of a deposit."
            ),
        }

        return {
            "detections": detections,
            "summary": summary,
            "score": score,
            "transform": transform,
            "crs": crs,
        }

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def export(self, result: Dict) -> Dict[str, str]:
        out_dir = self._resolve(self.ocfg.get("directory", "outputs/detections"))
        assert out_dir is not None
        _ensure_dir(out_dir)

        detections: List[Detection] = result["detections"]
        summary: Dict = result["summary"]

        # CSV
        csv_path = out_dir / self.ocfg.get("targets_csv", "mineral_detections.csv")
        rows = [d.to_dict() for d in detections]
        pd.DataFrame(rows).to_csv(csv_path, index=False)

        # GeoJSON (centroid points + bbox polygons)
        features = []
        for d in detections:
            props = d.to_dict()
            # point feature
            features.append(
                {
                    "type": "Feature",
                    "geometry": {
                        "type": "Point",
                        "coordinates": [d.centroid_lon, d.centroid_lat],
                    },
                    "properties": {**props, "geometry_type": "centroid"},
                }
            )
            # bbox polygon
            features.append(
                {
                    "type": "Feature",
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [
                            [
                                [d.bbox_min_lon, d.bbox_min_lat],
                                [d.bbox_max_lon, d.bbox_min_lat],
                                [d.bbox_max_lon, d.bbox_max_lat],
                                [d.bbox_min_lon, d.bbox_max_lat],
                                [d.bbox_min_lon, d.bbox_min_lat],
                            ]
                        ],
                    },
                    "properties": {**props, "geometry_type": "bbox"},
                }
            )

        geojson = {
            "type": "FeatureCollection",
            "name": "rie_mineral_detections",
            "crs": {"type": "name", "properties": {"name": "EPSG:4326"}},
            "features": features,
        }
        geojson_path = out_dir / self.ocfg.get("targets_geojson", "mineral_detections.geojson")
        geojson_path.write_text(json.dumps(geojson, indent=2), encoding="utf-8")

        # True zone polygons (actual connected-component footprints, simplified)
        zones_path = out_dir / self.ocfg.get("zones_geojson", "mineral_detection_zones.geojson")
        try:
            self._write_zone_polygons(result, detections, zones_path)
        except Exception as exc:  # polygon export is additive; never fail the run for it
            summary["zone_polygon_export_error"] = str(exc)
            zones_path = None

        # Summary JSON
        summary_path = out_dir / self.ocfg.get("summary_json", "detection_summary.json")
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        # Overlay PNG (lightweight static preview)
        overlay_path = out_dir / self.ocfg.get("overlay_png", "detection_overlay.png")
        self._save_overlay(result, overlay_path)

        return {
            "csv": str(csv_path),
            "geojson": str(geojson_path),
            "zones_geojson": str(zones_path) if zones_path is not None else "",
            "summary": str(summary_path),
            "overlay": str(overlay_path),
        }

    def _write_zone_polygons(self, result: Dict, detections: List[Detection], path: Path) -> None:
        """Write one true polygon per detected zone (not a bounding box)."""
        from shapely.geometry import mapping, shape
        from shapely.ops import unary_union
        from shapely.validation import make_valid

        score = result["score"]
        transform = result["transform"]
        crs = result["crs"]
        summary = result["summary"]
        threshold = float(summary["score_threshold_value"])
        mask = np.isfinite(score) & (score >= threshold)
        labels, _ = _components(mask)
        h, w = labels.shape

        lons = [d.centroid_lon for d in detections]
        lats = [d.centroid_lat for d in detections]
        if crs is not None and str(crs).upper() not in ("EPSG:4326", "WGS84"):
            xs, ys = _warp_transform("EPSG:4326", crs, lons, lats)
        else:
            xs, ys = lons, lats
        inv = ~transform
        cols, rows = inv * (np.asarray(xs, dtype=float), np.asarray(ys, dtype=float))

        label_for: Dict[int, Detection] = {}
        for d, row, col in zip(detections, rows, cols):
            ri, ci = int(np.floor(row)), int(np.floor(col))
            lbl = int(labels[ri, ci]) if (0 <= ri < h and 0 <= ci < w) else 0
            if lbl == 0 and 0 <= ri < h and 0 <= ci < w:
                window = labels[max(0, ri - 8):min(h, ri + 9), max(0, ci - 8):min(w, ci + 9)]
                vals = window[window > 0]
                if vals.size:
                    lbl = int(np.bincount(vals.ravel()).argmax())
            if lbl > 0:
                label_for[lbl] = d
        if not label_for:
            raise ValueError("no component labels matched the exported detections")

        keep = set(label_for)
        geoms: Dict[int, object] = {}
        for geom, val in _shapes(
            labels.astype("int32"),
            mask=np.isin(labels, list(keep)),
            transform=transform,
            connectivity=8,
        ):
            lbl = int(val)
            g = shape(geom)
            geoms[lbl] = g if lbl not in geoms else unary_union([geoms[lbl], g])

        features = []
        for lbl, d in label_for.items():
            g = geoms.get(lbl)
            if g is None or g.is_empty:
                continue
            if crs is not None and getattr(crs, "is_projected", False):
                g = make_valid(g)
                g = g.simplify(5.0, preserve_topology=True)
                geom84 = _transform_geom(crs, "EPSG:4326", mapping(g))
                g84 = shape(geom84)
                if not g84.is_valid:
                    geom84 = mapping(make_valid(g84))
            else:
                geom84 = mapping(make_valid(g))
            features.append({
                "type": "Feature",
                "geometry": geom84,
                "properties": {**d.to_dict(), "geometry_type": "zone_polygon"},
            })
        if not features:
            raise ValueError("polygonisation produced no features")

        fc = {
            "type": "FeatureCollection",
            "name": "rie_detection_zones",
            "crs": {"type": "name", "properties": {"name": "EPSG:4326"}},
            "features": features,
        }
        path.write_text(json.dumps(fc, separators=(",", ":")), encoding="utf-8")
        summary["zone_polygon_count"] = len(features)

    def _save_overlay(self, result: Dict, path: Path) -> None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        score = result["score"]
        detections: List[Detection] = result["detections"]
        transform = result["transform"]

        # Downsample for a small preview
        max_dim = 1200
        step = max(1, max(score.shape) // max_dim)
        view = score[::step, ::step]

        fig, ax = plt.subplots(figsize=(10, 8), dpi=150)
        im = ax.imshow(
            view,
            cmap="inferno",
            vmin=0,
            vmax=1,
            extent=None,
        )
        cbar = plt.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
        cbar.set_label("Prospectivity score (0-1)")

        # Plot detections
        if detections and result.get("crs") is not None:
            crs = result["crs"]
            from rasterio.warp import transform as warp_transform

            lons = [d.centroid_lon for d in detections]
            lats = [d.centroid_lat for d in detections]
            if getattr(crs, "is_projected", False):
                xs, ys = warp_transform("EPSG:4326", crs, lons, lats)
            else:
                xs, ys = lons, lats
            inv = ~transform
            cols_px = []
            rows_px = []
            for x, y in zip(xs, ys):
                c, r = inv * (x, y)
                cols_px.append(c / step)
                rows_px.append(r / step)
            ax.scatter(cols_px, rows_px, s=30, marker="*", c="cyan", edgecolors="black", linewidths=0.4, label="Detection")
            for det, cpx, rpx in zip(detections, cols_px, rows_px):
                ax.text(cpx + 3, rpx - 3, det.target_id.replace("RIE-DET-", "D"), color="white", fontsize=5)
            ax.legend(loc="upper right", fontsize=7)

        ax.set_title(f"RIE Mineral Detections ({len(detections)}) - {self.mineral_label}")
        ax.set_xlabel("Pixel column (downsampled)")
        ax.set_ylabel("Pixel row (downsampled)")
        plt.tight_layout()
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)


def run_from_config(config_path: Path, root: Optional[Path] = None) -> Dict:
    config = _load_yaml(config_path)
    engine = MineralDetectionEngine(config, root=root or config_path.resolve().parent.parent)
    result = engine.detect()
    outputs = engine.export(result)
    result["outputs"] = outputs
    return result
