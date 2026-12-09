import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs_version
import rasterio
from rasterio.transform import xy
import streamlit as st
import streamlit.components.v1 as components

# RIE - Full Mineral Intelligence Dashboard (Khetri Copper, Rajasthan)
# Run: streamlit run app/rie_full_dashboard.py

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.viz.globe import build_globe_figure, load_rings, terrain_aspect  # noqa: E402

# Deployment mode: set RIE_DEPLOY_MODE=readonly on hosted instances to hide the
# pipeline buttons (they write to outputs/ and need the raw feature stack).
DEPLOY_MODE = os.environ.get("RIE_DEPLOY_MODE", "").strip().lower()
READ_ONLY = DEPLOY_MODE in {"readonly", "read-only", "demo", "public"} or (ROOT / ".readonly").exists()

CONFIG_PATH = ROOT / 'config' / 'detection.yaml'
PROSPECTIVITY_TIF = ROOT / 'outputs' / 'maps' / 'rie_khetri_satellite_prospectivity.tif'
DEM_TIF = ROOT / 'data/processed/khetri_dem.tif'
DETECTIONS_CSV = ROOT / 'outputs/detections/mineral_detections.csv'
DETECTION_SUMMARY = ROOT / 'outputs/detections/detection_summary.json'
DETECTION_GEOJSON = ROOT / 'outputs/detections/mineral_detections.geojson'
DETECTION_ZONES = ROOT / 'outputs/detections/mineral_detection_zones.geojson'
VALIDATION_JSON = ROOT / 'outputs/detections/validation_report.json'
ROBUSTNESS_JSON = ROOT / 'outputs/robustness/robustness_report.json'
STATS_JSON = ROOT / 'outputs/statistics/statistics_report.json'
STATS_PLOT = ROOT / 'outputs/statistics/statistics_plot.png'
STATS_DECAY = ROOT / 'outputs/statistics/distance_decay.csv'
STATS_LOCAL = ROOT / 'outputs/statistics/local_enrichment_rings.csv'
STATS_LOCAL_BY_WORK = ROOT / 'outputs/statistics/local_enrichment_by_working.csv'
STATS_BOOT = ROOT / 'outputs/statistics/bootstrap_ci.csv'
STATS_NULL = ROOT / 'outputs/statistics/spatial_null_distribution.csv'
STATS_BENCH = ROOT / 'outputs/statistics/model_benchmark.csv'
STATS_BENCH_PAIRED = ROOT / 'outputs/statistics/model_benchmark_paired_tests.csv'
STATS_FEATIMP = ROOT / 'outputs/statistics/feature_permutation_importance.csv'
STATS_CALIB = ROOT / 'outputs/statistics/calibration_reliability.csv'
STATS_UNC_WORK = ROOT / 'outputs/statistics/uncertainty_by_working.csv'
STATS_UNC_DET = ROOT / 'outputs/statistics/uncertainty_by_detection.csv'
SPEC_PDF = ROOT / 'docs/RIE_Technical_Specification.pdf'
LANG_PDF = ROOT / 'docs/RIE_Languages_Algorithms.pdf'
VALIDATION_PLOT = ROOT / 'outputs/detections/validation_plot.png'
VALIDATION_CHECKS = ROOT / 'outputs/detections/validation_checks.csv'
VALIDATION_EVIDENCE = ROOT / 'outputs/detections/detection_evidence.csv'
MODEL_METRICS = ROOT / 'outputs/reports/rie_khetri_satellite_rf_spatial_baseline_metrics.json'
FEATURE_META = ROOT / 'data/features/satellite/sentinel2_feature_metadata.json'
EVIDENCE_SUMMARY = ROOT / 'data/processed/ngdr/ngdr_evidence_summary.csv'
TARGETS_CSV = ROOT / 'outputs/targets/rie_khetri_final_target_summary.csv'

st.set_page_config(page_title='RIE | Copper Mineral Intelligence - Khetri', layout='wide')

st.markdown('''
<style>
.big {font-size: 40px; font-weight: 800; margin-bottom: 0;}
.sub {font-size: 16px; color: #9aa4b2; margin-bottom: 18px;}
.card {padding: 14px 16px; border-radius: 10px; border: 1px solid #243447; background: #0f1722;}
.tag {color: #f6c343; font-size: 0.75rem; letter-spacing: .08em;}
.small {color:#9aa4b2; font-size:0.85rem;}
</style>
''', unsafe_allow_html=True)

SCALE = [[0, '#0b1220'], [0.35, '#1d2a3a'], [0.55, '#2e6b5a'], [0.7, '#f6c343'], [0.85, '#f57c00'], [1.0, '#ff2d2d']]

# Offline-friendly satellite basemap (Esri World Imagery + place labels).
# OpenStreetMap's public tile server blocks dashboard-style use, so we do not use it.
SATELLITE_STYLE = {
    'version': 8,
    'sources': {
        'imagery': {
            'type': 'raster',
            'tiles': ['https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}'],
            'tileSize': 256,
            'attribution': 'Imagery (c) Esri, Maxar, Earthstar Geographics',
        },
        'labels': {
            'type': 'raster',
            'tiles': ['https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}'],
            'tileSize': 256,
            'attribution': 'Labels (c) Esri',
        },
    },
    'layers': [
        {'id': 'imagery', 'type': 'raster', 'source': 'imagery', 'minzoom': 0, 'maxzoom': 19},
        {'id': 'labels', 'type': 'raster', 'source': 'labels', 'minzoom': 0, 'maxzoom': 19,
         'paint': {'raster-opacity': 0.85}},
    ],
}


def load_yaml(path: Path):
    import yaml
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


@st.cache_data(show_spinner=False)
def load_json(path_str: str, mtime: float):
    p = Path(path_str)
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else {}


@st.cache_data(show_spinner=False)
def load_csv(path_str: str, mtime: float):
    p = Path(path_str)
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_zone_rings(path_str: str, mtime: float):
    """Flatten zone polygons into drawable rings (exterior + holes)."""
    p = Path(path_str)
    if not p.exists():
        return []
    gj = json.loads(p.read_text(encoding='utf-8'))
    rings = []
    for feat in gj.get('features', []):
        geom = feat.get('geometry') or {}
        gtype = geom.get('type')
        if gtype == 'Polygon':
            polys = [geom.get('coordinates', [])]
        elif gtype == 'MultiPolygon':
            polys = geom.get('coordinates', [])
        else:
            continue
        for poly in polys:
            for ring in poly:
                if len(ring) >= 3:
                    rings.append({
                        'target_id': (feat.get('properties') or {}).get('target_id'),
                        'lon': [pt[0] for pt in ring],
                        'lat': [pt[1] for pt in ring],
                    })
    return rings


@st.cache_data(show_spinner=False)
def load_prospectivity(path_str: str, mtime: float, max_dim: int = 380):
    with rasterio.open(path_str) as src:
        data = src.read(1).astype('float32')
        nodata = src.nodata
        transform = src.transform
        crs = src.crs
        bounds = src.bounds
        shape = src.shape
    if nodata is not None:
        data = np.where(data == nodata, np.nan, data)
    step = max(1, max(data.shape) // max_dim)
    view = data[::step, ::step]
    # build lat/lon grids for the downsampled view
    rows = np.arange(0, data.shape[0], step)[:view.shape[0]]
    cols = np.arange(0, data.shape[1], step)[:view.shape[1]]
    rr, cc = np.meshgrid(rows, cols, indexing='ij')
    xs, ys = rasterio.transform.xy(transform, rr.ravel(), cc.ravel(), offset='center')
    xs = np.array(xs, dtype=float)
    ys = np.array(ys, dtype=float)
    # convert to lat/lon if projected
    if crs is not None and getattr(crs, 'is_projected', False):
        from rasterio.warp import transform as warp_transform
        lons, lats = warp_transform(crs, 'EPSG:4326', xs.tolist(), ys.tolist())
        lons = np.array(lons).reshape(view.shape)
        lats = np.array(lats).reshape(view.shape)
    else:
        lons = xs.reshape(view.shape)
        lats = ys.reshape(view.shape)
    return {
        'score': view,
        'lons': lons,
        'lats': lats,
        'crs': str(crs),
        'bounds': bounds,
        'step': step,
        'full_shape': shape,
    }


@st.cache_data(show_spinner=False)
def load_dem_for_grid(dem_path: str, dem_mtime: float, lons: np.ndarray, lats: np.ndarray):
    # sample DEM (EPSG:4326) at lon/lat grid
    with rasterio.open(dem_path) as src:
        dem = src.read(1).astype('float32')
        nodata = src.nodata
        transform = src.transform
        dem_crs = src.crs
    if nodata is not None:
        dem = np.where(dem == nodata, np.nan, dem)
    # if dem is projected (not expected), transform points; but it's EPSG:4326
    flat_lon = lons.ravel()
    flat_lat = lats.ravel()
    if dem_crs is not None and str(dem_crs).upper() not in ('EPSG:4326', 'WGS84'):
        from rasterio.warp import transform as warp_transform
        flat_lon, flat_lat = warp_transform('EPSG:4326', dem_crs, flat_lon.tolist(), flat_lat.tolist())
        flat_lon = np.array(flat_lon); flat_lat = np.array(flat_lat)
    inv = ~transform
    cols_f, rows_f = inv * (flat_lon, flat_lat)
    r_idx = np.floor(rows_f).astype(int)
    c_idx = np.floor(cols_f).astype(int)
    h, w = dem.shape
    inside = (r_idx >= 0) & (r_idx < h) & (c_idx >= 0) & (c_idx < w)
    out = np.full(flat_lon.shape, np.nan, dtype='float32')
    if np.any(inside):
        out[inside] = dem[r_idx[inside], c_idx[inside]]
    out = out.reshape(lons.shape)
    # fill small gaps with nearest-ish local mean to avoid holes in 3D
    if np.isnan(out).any():
        valid = np.isfinite(out)
        if valid.any():
            fill = float(np.nanmedian(out))
            out = np.where(np.isfinite(out), out, fill)
    return out


@st.cache_data(show_spinner=False)
def load_land_rings(mtime: float):
    return load_rings(ROOT / 'data/reference/ne_110m_land.geojson')


@st.cache_data(show_spinner=False)
def load_india_rings(mtime: float):
    return load_rings(ROOT / 'data/reference/ne_110m_countries.geojson', iso_a3=['IND'])




def show_plotly(fig, height: int = 720):
    """Render a Plotly figure at an explicit pixel size measured from the container.

    Plotly 3D scenes keep the size they were first drawn at.  Streamlit creates the
    element narrow and then widens it, which leaves 3D scenes tiny.  Drawing into
    our own iframe with an explicit width fixes the WebGL viewport.
    """
    spec = fig.to_json()
    version = get_plotlyjs_version()
    html = f"""
<div id="rie-plot" style="width:100%;height:{height}px"></div>
<script src="https://cdn.plot.ly/plotly-{version}.min.js" charset="utf-8"></script>
<script>
(function() {{
  var spec = {spec};
  var el = document.getElementById('rie-plot');
  var timer = null;
  function draw() {{
    try {{
      var w = Math.max(300, Math.floor(el.clientWidth));
      var layout = Object.assign({{}}, spec.layout, {{ width: w, height: {height}, autosize: false }});
      Plotly.react(el, spec.data, layout, {{
        responsive: false, displayModeBar: true, displaylogo: false,
        scrollZoom: false
      }});
    }} catch (e) {{ console.error('plot render failed', e); }}
  }}
  draw();
  window.addEventListener('resize', function() {{
    clearTimeout(timer); timer = setTimeout(draw, 180);
  }});
  setTimeout(draw, 400);
  setTimeout(draw, 1200);
  setTimeout(draw, 2500);
}})();
</script>
"""
    components.html(html, height=height + 8, scrolling=False)

def run_engine():
    from src.detection.engine import run_from_config
    return run_from_config(CONFIG_PATH, root=ROOT)


def run_validation():
    from src.detection.validate import validate_detection_run
    return validate_detection_run(root=ROOT, config_path=CONFIG_PATH)


def run_robustness_analysis():
    from src.detection.robustness import run_robustness
    return run_robustness(root=ROOT, config_path=CONFIG_PATH)


def run_statistics_analysis():
    from src.detection.stats import run_statistics
    return run_statistics(root=ROOT, config_path=CONFIG_PATH)


# Header
st.markdown('<div class="big">RIE - Mineral Intelligence Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="sub">Copper prospectivity detection | Khetri Copper Belt, Rajasthan | Sentinel-2 + terrain + model validation</div>', unsafe_allow_html=True)
st.markdown('<div class="small" style="margin-bottom:10px">New here? Open the <b>Guide</b> tab for a plain-language walkthrough of the UI, the model and the validation results.</div>', unsafe_allow_html=True)

# Sidebar controls
st.sidebar.header('Controls')
if READ_ONLY:
    st.sidebar.info(
        'Read-only demo instance. Detection, validation, robustness and statistics were '
        'pre-computed; use the commands in the Exports tab to reproduce them locally.'
    )
else:
    colA, colB = st.sidebar.columns(2)
    run_det = colA.button('Run detection', use_container_width=True)
    run_val = colB.button('Run validation', use_container_width=True)
    run_rob = st.sidebar.button('Run robustness (held-out + sensitivity)', use_container_width=True)
    run_stats = st.sidebar.button('Run statistical audit (CI + null tests)', use_container_width=True)
    if run_det:
        with st.spinner('Running detection engine...'):
            try:
                r = run_engine()
                st.sidebar.success(f"Detections: {r['summary']['total_detections']}")
                st.cache_data.clear()
            except Exception as e:
                st.sidebar.error(str(e))
    if run_val:
        with st.spinner('Running validation...'):
            try:
                rep = run_validation()
                st.sidebar.success(f"Validation: {rep['checks_passed']}/{rep['checks_total']} passed")
                st.cache_data.clear()
            except Exception as e:
                st.sidebar.error(str(e))
    if run_rob:
        with st.spinner('Running held-out folds and sensitivity analysis (1-2 min)...'):
            try:
                rr = run_robustness_analysis()
                st.sidebar.success(f"Robustness: {rr['holdout']['pooled'].get('auc_workings_vs_background', '-')} pooled AUC")
                st.cache_data.clear()
            except Exception as e:
                st.sidebar.error(str(e))
    if run_stats:
        with st.spinner('Running block bootstrap, spatial null tests and model benchmark (1-3 min)...'):
            try:
                sr = run_statistics_analysis()
                st.sidebar.success(f"Statistics: local AUC {sr['spatial_confound']['local_2km'].get('model_auc', '-')}")
                st.cache_data.clear()
            except Exception as e:
                st.sidebar.error(str(e))

st.sidebar.divider()
conf_filter = st.sidebar.multiselect('Confidence', ['High','Medium','Low'], default=['High','Medium','Low'])
min_score = st.sidebar.slider('Minimum detection score', 0.0, 1.0, 0.0, 0.01)
max_points = st.sidebar.slider('3D grid detail (max dimension)', 120, 500, 320, 20)
z_exag = st.sidebar.slider('3D vertical exaggeration', 0.2, 3.0, 1.2, 0.1)
show_detections_3d = st.sidebar.checkbox('Show detections in 3D', True)
show_workings_3d = st.sidebar.checkbox('Show known workings in 3D', True)

# Load data
mtime = lambda p: p.stat().st_mtime if p.exists() else 0
summary = load_json(str(DETECTION_SUMMARY), mtime(DETECTION_SUMMARY))
validation = load_json(str(VALIDATION_JSON), mtime(VALIDATION_JSON))
robustness = load_json(str(ROBUSTNESS_JSON), mtime(ROBUSTNESS_JSON))
metrics = load_json(str(MODEL_METRICS), mtime(MODEL_METRICS))
feature_meta = load_json(str(FEATURE_META), mtime(FEATURE_META))
det = load_csv(str(DETECTIONS_CSV), mtime(DETECTIONS_CSV))
checks_df = load_csv(str(VALIDATION_CHECKS), mtime(VALIDATION_CHECKS))
evidence_df = load_csv(str(VALIDATION_EVIDENCE), mtime(VALIDATION_EVIDENCE))
targets_df = load_csv(str(TARGETS_CSV), mtime(TARGETS_CSV))
ngdr_df = load_csv(str(EVIDENCE_SUMMARY), mtime(EVIDENCE_SUMMARY))
stats = load_json(str(STATS_JSON), mtime(STATS_JSON))
stats_decay = load_csv(str(STATS_DECAY), mtime(STATS_DECAY))
stats_local = load_csv(str(STATS_LOCAL), mtime(STATS_LOCAL))
stats_local_work = load_csv(str(STATS_LOCAL_BY_WORK), mtime(STATS_LOCAL_BY_WORK))
stats_boot = load_csv(str(STATS_BOOT), mtime(STATS_BOOT))
stats_null = load_csv(str(STATS_NULL), mtime(STATS_NULL))
stats_bench = load_csv(str(STATS_BENCH), mtime(STATS_BENCH))
stats_bench_paired = load_csv(str(STATS_BENCH_PAIRED), mtime(STATS_BENCH_PAIRED))
stats_featimp = load_csv(str(STATS_FEATIMP), mtime(STATS_FEATIMP))
stats_calib = load_csv(str(STATS_CALIB), mtime(STATS_CALIB))
stats_unc_work = load_csv(str(STATS_UNC_WORK), mtime(STATS_UNC_WORK))
stats_unc_det = load_csv(str(STATS_UNC_DET), mtime(STATS_UNC_DET))

if det.empty:
    st.warning('No detection outputs found. Click **Run detection** in the sidebar.')
    st.stop()

fdet = det.copy()
if 'confidence' in fdet.columns:
    fdet = fdet[fdet['confidence'].isin(conf_filter)]
if 'score_mean' in fdet.columns:
    fdet = fdet[fdet['score_mean'] >= min_score]
fdet = fdet.sort_values(['score_mean','score_max'], ascending=False).reset_index(drop=True)
zone_rings = load_zone_rings(str(DETECTION_ZONES), mtime(DETECTION_ZONES))
if zone_rings and len(fdet):
    keep_ids = set(fdet['target_id'])
    zone_rings = [r for r in zone_rings if r.get('target_id') in keep_ids]

# KPIs
ev = validation.get('detection_evidence', {}) if validation else {}
k1, k2, k3 = st.columns(3)
k1.metric('Detections', len(fdet))
k2.metric('High confidence', int((fdet['confidence'] == 'High').sum()) if 'confidence' in fdet.columns else 0)
k3.metric('Top score', f"{fdet['score_mean'].max():.3f}" if len(fdet) else '-')
k4, k5, k6 = st.columns(3)
k4.metric('Model ROC-AUC', f"{metrics.get('roc_auc', 0):.3f}" if metrics else 'n/a')
k5.metric('Score lift @ workings', f"{(ev.get('score_lift_at_workings') or 0):.2f}x" if ev else 'n/a')
k6.metric('AUC proxy', f"{(ev.get('auc_proxy_workings_vs_background') or 0):.3f}" if ev else 'n/a')
st.caption('Global AUC/lift are inflated by the single labelled cluster. Open **Methods & Uncertainty** '
           'for the distance-only baseline, local annulus test and block-bootstrap intervals.')

# Load layers for 3D
layers = None
dem_grid = None
load_err = None
if PROSPECTIVITY_TIF.exists():
    try:
        layers = load_prospectivity(str(PROSPECTIVITY_TIF), mtime(PROSPECTIVITY_TIF), max_dim=max_points)
        if DEM_TIF.exists():
            dem_grid = load_dem_for_grid(str(DEM_TIF), mtime(DEM_TIF), layers['lons'], layers['lats'])
        else:
            dem_grid = np.zeros_like(layers['score'])
    except Exception as e:
        load_err = str(e)

# Known workings for overlay
workings_df = pd.DataFrame()
try:
    import geopandas as gpd
    from src.detection.validate import _load_working_points
    wlats, wlons, _ = _load_working_points(ROOT / 'data/processed/ngdr/ngdr_copper_workings.gpkg')
    workings_df = pd.DataFrame({'lat': wlats, 'lon': wlons})
except Exception:
    workings_df = pd.DataFrame()

# Tabs
tab3d, tab_map, tab_results, tab_validation, tab_methods, tab_guide = st.tabs([
    '3D Exploration', '2D Map', 'Results & Analysis', 'Validation', 'Methods & Uncertainty', 'Guide'])

with tab3d:
    st.subheader('3D exploration - terrain model and globe')
    view_mode = st.radio('View mode', ['Terrain 3D', '3D Globe'], horizontal=True, label_visibility='collapsed')

    if layers is not None:
        score = np.where(np.isfinite(layers['score']), layers['score'], np.nan)
        elev = dem_grid if dem_grid is not None else np.zeros_like(score)
        try:
            from scipy.ndimage import gaussian_filter
            filled = np.where(np.isfinite(elev), elev, float(np.nanmedian(elev)))
            elev = gaussian_filter(filled.astype('float32'), sigma=1.1)
        except Exception:
            pass
        x = layers['lons']
        y = layers['lats']

    if view_mode == 'Terrain 3D':
        if load_err:
            st.error(f'Could not load 3D layers: {load_err}')
        elif layers is None:
            st.info('Prospectivity raster not available.')
        else:
            o1, o2, o3, o4 = st.columns([1.2, 1.2, 0.8, 0.8])
            color_layer = o1.selectbox('Surface color', ['Prospectivity score', 'Elevation (terrain)'])
            opacity = o2.slider('Surface opacity', 0.35, 1.0, 0.97, 0.01)
            contours_on = o3.checkbox('Contours', value=False)
            full_height = 560

            use_score = color_layer.startswith('Prospectivity')
            if use_score:
                fcolor, fcolorscale = score, SCALE
                cmin, cmax = 0.0, 1.0
                cbar_title = 'Prospectivity<br>score (0-1)'
            else:
                fcolor, fcolorscale = elev, 'Earth'
                cmin = cmax = None
                cbar_title = 'Elevation (m)'

            fig3 = go.Figure()
            fig3.add_trace(go.Surface(
                x=x, y=y, z=elev,
                surfacecolor=fcolor,
                colorscale=fcolorscale,
                cmin=cmin, cmax=cmax,
                colorbar=dict(title=cbar_title, thickness=14, len=0.75),
                opacity=opacity,
                lighting=dict(ambient=0.45, diffuse=0.95, specular=0.12, roughness=0.92),
                lightposition=dict(x=10000, y=20000, z=30000),
                contours=dict(z=dict(show=contours_on, usecolormap=True,
                                     project_z=False, width=1)),
                customdata=score,
                hovertemplate=(
                    'Lon %{x:.4f}<br>Lat %{y:.4f}<br>Elevation %{z:.0f} m<br>'
                    'Prospectivity %{customdata:.3f}<extra></extra>'
                ),
                name='Terrain surface',
            ))

            if show_detections_3d and len(fdet) > 0:
                det_lats = fdet['centroid_lat'].to_numpy(float)
                det_lons = fdet['centroid_lon'].to_numpy(float)
                try:
                    zpts = []
                    for la, lo in zip(det_lats, det_lons):
                        idx = np.unravel_index(np.argmin((y - la) ** 2 + (x - lo) ** 2), y.shape)
                        zpts.append(float(elev[idx]) + 30)
                except Exception:
                    zpts = [float(np.nanmean(elev)) + 30] * len(det_lats)
                areas = fdet['area_ha'].to_numpy(float) if 'area_ha' in fdet else np.ones(len(fdet))
                sizes = np.clip(6 + 3.0 * np.sqrt(np.maximum(areas, 0.01)), 6, 16)
                hover = [
                    f"{r.target_id}<br>Score {r.score_mean:.3f} ({r.confidence})<br>"
                    f"Area {r.area_ha:.1f} ha<br>{r.centroid_lat:.4f}, {r.centroid_lon:.4f}"
                    for r in fdet.itertuples()
                ]
                fig3.add_trace(go.Scatter3d(
                    x=det_lons, y=det_lats, z=zpts,
                    mode='markers+text',
                    text=fdet['target_id'].str.replace('RIE-DET-', 'D', regex=False).tolist(),
                    textposition='top center',
                    textfont=dict(size=9, color='white'),
                    marker=dict(size=sizes, color=fdet['score_mean'], colorscale=SCALE,
                                cmin=0.5, cmax=1.0, symbol='diamond',
                                line=dict(width=1, color='white')),
                    hovertext=hover, hovertemplate='%{hovertext}<extra></extra>',
                    name='Predicted detections'
                ))
            if show_workings_3d and not workings_df.empty:
                wl = workings_df
                try:
                    zpts = []
                    for la, lo in zip(wl['lat'].to_numpy(float), wl['lon'].to_numpy(float)):
                        idx = np.unravel_index(np.argmin((y - la) ** 2 + (x - lo) ** 2), y.shape)
                        zpts.append(float(elev[idx]) + 20)
                except Exception:
                    zpts = [float(np.nanmean(elev)) + 20] * len(wl)
                fig3.add_trace(go.Scatter3d(
                    x=wl['lon'], y=wl['lat'], z=zpts,
                    mode='markers', name='Known copper workings',
                    marker=dict(size=3.4, color='#00e5ff', symbol='circle', opacity=0.85),
                    hovertemplate='Known copper working<extra></extra>'
                ))

            asp = terrain_aspect(x, y, elev, z_exag)
            fig3.update_layout(
                template='plotly_dark', height=full_height, autosize=True,
                margin=dict(l=0, r=0, t=10, b=0),
                legend=dict(orientation='h', y=0.99),
                scene=dict(
                    xaxis_title='Longitude', yaxis_title='Latitude', zaxis_title='Elevation (m)',
                    aspectmode='manual', aspectratio=asp,
                    camera=dict(eye=dict(x=1.35, y=-1.5, z=0.85)),
                    dragmode='orbit',
                )
            )
            show_plotly(fig3, height=full_height)
            st.caption('Terrain model: DEM elevation surface colored by the chosen layer. '
                       'Markers = predicted detections and known workings. Drag to orbit, scroll to zoom.')

            with st.expander('Terrain layer details & stats', expanded=False):
                st.markdown("""
                **Surface (Z):** DEM elevation (Khetri)  
                **Color layer:** selectable (prospectivity / elevation)  
                **Overlay 1:** Predicted mineral detections  
                **Overlay 2:** Known copper workings (NGDR)  
                **Region:** Khetri Copper Belt, Rajasthan  
                **Target:** Copper-associated alteration (prototype)
                """)
                st.write({
                    'score_min': float(np.nanmin(score)),
                    'score_max': float(np.nanmax(score)),
                    'score_mean': float(np.nanmean(score)),
                    'elevation_min_m': float(np.nanmin(elev)),
                    'elevation_max_m': float(np.nanmax(elev)),
                    'grid_shape': f"{score.shape[0]} x {score.shape[1]} (downsampled)",
                    'source_crs': layers['crs'],
                })
    else:
        land_path = ROOT / 'data/reference/ne_110m_land.geojson'
        country_path = ROOT / 'data/reference/ne_110m_countries.geojson'
        land = load_land_rings(land_path.stat().st_mtime if land_path.exists() else 0)
        india = load_india_rings(country_path.stat().st_mtime if country_path.exists() else 0)

        gctrl1, gctrl2, gctrl3, gctrl4 = st.columns([1.2, 1.4, 0.9, 0.9])
        focus = gctrl1.selectbox('Globe focus', ['Khetri AOI', 'India', 'World'])
        spin = gctrl2.slider('Globe spin (deg)', -180, 180, 0, 5)
        show_land = gctrl3.checkbox('Land outlines', value=True)
        show_grat = gctrl4.checkbox('Graticule', value=True)

        figg = build_globe_figure(
            land_rings=land,
            india_rings=india,
            detections=fdet,
            workings=workings_df,
            aoi_lon=75.85,
            aoi_lat=28.05,
            focus=focus,
            spin_deg=spin,
            show_land=show_land,
            show_graticule=show_grat,
            show_detections=show_detections_3d,
            show_workings=show_workings_3d,
            score_scale=SCALE,
        )
        show_plotly(figg, height=560)
        st.caption('Interactive 3D globe: Earth sphere built in 3D, Natural Earth 110m land outlines, '
                   'India highlighted, Khetri AOI halo/beam, predicted detections and known workings. '
                   'Drag to orbit, scroll to zoom. Use focus/spin for quick navigation.')

        with st.expander('Globe details & stats', expanded=False):
            st.markdown("""
            **Globe:** real 3D Earth sphere (Plotly)  
            **Land:** Natural Earth 110m outlines (offline)  
            **Highlight:** India + Khetri AOI halo  
            **Overlay 1:** Predicted detections (score color/size)  
            **Overlay 2:** Known copper workings (cyan)  
            **Region:** Khetri Copper Belt, Rajasthan
            """)
            st.write({
                'detections_shown': int(len(fdet)) if show_detections_3d else 0,
                'known_workings_shown': int(len(workings_df)) if show_workings_3d else 0,
                'land_rings': len(land),
                'india_rings': len(india),
                'aoi_center': '28.05 N, 75.85 E',
                'focus': focus,
            })

with tab_map:
    st.subheader('Predicted detection map (2D)')
    if len(fdet) > 0:
        figm = px.scatter_map(
            fdet.rename(columns={'centroid_lat':'lat','centroid_lon':'lon'}),
            lat='lat', lon='lon', color='score_mean',
            hover_name='target_id',
            hover_data={'mineral_label':True,'confidence':True,'score_mean':':.3f','score_max':':.3f','area_ha':':.2f','lat':':.5f','lon':':.5f','status':True},
            color_continuous_scale=SCALE, range_color=[0.5,1.0], zoom=9, height=560,
            center={'lat': 28.05, 'lon': 75.85},
            map_style=SATELLITE_STYLE)
        if not workings_df.empty:
            figm.add_trace(go.Scattermap(lat=workings_df['lat'], lon=workings_df['lon'], mode='markers',
                marker=dict(size=6, color='#00e5ff'), name='Known copper workings'))
        if zone_rings:
            zlon, zlat = [], []
            for ring in zone_rings:
                zlon += list(ring['lon']) + [None]
                zlat += list(ring['lat']) + [None]
            figm.add_trace(go.Scattermap(lon=zlon, lat=zlat, mode='lines',
                line=dict(color='rgba(246,195,67,0.85)', width=1.4), name='Detection zone boundary'))
        else:
            bbox_cols = {'bbox_min_lon','bbox_min_lat','bbox_max_lon','bbox_max_lat'}
            if bbox_cols.issubset(fdet.columns):
                blon, blat = [], []
                for _, r in fdet.iterrows():
                    blon += [r['bbox_min_lon'], r['bbox_max_lon'], r['bbox_max_lon'], r['bbox_min_lon'], r['bbox_min_lon'], None]
                    blat += [r['bbox_min_lat'], r['bbox_min_lat'], r['bbox_max_lat'], r['bbox_max_lat'], r['bbox_min_lat'], None]
                figm.add_trace(go.Scattermap(lon=blon, lat=blat, mode='lines',
                    line=dict(color='rgba(246,195,67,0.65)', width=1), name='Detection bounding box'))
        figm.update_layout(margin=dict(l=0,r=0,t=0,b=0), legend=dict(orientation='h', y=0.99))
        st.plotly_chart(figm, use_container_width=True)
        st.caption('Satellite basemap (Esri World Imagery). Marker color = mean prospectivity score; '
                   'yellow outlines = true detected-zone boundaries (simplified polygons). '
                   'Cyan dots = known NGDR copper workings. Drag to pan, scroll to zoom.')
    else:
        st.info('No detections match filters.')

    st.subheader('Predictions / detections (ranked)')
    show_cols = [c for c in ['target_id','confidence','score_mean','score_max','area_ha','centroid_lat','centroid_lon','status'] if c in fdet.columns]
    st.dataframe(fdet[show_cols].round(4), use_container_width=True, hide_index=True, height=340)
    st.caption('Ranked by area x mean score. Area is the contiguous high-score zone, so these are broad '
               'follow-up envelopes (roughly 25-1,600 ha), not drill footprints.')

    # selected detection detail
    st.subheader('Selected prediction detail')
    if len(fdet) > 0:
        sel = st.selectbox('Select detection', fdet['target_id'].tolist())
        row = fdet[fdet['target_id']==sel].iloc[0]
        d1,d2,d3 = st.columns([1,1,1.2])
        with d1:
            st.markdown(f"""<div class='card'><span class='tag'>PREDICTION</span>
            <h2 style='margin:6px 0'>{row['score_mean']*100:.1f}/100</h2>
            <b>{row.get('mineral_label','Copper')}</b><br>
            Confidence: <b>{row.get('confidence','-')}</b><br>
            Status: <b>{row.get('status','-')}</b></div>""", unsafe_allow_html=True)
        with d2:
            st.markdown(f"""<div class='card'><span class='tag'>LOCATION / EVIDENCE</span><br><br>
            Lat/Lon: <b>{row['centroid_lat']:.5f}, {row['centroid_lon']:.5f}</b><br>
            Area: <b>{row.get('area_ha',0):.2f} ha</b> ({int(row.get('pixel_count',0))} pixels)<br>
            Max pixel score: <b>{row.get('score_max',0):.3f}</b><br>
            Target: <b>Copper (Khetri, Rajasthan)</b></div>""", unsafe_allow_html=True)
        with d3:
            gauge = go.Figure(go.Indicator(mode='gauge+number', value=float(row['score_mean'])*100, number={'suffix':'/100'},
                title={'text':'Prediction confidence score'},
                gauge={'axis':{'range':[0,100]}, 'bar':{'color':'#f6c343'},
                       'steps':[{'range':[0,50],'color':'#1d2a3a'},{'range':[50,75],'color':'#5a4a1a'},{'range':[75,100],'color':'#7a3a1a'}]}))
            gauge.update_layout(height=240, margin=dict(l=20,r=20,t=40,b=10), template='plotly_dark')
            st.plotly_chart(gauge, use_container_width=True)

with tab_results:
    st.subheader('Exploration analysis - data, model, and results')
    r1,r2,r3 = st.columns(3)
    with r1:
        st.markdown('<div class="card"><span class="tag">MODEL / PREDICTION</span></div>', unsafe_allow_html=True)
        if metrics:
            mdf = pd.DataFrame({
                'Metric':['ROC-AUC','Accuracy','Precision','Recall','F1','Train samples','Test samples','Positive (test)','Negative (test)'],
                'Value':[metrics.get('roc_auc'), metrics.get('accuracy'), metrics.get('precision'), metrics.get('recall'), metrics.get('f1'),
                         metrics.get('train_samples'), metrics.get('test_samples'), metrics.get('test_positive'), metrics.get('test_background')]
            })
            st.dataframe(mdf, hide_index=True, use_container_width=True)
        else:
            st.info('Model metrics not found.')
    with r2:
        st.markdown('<div class="card"><span class="tag">INPUT DATA / FEATURES</span></div>', unsafe_allow_html=True)
        if feature_meta:
            st.write({'source': feature_meta.get('source'), 'grid_resolution_m': feature_meta.get('grid_resolution_m'), 'feature_count': len(feature_meta.get('features', []))})
            st.write('Features:', ', '.join(feature_meta.get('features', [])))
        st.write('Prospectivity map:', str(PROSPECTIVITY_TIF.name))
        st.write('DEM:', str(DEM_TIF.name))
        st.write('Config:', str(CONFIG_PATH.name))
    with r3:
        st.markdown('<div class="card"><span class="tag">REFERENCE EVIDENCE (NGDR)</span></div>', unsafe_allow_html=True)
        if not ngdr_df.empty:
            st.dataframe(ngdr_df, hide_index=True, use_container_width=True)
        else:
            st.info('NGDR evidence summary not found.')
        if summary:
            st.write('Detection run threshold:', summary.get('score_threshold_value'))
            st.write('Ranking strategy:', summary.get('ranking_strategy', '-'))
            st.write('Detections total:', summary.get('total_detections'))

    st.markdown('**Ranked exploration targets (existing project output)**')
    if not targets_df.empty:
        st.dataframe(targets_df.round(4), hide_index=True, use_container_width=True)
    else:
        st.info('Target summary not found.')

    if len(fdet) > 0 and {'area_ha', 'score_mean'}.issubset(fdet.columns):
        st.markdown('**Detection geometry - zone area vs mean score**')
        figa = px.scatter(
            fdet, x='area_ha', y='score_mean', color='confidence',
            hover_name='target_id',
            hover_data={'area_ha': ':.1f', 'score_mean': ':.3f', 'pixel_count': True},
            log_x=True, height=340,
        )
        figa.update_layout(template='plotly_dark', margin=dict(l=10, r=10, t=10, b=10),
                           xaxis_title='Zone area (ha, log scale)', yaxis_title='Mean score')
        st.plotly_chart(figa, use_container_width=True)
        st.caption('Most zones are 25-250 ha; one large zone dominates and contains most known '
                   'workings. These are coherent regional envelopes, not drill footprints.')

    st.markdown('**Detection summary (prediction run)**')
    st.json(summary if summary else {'status':'no detection summary'})

with tab_validation:
    st.subheader('Validation details (results, predictions, evidence)')
    if not validation:
        st.warning('No validation report found. Click **Run validation** in the sidebar or run python run_validation.py --config config/detection.yaml.')
    else:
        ev = validation.get('detection_evidence', {})
        v1,v2,v3,v4 = st.columns(4)
        v1.metric('Validation pass', f"{validation.get('checks_passed')}/{validation.get('checks_total')}")
        v2.metric('Scorable workings', f"{ev.get('scorable_workings_count', '-')}/{ev.get('known_workings_count', '-')}")
        v3.metric('Score lift at workings', f"{(ev.get('score_lift_at_workings') or 0):.2f}x")
        v4.metric('AUC proxy', f"{(ev.get('auc_proxy_workings_vs_background') or 0):.3f}")
        if ev.get('workings_unscorable_no_data'):
            st.caption(f"{ev['workings_unscorable_no_data']} known workings fall on masked / no-data satellite pixels and are excluded from score statistics.")
        cva, cvb = st.columns([1,1])
        with cva:
            st.markdown('**Capture curve (known workings captured by top predicted area)**')
            cap = ev.get('capture_curve', {})
            if cap:
                cap_df = pd.DataFrame([{'Top area': k, 'Workings captured (%)': v['workings_captured_pct'], 'Lift vs random': v['lift_vs_random'], 'Threshold': round(v['threshold'],4)} for k,v in cap.items()])
                st.dataframe(cap_df, hide_index=True, use_container_width=True)
            st.markdown('**Evidence summary**')
            st.json(ev)
        with cvb:
            if VALIDATION_PLOT.exists():
                st.image(str(VALIDATION_PLOT), caption='Validation plots', use_container_width=True)
            else:
                st.info('validation_plot.png not found.')
        st.markdown('**Per-detection validation evidence**')
        if not evidence_df.empty:
            st.dataframe(evidence_df, hide_index=True, use_container_width=True)
        else:
            st.info('detection_evidence.csv not found.')
        st.markdown('**QA / validation checks**')
        if not checks_df.empty:
            st.dataframe(checks_df, hide_index=True, use_container_width=True)
        else:
            st.info('validation_checks.csv not found.')

        st.divider()
        st.markdown('### Robustness & sensitivity - held-out validation')
        if not robustness:
            st.info('No robustness report yet. Click **Run robustness** in the sidebar to generate it (about 1-2 minutes).')
        else:
            dc = robustness.get('data_coverage', {}) or {}
            ho = robustness.get('holdout', {}) or {}
            pooled = ho.get('pooled', {}) or {}
            base = ho.get('baseline', {}) or {}
            sens = (robustness.get('sensitivity', {}) or {}).get('rows', []) or []
            rank = robustness.get('ranking_diagnostic', []) or []
            app = robustness.get('applicability_domain', {}) or {}

            def _f(x, n=2):
                try:
                    return f"{float(x):.{n}f}"
                except (TypeError, ValueError):
                    return 'n/a'

            r1, r2, r3, r4 = st.columns(4)
            r1.metric('Satellite coverage', f"{(dc.get('valid_fraction') or 0) * 100:.1f}%")
            r2.metric('Held-out AUC', _f(pooled.get('auc_workings_vs_background'), 3))
            r3.metric('Held-out capture', f"{_f(pooled.get('working_capture_pct_min'), 0)}-{_f(pooled.get('working_capture_pct_max'), 0)}%")
            r4.metric('Full-data capture', f"{_f(base.get('working_capture_pct'), 0)}%")
            st.caption(
                f"Workings scorable on satellite data: {dc.get('known_workings_scorable', '-')}/"
                f"{dc.get('known_workings_total', '-')}. "
                "Held-out capture is the share of unseen workings inside the top 5% of a model retrained without them; "
                "full-data capture is the in-sample figure and is optimistic."
            )

            folds = ho.get('folds', []) or []
            if folds:
                fdf = pd.DataFrame([{
                    'Fold': f"F{row['fold']}",
                    'Workings held out': row['n_test_workings'],
                    'Held-out pixels': row['n_test_pos'],
                    'Capture (%)': row['working_capture_pct'],
                    'AUC': row['auc_workings_vs_background'],
                    'Lift': row['working_lift'],
                    'Mean score': row['working_score_mean'],
                } for row in folds])
                st.markdown('**Leave-workings-out folds** (train without a spatial group of workings, then score it)')
                st.dataframe(fdf, hide_index=True, use_container_width=True)
                st.caption(
                    f"Pooled across folds: mean score {_f(pooled.get('working_score_mean'), 3)}, "
                    f"median {_f(pooled.get('working_score_median'), 3)}, "
                    f"AUC {_f(pooled.get('auc_workings_vs_background'), 3)}. "
                    f"Full-data baseline: capture {_f(base.get('working_capture_pct'), 1)}%, "
                    f"AUC {_f(base.get('auc_workings_vs_background'), 3)}."
                )

            if sens:
                sdf = pd.DataFrame([{
                    'Quantile': row['quantile'],
                    'Min zone px': row['min_zone_pixels'],
                    'Threshold': row['threshold'],
                    'Detections': row['n_detections'],
                    'Total area (ha)': row['total_area_ha'],
                    'Median zone (ha)': row['median_area_ha'],
                    'Workings captured (%)': row['workings_captured_pct'],
                    'Mask IoU vs baseline': row['mask_iou_vs_baseline'],
                    'Baseline matched (%)': row['baseline_matched_pct'],
                } for row in sens])
                st.markdown('**Threshold and zone-size sensitivity**')
                st.dataframe(sdf, hide_index=True, use_container_width=True)
                st.caption(
                    "Capture falls from about 94% at q=0.90 to 39% at q=0.99, and the high-score mask overlap "
                    "drops to 0.20, so the exact detection set is sensitive to the threshold. "
                    "q=0.95 is a reasonable compromise, not a uniquely correct value. The min-zone-size rows "
                    "are now identical because area ranking already excludes small zones from the top 20."
                )

            plot_path = ROOT / 'outputs/robustness/robustness_plot.png'
            if plot_path.exists():
                st.image(
                    str(plot_path),
                    caption='Left: share of held-out workings and positive pixels captured in the top 5% for each fold. '
                            'Right: total detected area as the threshold and minimum zone size change.',
                    use_container_width=True,
                )

            if rank:
                st.markdown('**Zone-ranking diagnostic** (what the top 20 look like under different ranking rules)')
                rdf = pd.DataFrame(rank).rename(columns={
                    'strategy': 'Ranking rule',
                    'n_zones': 'Zones',
                    'total_area_ha': 'Total area (ha)',
                    'median_area_ha': 'Median zone (ha)',
                    'min_area_ha': 'Min zone (ha)',
                    'max_area_ha': 'Max zone (ha)',
                    'mean_score': 'Mean score',
                    'known_workings_inside_pct': 'Workings inside (%)',
                })[['Ranking rule', 'Zones', 'Total area (ha)', 'Median zone (ha)', 'Workings inside (%)']]
                st.dataframe(rdf, hide_index=True, use_container_width=True)
                st.warning(
                    "This diagnostic motivated a fix: the default now ranks zones by area x mean score "
                    "with a 25-pixel minimum zone size. Mean-score ranking (kept here for comparison) "
                    "selected tiny, isolated specks (median 0.07 ha) that contained none of the known "
                    "workings; area-aware ranking selects coherent zones that contain most known workings. "
                    "The 500 m grid-cell preview was also tested but needs tuning - it did not capture the "
                    "workings in this run."
                )

            st.markdown('**Applicability domain**')
            st.write(
                f"Top-5% area inside the training feature envelope: **{app.get('top5_area_in_domain_pct', 'n/a')}%** "
                f"(rule: {app.get('domain_rule', 'at least 10 of 12 features inside the training 1st-99th percentile')})."
            )
            st.caption(
                "This rule is deliberately permissive, so a high percentage means the satellite features are "
                "not wildly out of range - it is not proof that the model is reliable there. Because all "
                "training positives sit in one small cluster, the domain test cannot detect the main "
                "generalisation risk (distance from that cluster)."
            )
            adf = pd.DataFrame(app.get('detections', []) or [])
            if not adf.empty:
                with st.expander('Per-detection applicability domain'):
                    st.dataframe(adf, hide_index=True, use_container_width=True)

            lims = robustness.get('limitations', []) or []
            if lims:
                st.markdown('**Limitations of this validation**')
                for lim in lims:
                    st.markdown(f'- {lim}')

        st.caption('Note: This prototype validation uses known workings as reference evidence. For strict external validation, use independent/held-out field data.')

with tab_methods:
    st.subheader('Methods & uncertainty - how strong is the evidence?')
    st.markdown("""
    A single global AUC hides a lot. This tab separates **three different questions**:
    (1) does the model separate known workings from the *whole* AOI, (2) does it separate them
    from their *immediate neighbourhood*, and (3) how wide are the uncertainty intervals once
    spatial autocorrelation and the single positive cluster are taken seriously.

    The short version: the global numbers are strongly inflated by proximity to the one labelled
    cluster. The local annulus and block-bootstrap results are the defensible evidence, and they
    are more modest.
    """)
    if not stats:
        st.info('No statistical report yet. Click **Run statistical audit** in the sidebar, or run '
                '`python run_statistics.py` (about 1-3 minutes).')
    else:
        def _fmt(x, n=3):
            try:
                v = float(x)
                return f"{v:.{n}f}" if np.isfinite(v) else 'n/a'
            except (TypeError, ValueError):
                return 'n/a'

        inp = stats.get('input', {}) or {}
        conf = stats.get('spatial_confound', {}) or {}
        glob = conf.get('global', {}) or {}
        loc2 = conf.get('local_2km', {}) or {}
        loc = stats.get('local_enrichment', {}) or {}
        loc_sum = loc.get('summary', {}) or {}
        null_all = stats.get('spatial_null', {}) or {}
        null = null_all.get('compact_cluster', {}) or {}
        boot = (stats.get('bootstrap', {}) or {}).get('metrics', []) or []
        bench = stats.get('model_benchmark', {}) or {}
        unc = stats.get('uncertainty', {}) or {}

        m1, m2, m3, m4 = st.columns(4)
        m1.metric('Global model AUC', _fmt(glob.get('model_auc'), 3))
        m2.metric('Distance-only AUC', _fmt(glob.get('distance_only_auc'), 3))
        m3.metric('Local (<=2 km) AUC', _fmt(loc2.get('model_auc'), 3))
        m4.metric('Local random p', _fmt(loc_sum.get('local_random_p_empirical'), 4))
        st.caption(
            'The distance-only baseline uses proximity to the training cluster as a score. '
            'If it matches the model, global AUC is not evidence of a mineral signature.'
        )

        # ---------------------------------------------------------------- 1
        st.markdown('### 1. Spatial-confound audit')
        st.markdown("""
        The score map decays with distance from the labelled workings, so a model that simply
        learned "near the training site" would look excellent on global AUC. The table and curve
        below make that confound explicit. The local 2 km comparison is the fairer test.
        """)
        if not stats_decay.empty:
            dd = stats_decay.copy()
            dd['distance_km'] = (dd['distance_km_lo'] + dd['distance_km_hi']) / 2.0
            figd = go.Figure()
            figd.add_trace(go.Scatter(
                x=dd['distance_km'], y=dd['mean_score'], mode='lines+markers',
                name='Mean score', line=dict(color='#4c78a8', width=2)))
            figd.add_trace(go.Scatter(
                x=dd['distance_km'], y=dd['p95_score'], mode='lines',
                name='95th percentile', line=dict(color='#f6c343', width=1, dash='dot')))
            figd.update_layout(
                template='plotly_dark', height=340,
                margin=dict(l=10, r=10, t=10, b=10),
                xaxis_title='Distance to working centroid (km)',
                yaxis_title='Prospectivity score', yaxis_range=[0, 1],
                legend=dict(orientation='h', y=1.02, x=0))
            st.plotly_chart(figd, use_container_width=True)

        comp = pd.DataFrame([
            {'View': 'Global (whole AOI)', 'Model AUC': glob.get('model_auc'),
             'Distance-only AUC': glob.get('distance_only_auc'),
             'Background pixels': glob.get('n_background'),
             'Top-5% capture': f"{_fmt(glob.get('model_capture_pct_top5'), 1)}%"},
            {'View': 'Local (<=2 km)', 'Model AUC': loc2.get('model_auc'),
             'Distance-only AUC': loc2.get('distance_only_auc'),
             'Background pixels': loc2.get('n_background'), 'Top-5% capture': '-'},
        ])
        st.dataframe(comp, hide_index=True, use_container_width=True)
        st.warning(conf.get('interpretation', ''))

        # ---------------------------------------------------------------- 2
        st.markdown('### 2. Local enrichment - workings versus their own neighbourhood')
        st.markdown("""
        For each working we compare its score with pixels in rings around it. This controls for the
        broad regional high and asks whether the exact working locations are locally exceptional.
        """)
        e1, e2, e3, e4 = st.columns(4)
        e1.metric('Median local background', _fmt(loc_sum.get('median_local_background'), 3))
        e2.metric('Median enrichment', _fmt(loc_sum.get('median_local_enrichment'), 3))
        ci = loc_sum.get('mean_local_enrichment_ci95') or [None, None]
        e3.metric('Mean enrichment 95% CI', f"{_fmt(ci[0], 3)} to {_fmt(ci[1], 3)}")
        e4.metric('Local random p', _fmt(loc_sum.get('local_random_p_empirical'), 4))

        if not stats_local.empty:
            needed = {'ring_km', 'background_mean', 'working_mean'}
            if needed.issubset(stats_local.columns):
                melt = stats_local.melt(
                    id_vars=['ring_km'], value_vars=['background_mean', 'working_mean'],
                    var_name='Series', value_name='Mean score')
                figl = px.bar(
                    melt, x='ring_km', y='Mean score', color='Series', barmode='group',
                    color_discrete_sequence=['#72b7b2', '#e45756'], height=330)
                figl.update_layout(template='plotly_dark', margin=dict(l=10, r=10, t=10, b=10),
                                   xaxis_title='Distance ring from nearest working (km)',
                                   yaxis_title='Mean score', yaxis_range=[0, 1],
                                   legend=dict(orientation='h', y=1.02, x=0))
                st.plotly_chart(figl, use_container_width=True)
                show_cols = [c for c in ['ring_km', 'n_background', 'background_mean', 'working_mean',
                                         'working_minus_background', 'paired_auc_working_vs_ring',
                                         'permutation_p_working_higher'] if c in stats_local.columns]
                st.dataframe(stats_local[show_cols], hide_index=True, use_container_width=True)
        st.caption(
            'Paired AUC compares working scores with ring pixels; 0.5 is chance. '
            'Permutation p is one-sided. Annuli overlap because all workings are in one cluster, '
            'so the per-working Wilcoxon test is optimistic.'
        )
        if not stats_local_work.empty:
            with st.expander('Per-working local enrichment'):
                st.dataframe(stats_local_work, hide_index=True, use_container_width=True)

        # ---------------------------------------------------------------- 3
        st.markdown('### 3. Spatial null - is the match unusual for a compact cluster?')
        st.markdown("""
        Random iid pixels are too easy a null because the score map is spatially smooth. The
        compact-cluster null instead draws the same number of valid pixels within a 1.2 km disc at
        a random valid centre. It preserves local clustering and asks whether the *working cluster's
        location* is unusual.
        """)
        n1, n2, n3, n4 = st.columns(4)
        n1.metric('Observed capture', f"{_fmt(null.get('observed_capture_pct'), 1)}%")
        n2.metric('Null mean capture', f"{_fmt(null.get('null_capture_mean'), 1)}%")
        n3.metric('Empirical p (capture)', _fmt(null.get('p_capture_empirical'), 4))
        n4.metric('z (mean score)', _fmt(null.get('z_mean'), 2))

        if not stats_null.empty and 'mean_score' in stats_null.columns:
            fign = px.histogram(stats_null, x='mean_score', nbins=35,
                                color_discrete_sequence=['#9aa4b2'], height=330)
            if null.get('observed_mean') is not None:
                fign.add_vline(x=float(null['observed_mean']), line_color='#e45756',
                               line_dash='dash', annotation_text='observed',
                               annotation_position='top right')
            fign.update_layout(template='plotly_dark', margin=dict(l=10, r=10, t=10, b=10),
                               xaxis_title='Null mean score (compact cluster)',
                               yaxis_title='Permutations', xaxis_range=[0, 1])
            st.plotly_chart(fign, use_container_width=True)
        st.caption(null_all.get('method', ''))

        # ---------------------------------------------------------------- 4
        st.markdown('### 4. Uncertainty - block-bootstrap confidence intervals')
        st.markdown("""
        Bootstrap units are spatial blocks, not individual pixels or workings, so the intervals
        reflect spatial autocorrelation. A 95% interval that barely moves is stronger evidence than
        a point estimate alone.
        """)
        if boot:
            bdf = pd.DataFrame(boot)
            if {'ci95_low', 'ci95_high', 'estimate', 'metric'}.issubset(bdf.columns):
                bdf['95% CI'] = bdf.apply(
                    lambda r: f"{_fmt(r['ci95_low'], 3)} to {_fmt(r['ci95_high'], 3)}", axis=1)
                show = [c for c in ['metric', 'estimate', '95% CI', 'unit', 'n_boot', 'block_m']
                        if c in bdf.columns]
                st.dataframe(bdf[show], hide_index=True, use_container_width=True)
                figb = go.Figure(go.Scatter(
                    x=bdf['estimate'], y=bdf['metric'], mode='markers',
                    marker=dict(size=9, color='#f6c343'),
                    error_x=dict(
                        type='data', symmetric=False,
                        array=(bdf['ci95_high'] - bdf['estimate']).abs(),
                        arrayminus=(bdf['estimate'] - bdf['ci95_low']).abs()),
                ))
                figb.update_layout(template='plotly_dark', height=330,
                                   margin=dict(l=10, r=10, t=10, b=10),
                                   xaxis_title='Estimate with 95% block-bootstrap interval',
                                   yaxis_title='')
                st.plotly_chart(figb, use_container_width=True)

        # ---------------------------------------------------------------- 5
        st.markdown('### 5. Model benchmark - does the model beat simpler baselines?')
        st.markdown("""
        Repeated spatial-block cross-validation compares the Random Forest with logistic regression,
        a single SWIR-ratio index, and the distance-only spatial baseline. Global AUC and local AUC
        are reported separately. The local AUC uses a fixed unlabelled background reference within
        2 km, so distance remains a confound; read it alongside the annulus table above.
        """)
        if bench.get('models'):
            brows = []
            for row in bench['models']:
                brows.append({
                    'Model': row.get('model'),
                    'Runs': row.get('n_runs'),
                    'Global AUC': row.get('auc_global_mean'),
                    'Global 95% CI': row.get('auc_global_ci95'),
                    'Local AUC': row.get('auc_local_2km_mean'),
                    'Local 95% CI': row.get('auc_local_2km_ci95'),
                    'Capture@5% (%)': row.get('capture_pct_top5_mean'),
                    'Capture lift': row.get('capture_lift_top5_mean'),
                    'Brier': row.get('brier_mean'),
                    'Calibration slope': row.get('calibration_slope_mean'),
                })
            st.dataframe(pd.DataFrame(brows), hide_index=True, use_container_width=True)
        st.caption(bench.get('local_background_note', ''))

        if not stats_bench_paired.empty:
            st.markdown('**Paired Wilcoxon tests across folds** (Holm-corrected within metric)')
            pdf = stats_bench_paired.copy()
            if 'metric' in pdf.columns:
                pdf = pdf[pdf['metric'].isin(['auc_global', 'auc_local_2km', 'capture_pct_top5'])]
            pshow = [c for c in ['metric', 'comparison', 'n_pairs', 'median_difference',
                                 'p_value', 'p_value_holm'] if c in pdf.columns]
            st.dataframe(pdf[pshow], hide_index=True, use_container_width=True)
            st.caption('A significant negative difference for RandomForest_vs_Distance_only means the '
                       'trivial spatial baseline outperformed the model - an honest warning about the '
                       'single-cluster labels, not a bug in the display.')

        st.markdown('**Calibration**')
        cal = bench.get('calibration', {}) or {}
        q1, q2 = st.columns(2)
        q1.metric('Brier score (RF)', _fmt(cal.get('brier_mean'), 4))
        q2.metric('Expected calibration error', _fmt(cal.get('ece_10bin'), 4))
        if not stats_calib.empty:
            figr = go.Figure()
            figr.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines',
                                      line=dict(color='gray', dash='dash'), name='Perfect calibration'))
            figr.add_trace(go.Scatter(
                x=stats_calib['mean_predicted'], y=stats_calib['observed_positive_rate'],
                mode='lines+markers', name='Random Forest',
                line=dict(color='#f58518', width=2)))
            figr.update_layout(template='plotly_dark', height=330,
                               margin=dict(l=10, r=10, t=10, b=10),
                               xaxis_title='Mean predicted probability',
                               yaxis_title='Observed positive rate',
                               xaxis_range=[0, 1], yaxis_range=[0, 1],
                               legend=dict(orientation='h', y=1.02, x=0))
            st.plotly_chart(figr, use_container_width=True)
        st.caption(cal.get('note', ''))

        # ---------------------------------------------------------------- 6
        st.markdown('### 6. Feature importance - held-out permutation')
        st.markdown("""
        Permutation importance measures the AUC drop when a feature is shuffled on held-out spatial
        blocks. It is less optimistic than impurity importance and is the better ranking to quote.
        It still reflects the single positive cluster, so it is not a physical attribution.
        """)
        if not stats_featimp.empty:
            fi = stats_featimp.sort_values('permutation_importance_mean', ascending=True).tail(10)
            figf = go.Figure(go.Bar(
                x=fi['permutation_importance_mean'], y=fi['feature'], orientation='h',
                marker_color='#4c78a8',
                error_x=dict(type='data', array=fi.get('permutation_importance_sd', 0),
                             visible=True, color='#9aa4b2')))
            figf.update_layout(template='plotly_dark', height=360,
                               margin=dict(l=10, r=10, t=10, b=10),
                               xaxis_title='Mean AUC drop when permuted',
                               yaxis_title='')
            st.plotly_chart(figf, use_container_width=True)
            imp = pd.DataFrame(bench.get('feature_importance', {}).get('impurity', []) or [])
            if not imp.empty and 'feature' in imp.columns:
                merged = stats_featimp.merge(imp, on='feature', how='left')
                mcols = [c for c in ['feature', 'permutation_importance_mean',
                                     'permutation_importance_sd', 'impurity_importance', 'rank']
                         if c in merged.columns]
                st.dataframe(merged[mcols], hide_index=True, use_container_width=True)
        st.caption(bench.get('feature_importance', {}).get('note', ''))

        # ---------------------------------------------------------------- 7
        st.markdown('### 7. Model uncertainty - tree-vote spread')
        if unc.get('available'):
            u1, u2, u3 = st.columns(3)
            u1.metric('Tree-vote SD at workings', _fmt(unc.get('working_tree_std_mean'), 3))
            u2.metric('Tree-vote SD at background', _fmt(unc.get('background_tree_std_mean'), 3))
            u3.metric('Score vs SD correlation', _fmt(unc.get('correlation_mean_score_vs_tree_std'), 2))
            if not stats_unc_det.empty:
                st.dataframe(stats_unc_det, hide_index=True, use_container_width=True)
                st.caption('Per-detection values are sampled inside each true zone polygon (up to 120 '
                           'valid pixels), not at the centroid. `tree_std` is the mean within-pixel '
                           'tree disagreement; `tree_std_between_pixels` is spatial variability across '
                           'the zone.')
            st.caption(unc.get('note', ''))
        else:
            st.info(unc.get('reason', 'No tree-vote uncertainty available.'))

        # ---------------------------------------------------------------- 8
        st.markdown('### 8. Assumptions and limitations')
        a1, a2 = st.columns(2)
        with a1:
            st.markdown('**Assumptions**')
            for item in stats.get('assumptions', []) or []:
                st.markdown(f'- {item}')
        with a2:
            st.markdown('**Limitations**')
            for item in stats.get('limitations', []) or []:
                st.markdown(f'- {item}')

        if STATS_PLOT.exists():
            with st.expander('Diagnostic figure (PNG export)'):
                st.image(str(STATS_PLOT), use_container_width=True)


with tab_guide:
    st.subheader('Guide - how the UI, the model and the validation fit together')
    st.markdown("""
    <div class='card'><span class='tag'>WHAT THIS PAGE IS FOR</span><br><br>
    This dashboard is a working prototype for <b>copper prospectivity detection</b> in the
    Khetri Copper Belt, Rajasthan. This page explains three things in plain language:
    <b>(1)</b> what each part of the UI shows, <b>(2)</b> how Sentinel-2 imagery becomes a ranked
    detection zone, and <b>(3)</b> how the outputs were validated and what those numbers do and
    do not prove.
    </div>
    """, unsafe_allow_html=True)
    st.write('')

    st.markdown('### 1. The UI - where to look for what')
    st.markdown("""
    **Sidebar - Controls**  
    Run the pipeline and shape what is displayed.
    - **Run detection** re-runs the engine from `config/detection.yaml` and rewrites everything in `outputs/detections/`.
    - **Run validation** re-runs all automated checks and rewrites `validation_report.json`.
    - **Run robustness** re-runs leave-workings-out folds and threshold sensitivity.
    - **Run statistical audit** re-runs block-bootstrap intervals, spatial null tests, the
      distance-only baseline, the model benchmark and permutation importance.
    - **Confidence / Minimum detection score** filter the tables and 3D overlays.
    - **3D grid detail** controls how many pixels the terrain surface uses (lower = faster).
    - **3D vertical exaggeration** scales relief so ridges are readable.
    - **Show detections / workings in 3D** toggle the two overlay layers.

    **3D Exploration tab - "where are the anomalies in three dimensions?"**  
    Two views via the toggle:
    - *Terrain 3D*: the DEM as a lit surface, coloured by prospectivity score (or by elevation),
      with predicted detections and known workings placed on the terrain. Controls: surface colour,
      opacity, contour lines.
    - *3D Globe*: an Earth sphere with Natural Earth land outlines, India highlighted, a Khetri AOI
      halo/beam, detections and workings. Controls: focus preset (Khetri / India / World), spin,
      land and graticule toggles.

    **2D Map & Predictions tab - "where exactly on the ground?"**  
    Esri World Imagery satellite basemap. Marker colour = mean score, yellow outlines = true zone
    boundaries, cyan dots = known NGDR workings. Below it: the ranked detection table and a
    per-target card with location, area and a confidence gauge.

    **Exploration Analysis & Results tab - "what produced these numbers?"**  
    Baseline model metrics (spatial cross-validation), the 12 input features, NGDR evidence summary,
    the existing ranked exploration targets and the raw detection summary JSON.

    **Validation Details tab - "how much should I trust this?"**  
    Pass/fail count, score lift, AUC proxy, capture curve, per-detection evidence, the full QA
    check table, and the held-out-workings / sensitivity robustness block.

    **Methods & Uncertainty tab - "what do the global numbers hide?"**  
    Spatial-confound audit (model vs a distance-only baseline), local annulus enrichment, a
    compact-cluster spatial null, block-bootstrap confidence intervals, repeated spatial-CV model
    benchmark, calibration/reliability, permutation feature importance, and tree-vote uncertainty.

    **Exports (bottom of the page)**  
    Detections CSV, detections GeoJSON, true zone-polygon GeoJSON, validation report JSON,
    robustness report JSON, statistics report JSON, and a combined report bundle JSON.
    """)
    st.write('')

    st.markdown('### 2. The model - from satellite pixels to ranked zones')
    st.markdown("""
    1. **Inputs.** Sentinel-2 L2A surface-reflectance bands resampled to a 10 m grid, plus a DEM and
       62 known copper workings from NGDR used as reference evidence.
    2. **Features (12).** Six raw bands - B02, B03, B04, B08, B11, B12 - and six ratios/indices -
       NDVI, NDWI, RED_BLUE_RATIO, NIR_RED_RATIO, SWIR_RATIO, SWIR_ND. These are generic spectral
       features for a prototype; each one is not interpreted as a direct deposit indicator.
    3. **Training data.** 2,300 labelled samples (1,724 train / 576 test) split by 25x25-pixel
       spatial blocks, so neighbouring pixels cannot leak between train and test. All positive
       samples sit in a single ~1 km² cluster around the known workings, so spatial generalisation
       across the whole belt is limited - see section 3b.
    4. **Model.** A Random Forest classifier scores every pixel from 0 to 1. The score is a
       *prospectivity* score - relative likelihood of belonging to the mineral-associated class -
       not a reserve grade or a drill decision.
    5. **Detection.** Pixels above the 95th percentile of valid pixels form a mask. Connected pixels
       are grouped into zones, zones smaller than 25 pixels are dropped, zones are ranked by
       area x mean score, and the top 20 are exported. Area-aware ranking replaces the earlier
       mean-score rule, which selected isolated specks (see section 3b).
    6. **Confidence.** Zone confidence comes from the zone's mean score, not from ground truth.
    """)

    thr = (summary or {}).get('score_threshold_value')
    q = (summary or {}).get('score_threshold_quantile')
    cb = (summary or {}).get('confidence_breakdown', {}) or {}
    cb_txt = ' | '.join(f"{k}: {v}" for k, v in cb.items()) or '-'
    if thr is not None:
        st.markdown(f"""
        <div class='card'><span class='tag'>CURRENT RUN</span><br><br>
        Threshold quantile <b>q = {q}</b> -> score threshold <b>{thr:.4f}</b><br>
        Detections <b>{(summary or {}).get('total_detections', '-')}</b> &nbsp;|&nbsp;
        Ranking <b>{(summary or {}).get('ranking_strategy', '-')}</b> &nbsp;|&nbsp;
        Confidence breakdown <b>{cb_txt}</b><br>
        Score map <b>{((validation or {}).get('score_stats') or {}).get('valid_pixels', 19680075):,} valid pixels</b>
        (mean {(((validation or {}).get('score_stats') or {}).get('mean') or 0):.3f},
        p95 {(((validation or {}).get('score_stats') or {}).get('p95') or 0):.3f})
        </div>
        """, unsafe_allow_html=True)
        st.write('')

    st.markdown('**Baseline model quality (spatial 25x25 block cross-validation)**')
    if metrics:
        mdf = pd.DataFrame({
            'Metric': ['ROC-AUC', 'Accuracy', 'Precision', 'Recall', 'F1',
                       'Train samples', 'Test samples', 'Test positives', 'Test background'],
            'Value': [metrics.get('roc_auc'), metrics.get('accuracy'), metrics.get('precision'),
                      metrics.get('recall'), metrics.get('f1'), metrics.get('train_samples'),
                      metrics.get('test_samples'), metrics.get('test_positive'), metrics.get('test_background')],
            'How to read it': [
                'Ranking quality: 0.5 = random, 1.0 = perfect separation.',
                'Share of all test pixels classified correctly.',
                'Of pixels called positive, how many really are positive.',
                'Of real positives, how many the model finds (the cautious metric here).',
                'Harmonic mean of precision and recall.',
                'Number of labelled pixels used to fit the forest.',
                'Number held out in spatially separate blocks.',
                'Positive (mineral-associated) test pixels.',
                'Background test pixels.',
            ],
        }).round(4)
        st.dataframe(mdf, hide_index=True, use_container_width=True)
    else:
        st.info('Model metrics not found.')

    st.markdown('**How to read a score and a confidence label**')
    st.markdown("""
    - A score of **0.95** does not mean "95% chance of copper". It means the pixel looks strongly
      like the mineral-associated class learned from the training samples, relative to the rest of
      this scene.
    - **High** confidence means the zone's mean score is >= 0.85, **Medium** >= 0.65, otherwise
      **Low**. Because detections come from the top 5% of scores, most zones come out High - the
      label describes score strength, not drill-ready certainty.
    - Zone **area** is the pixel footprint of the connected anomaly (hectares), not the size of a
      deposit.
    """)
    st.write('')

    st.markdown('### 3. Validation - how the outputs were checked')
    st.markdown("""
    Validation runs in three layers inside `run_validation.py`:
    **output integrity** (files, schema, coordinates, geometry, score ranges),
    **baseline model quality** (held-out spatial metrics),
    and **reference-evidence agreement** (do known workings score higher than background?).
    A fourth layer - held-out workings and threshold sensitivity - runs separately in
    `run_robustness.py` and is summarised in section 3b.

    It is *reference-evidence* validation: the known workings are used as a benchmark, not as
    independent proof of new mineralisation. That distinction matters and is stated on the
    Validation Details tab.
    """)

    ev = (validation or {}).get('detection_evidence', {})
    if validation:
        v1, v2 = st.columns(2)
        v1.metric('Automated checks passed', f"{validation.get('checks_passed')}/{validation.get('checks_total')}")
        v2.metric('Scorable workings', f"{ev.get('scorable_workings_count', '-')}/{ev.get('known_workings_count', '-')}")
        v3, v4 = st.columns(2)
        v3.metric('Score lift at workings', f"{(ev.get('score_lift_at_workings') or 0):.2f}x")
        v4.metric('AUC proxy', f"{(ev.get('auc_proxy_workings_vs_background') or 0):.3f}")
        if ev.get('workings_unscorable_no_data'):
            st.caption(f"{ev['workings_unscorable_no_data']} known workings fall on masked / no-data satellite pixels and are excluded from score statistics.")
        st.write('')

    st.markdown('**What each validation number means**')
    st.dataframe(pd.DataFrame([
        ['Score lift at workings', f"{(ev.get('score_lift_at_workings') or 0):.2f}x"],
        ['AUC proxy', f"{(ev.get('auc_proxy_workings_vs_background') or 0):.3f}"],
        ['Top-5% capture',
         f"{(ev.get('capture_curve', {}).get('top_5pct', {}) or {}).get('workings_captured_pct', '-')}%"],
        ['Capture lift',
         f"{(ev.get('capture_curve', {}).get('top_5pct', {}) or {}).get('lift_vs_random', '-')}x"],
        ['Workings within 2 km',
         f"{ev.get('workings_within_2km_of_any_detection', '-')}/{ev.get('known_workings_count', '-')}"],
        ['Mean nearest detection',
         f"{(ev.get('mean_nearest_detection_km_from_workings') or 0):.2f} km"],
        ['Detections >5 km from a working',
         f"{ev.get('detections_new_area_gt5km', '-')}"],
    ], columns=['Metric', 'This run']), hide_index=True, use_container_width=True)

    st.markdown(f"""
    - **Score lift at workings** - mean score at known workings ({ev.get('working_score_mean', 0):.3f})
      divided by the background mean ({ev.get('background_score_mean', 0):.3f}). 1.0x means no signal;
      the higher the value, the more the known workings sit in high-prospectivity ground.
    - **AUC proxy** - chance that a known working scores above a random background pixel.
      0.5 is a coin flip, 1.0 is perfect separation.
    - **Top-5% capture** - share of the scorable known workings ({ev.get('scorable_workings_count', '-')} of
      {ev.get('known_workings_count', '-')}) that fall inside the highest-scoring 5% of the mapped area.
      It measures exploration efficiency: how little ground you must inspect.
    - **Capture lift** - the same capture expressed as a multiple of random selection.
    - **Workings within 2 km** - how many known workings fall within 2 km of a detected zone's actual
      pixels (not its centroid).
    - **Mean nearest detection** - average distance from a known working to its closest detected pixel.
    - **Detections >5 km from a working** - zones outside the training cluster. Most are genuinely
      new areas, but they are broad, unvalidated leads rather than confirmed targets.
    """)

    cap = ev.get('capture_curve', {})
    if cap:
        st.markdown('**Capture curve - how much of the known evidence the ranked area contains**')
        st.dataframe(pd.DataFrame([
            {'Top area': k, 'Score threshold': round(v['threshold'], 4),
             'Workings captured (%)': v['workings_captured_pct'], 'Lift vs random': v['lift_vs_random']}
            for k, v in cap.items()
        ]), hide_index=True, use_container_width=True)

    with st.expander('The automated checks - what they cover', expanded=False):
        st.markdown("""
        The checks are grouped into six families:
        - **Output files exist** - detections CSV, GeoJSON, summary JSON, overlay PNG, prospectivity map.
        - **Schema and integrity** - required columns, non-empty results, unique target IDs, consistent
          mineral label, positive areas.
        - **Score sanity** - mean and max scores inside 0-1, max >= mean, within-zone p10/median/p90
          ordering, non-negative spread, raster within 0-1 with valid pixels.
        - **Geometry sanity** - valid GeoJSON feature count (bbox + point per detection), allowed geometry
          types, coordinates inside the expected Rajasthan bounds, and one true zone polygon per detection
          whose area matches the pixel-count area within 10%.
        - **Model quality** - baseline ROC-AUC >= 0.70, precision >= 0.50, accuracy >= 0.60 on held-out blocks.
        - **Reference-evidence agreement** - workings loaded with correct CRS, AUC proxy >= 0.60,
          top-5% capture lift >= 1, working-score lift >= 1.
        """)
        if not checks_df.empty:
            st.dataframe(checks_df, hide_index=True, use_container_width=True)
    st.write('')

    st.markdown('### 3b. Robustness - what happens when known workings are held out')
    if not robustness:
        st.info('No robustness report yet. Run `python run_robustness.py` or click **Run robustness** in the sidebar.')
    else:
        dc = robustness.get('data_coverage', {}) or {}
        ho = robustness.get('holdout', {}) or {}
        pooled = ho.get('pooled', {}) or {}
        base = ho.get('baseline', {}) or {}
        sens = (robustness.get('sensitivity', {}) or {}).get('rows', []) or []
        rank = robustness.get('ranking_diagnostic', []) or []
        st.markdown(f"""
        The earlier validation scores every known working with a model that already saw it. This
        held-out test removes a spatial group of workings (and positive samples within 150 m) from
        training, retrains, then asks whether the unseen workings still score in the top 5%.

        - **Satellite coverage:** {dc.get('valid_pixels', 0):,} of {dc.get('total_pixels', 0):,} pixels are real data
          ({((dc.get('valid_fraction') or 0) * 100):.1f}%). The rest is all-zero fill and is masked.
        - **Scorable workings:** {dc.get('known_workings_scorable', '-')} of {dc.get('known_workings_total', '-')}.
          {dc.get('known_workings_excluded_no_data', '-')} fall on masked pixels and cannot be scored.
        - **Held-out signal:** pooled AUC {pooled.get('auc_workings_vs_background', 0):.3f}, mean score
          {pooled.get('working_score_mean', 0):.3f}, capture {pooled.get('working_capture_pct_min', 0):.0f}-{pooled.get('working_capture_pct_max', 0):.0f}% across folds.
        - **In-sample baseline:** capture {base.get('working_capture_pct', 0):.1f}%, AUC {base.get('auc_workings_vs_background', 0):.3f}.
          The gap is the optimism that comes from scoring training sites.
        """)
        folds = ho.get('folds', []) or []
        if folds:
            st.dataframe(pd.DataFrame([{
                'Fold': f"F{row['fold']}", 'Workings held out': row['n_test_workings'],
                'Capture (%)': row['working_capture_pct'], 'AUC': row['auc_workings_vs_background'],
                'Lift': row['working_lift'],
            } for row in folds]), hide_index=True, use_container_width=True)
        if sens:
            st.markdown('**Threshold sensitivity**')
            st.dataframe(pd.DataFrame([{
                'Quantile': row['quantile'], 'Min zone px': row['min_zone_pixels'],
                'Workings captured (%)': row['workings_captured_pct'],
                'Mask IoU vs baseline': row['mask_iou_vs_baseline'],
            } for row in sens]), hide_index=True, use_container_width=True)
        if rank:
            st.markdown('**Zone-ranking diagnostic**')
            rdf = pd.DataFrame(rank).rename(columns={
                'strategy': 'Ranking rule',
                'n_zones': 'Zones',
                'total_area_ha': 'Total area (ha)',
                'median_area_ha': 'Median zone (ha)',
                'min_area_ha': 'Min zone (ha)',
                'max_area_ha': 'Max zone (ha)',
                'mean_score': 'Mean score',
                'known_workings_inside_pct': 'Workings inside (%)',
            })[['Ranking rule', 'Zones', 'Total area (ha)', 'Median zone (ha)', 'Workings inside (%)']]
            st.dataframe(rdf, hide_index=True, use_container_width=True)
            st.warning('The diagnostic is kept as evidence for the ranking change. Mean-score ranking '
                       'selected tiny specks (median 0.07 ha) that contained none of the known workings; '
                       'area x mean ranking selects coherent zones that contain most of them. The default '
                       'now uses area x mean and a 25-pixel minimum zone size.')
    st.write('')

    st.markdown('### 3c. Statistical uncertainty - what the global numbers hide')
    if not stats:
        st.info('No statistical report yet. Run `python run_statistics.py` or click '
                '**Run statistical audit** in the sidebar.')
    else:
        _g = (stats.get('spatial_confound', {}) or {}).get('global', {}) or {}
        _l2 = (stats.get('spatial_confound', {}) or {}).get('local_2km', {}) or {}
        _ls = (stats.get('local_enrichment', {}) or {}).get('summary', {}) or {}
        _null = (stats.get('spatial_null', {}) or {}).get('compact_cluster', {}) or {}
        _bench = {m.get('model'): m for m in (stats.get('model_benchmark', {}) or {}).get('models', []) or []}
        _rf = _bench.get('RandomForest', {}) or {}
        _dist = _bench.get('Distance_only', {}) or {}
        st.markdown(f"""
        A high global AUC is not enough on its own. Three checks change the interpretation:

        1. **Spatial confound.** Global model AUC is **{_g.get('model_auc', 'n/a')}**, but a trivial
           distance-to-training-cluster baseline reaches **{_g.get('distance_only_auc', 'n/a')}**.
           The global number is therefore dominated by proximity to the single labelled cluster.
        2. **Local discrimination.** Within 2 km the model AUC falls to **{_l2.get('model_auc', 'n/a')}**.
           The annulus test is more informative: workings score above their immediate surroundings
           with paired AUCs of roughly 0.73-0.87, and the median local enrichment is
           **{_ls.get('median_local_enrichment', 'n/a')}** score units. This is real but modest local signal.
        3. **Spatial null.** A compact-cluster null (same number of pixels, same local clustering)
           captures only **{_null.get('null_capture_mean', 'n/a')}%** of a random draw on average versus
           **{_null.get('observed_capture_pct', 'n/a')}%** observed (empirical p =
           **{_null.get('p_capture_empirical', 'n/a')}**). The high-score region is therefore
           concentrated at the known cluster - expected, because the labels come from there.

        The benchmark adds a second warning: the Random Forest's global AUC is
        **{_rf.get('auc_global_mean', 'n/a')}** and its local AUC is **{_rf.get('auc_local_2km_mean', 'n/a')}**,
        while the distance-only baseline reaches **{_dist.get('auc_global_mean', 'n/a')}** globally.
        The model is a useful district-scale screening layer, but it does not yet beat spatial
        proximity as a generalising mineral discriminator. Independent positives and negatives
        outside this cluster are the single most valuable next dataset.
        """)
        st.caption('Confidence intervals, calibration and permutation importance are on the '
                   'Methods & Uncertainty tab. The q=0.95 threshold is a choice, not a uniquely '
                   'correct value; see the robustness sensitivity analysis.')

    st.markdown('### 4. What the outputs mean - and what they do not')
    st.markdown("""
    **They mean:** model-derived prospectivity zones that are internally consistent and reproduce
    the known copper workings far better than chance at the threshold level. Ranking is now
    area-aware, so the zones are coherent, but they are broad envelopes (roughly 25-1,600 ha),
    not individual drill targets.

    **They do not mean:** proven mineralisation, a resource estimate, or a drill target. The label
    "Copper-associated alteration (prototype)" comes from a single-class prospectivity model, not a
    multi-mineral classifier. Known workings are used both as training labels and as validation
    reference, so the agreement is partly circular. Independent field sampling, petrography and
    drilling data are required before any economic claim.

    **Four limitations found by the robustness and statistical analyses:**
    1. Only about half of the AOI has usable Sentinel-2 data; the eastern half is fill. Workings on
       that fill (about one in five) cannot be scored at all.
    2. Held-out capture is lower than the in-sample number and varies from 50% to 81% across spatial
       folds. The model generalises, but not uniformly across the belt.
    3. The area-ranked zones are intentionally broad: the largest is about 1,600 ha. Splitting large
       zones into smaller, ranked sub-targets (or tuning a 500 m grid) is the next targeting step.
    4. All labelled positives sit in one ~1 km cluster, so global AUC/lift is spatially confounded.
       The distance-only baseline matches or beats the model globally; the local annulus evidence is
       the defensible result, and it is more modest.
    """)
    st.write('')

    st.markdown('### 5. Re-running and reproducing')
    st.markdown("""
    From `C:\\RIE` with the project virtual environment:
    ```powershell
    .\\.venv\\Scripts\\python.exe run_detection.py
    .\\.venv\\Scripts\\python.exe run_validation.py
    .\\.venv\\Scripts\\python.exe run_robustness.py
    .\\.venv\\Scripts\\python.exe run_statistics.py
    .\\.venv\\Scripts\\streamlit.exe run app/rie_full_dashboard.py
    ```
    All scripts default to `config/detection.yaml`. Key artefacts: `outputs/detections/mineral_detections.csv`
    / `.geojson`, `mineral_detection_zones.geojson`, `detection_summary.json`, `validation_report.json`,
    `validation_checks.csv`, `detection_evidence.csv`, `outputs/robustness/robustness_report.json`,
    `outputs/statistics/statistics_report.json`, and the
    prospectivity raster `outputs/maps/rie_khetri_satellite_prospectivity.tif`.
    """)

    with st.expander('Glossary', expanded=False):
        st.markdown("""
        - **Prospectivity score** - model output in 0-1 expressing relative similarity to the
          mineral-associated class; not a probability of economic mineralisation.
        - **Quantile threshold (q = 0.95)** - keeps the highest-scoring 5% of valid pixels as candidates.
        - **Connected component** - adjacent pixels above the threshold grouped into one zone.
        - **Spatial block cross-validation** - train/test split by geographic blocks so nearby pixels
          cannot inflate accuracy.
        - **Score lift** - working mean score divided by background mean score.
        - **AUC proxy** - ranking-based separation of workings versus background; 0.5 is chance.
        - **Capture curve** - share of known workings contained in the top X% of scored area.
        - **Block bootstrap** - resampling spatial blocks (not pixels) to obtain confidence intervals
          that respect spatial autocorrelation.
        - **Spatial null / compact-cluster null** - random valid locations with similar local
          clustering, used to ask whether the observed match is unusual.
        - **Distance-only baseline** - a score based only on distance to the training cluster; if it
          matches the model, global AUC is confounded by proximity.
        - **Local annulus enrichment** - working score minus the score in rings around the working.
        - **Permutation importance** - AUC drop when a feature is shuffled on held-out blocks.
        - **Calibration / Brier / ECE** - whether predicted probabilities match observed rates;
          measured here on a balanced training distribution, not deposit prevalence.
        - **Tree-vote spread** - disagreement among Random Forest trees; an instability measure, not
          geological uncertainty.
        - **Reference evidence** - known occurrences used as a benchmark, not independent ground truth.
        """)

    st.markdown("""
    <div class='card'><span class='tag'>FULL TECHNICAL SPECIFICATION</span><br><br>
    <code>docs/RIE_Technical_Specification.pdf</code> documents the inputs, feature engineering,
    model, detection logic, validation, robustness tests and statistical audit. Every number in it is
    read from the generated reports at build time. Rebuild it with
    <code>python scripts/build_technical_pdf.py</code>.
    </div>
    """, unsafe_allow_html=True)

    g1, g2 = st.columns(2)
    with g1:
        if LANG_PDF.exists():
            st.download_button('Download this reference (PDF)', LANG_PDF.read_bytes(), 'RIE_Languages_Algorithms.pdf', 'application/pdf', key='guide_lang_pdf')
    with g2:
        if SPEC_PDF.exists():
            st.download_button('Download technical specification (PDF)', SPEC_PDF.read_bytes(), 'RIE_Technical_Specification.pdf', 'application/pdf', key='guide_spec_pdf')

    st.caption('Guide reflects the current run. Numbers are read live from the generated outputs, so they update when you re-run detection or validation.')

# Export
st.subheader('Exports')
e1,e2,e3 = st.columns(3)
with e1:
    st.download_button('Detections CSV', fdet.to_csv(index=False).encode('utf-8'), 'rie_copper_khetri_detections.csv', 'text/csv')
with e2:
    if DETECTION_GEOJSON.exists():
        st.download_button('Detections GeoJSON', DETECTION_GEOJSON.read_bytes(), 'rie_copper_khetri_detections.geojson', 'application/geo+json')
with e3:
    if DETECTION_ZONES.exists():
        st.download_button('Zone polygons', DETECTION_ZONES.read_bytes(), 'rie_copper_khetri_zone_polygons.geojson', 'application/geo+json')
e4,e5,e6,e7 = st.columns(4)
with e4:
    if VALIDATION_JSON.exists():
        st.download_button('Validation JSON', VALIDATION_JSON.read_bytes(), 'rie_validation_report.json', 'application/json')
with e5:
    if ROBUSTNESS_JSON.exists():
        st.download_button('Robustness JSON', ROBUSTNESS_JSON.read_bytes(), 'rie_robustness_report.json', 'application/json')
with e6:
    if STATS_JSON.exists():
        st.download_button('Statistics JSON', STATS_JSON.read_bytes(), 'rie_statistics_report.json', 'application/json')
with e7:
    report_bundle = {'summary': summary, 'validation': validation, 'robustness': robustness,
                     'statistics': stats, 'model_metrics': metrics,
                     'detections': fdet.to_dict(orient='records'),
                     'zone_polygons': str(DETECTION_ZONES)}
    st.download_button('Full report bundle', json.dumps(report_bundle, indent=2).encode('utf-8'), 'rie_full_report_bundle.json', 'application/json')
p1, p2 = st.columns(2)
with p1:
    if SPEC_PDF.exists():
        st.download_button('Technical specification (PDF)', SPEC_PDF.read_bytes(), 'RIE_Technical_Specification.pdf', 'application/pdf', key='export_spec_pdf')
with p2:
    if LANG_PDF.exists():
        st.download_button('Languages & algorithms (PDF)', LANG_PDF.read_bytes(), 'RIE_Languages_Algorithms.pdf', 'application/pdf', key='export_lang_pdf')

st.caption('RIE Mineral Intelligence Prototype - Copper, Khetri Copper Belt, Rajasthan. Predictions are model-derived prospectivity detections and require ground validation.')
