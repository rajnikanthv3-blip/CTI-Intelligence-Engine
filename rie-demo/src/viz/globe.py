"""3D globe + terrain helpers for the RIE dashboard (pure Plotly, no tiles).

The globe is a real 3D sphere rendered with go.Surface. Land outlines come from a
bundled Natural Earth 110m GeoJSON (public domain) so it works fully offline.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import numpy as np
import plotly.graph_objects as go

OCEAN_SCALE = [[0.0, "#081826"], [0.55, "#0e2f45"], [1.0, "#164a63"]]
LAND_COLOR = "#3f7a5f"
LAND_COLOR_DIM = "#2f5a47"
INDIA_COLOR = "#f6c343"
AOI_COLOR = "#ff4d2e"
WORKING_COLOR = "#00e5ff"


# --------------------------------------------------------------------------- data
def load_rings(path: Path, iso_a3: Optional[Sequence[str]] = None) -> List[np.ndarray]:
    """Return a list of (N, 2) lon/lat rings from a GeoJSON file (no shapely needed)."""
    path = Path(path)
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    keep = set(iso_a3) if iso_a3 else None
    rings: List[np.ndarray] = []
    for feat in data.get("features", []):
        props = feat.get("properties") or {}
        if keep is not None:
            code = props.get("ISO_A3") or props.get("ADM0_A3")
            if code not in keep:
                continue
        geom = feat.get("geometry") or {}
        gtype = geom.get("type")
        if gtype == "Polygon":
            polys = [geom.get("coordinates", [])]
        elif gtype == "MultiPolygon":
            polys = geom.get("coordinates", [])
        else:
            continue
        for poly in polys:
            for ring in poly:
                arr = np.asarray(ring, dtype=float)
                if arr.ndim == 2 and arr.shape[1] >= 2 and arr.shape[0] >= 3:
                    rings.append(arr[:, :2])
    return rings


# --------------------------------------------------------------------------- math
def lonlat_to_xyz(lon, lat, radius: float = 1.0):
    """Spherical -> cartesian. Longitude/latitude in degrees."""
    lon = np.radians(np.asarray(lon, dtype=float))
    lat = np.radians(np.asarray(lat, dtype=float))
    cl = np.cos(lat)
    return (
        radius * cl * np.cos(lon),
        radius * cl * np.sin(lon),
        radius * np.sin(lat),
    )


def _camera(center_lon: float, center_lat: float, distance: float):
    x, y, z = lonlat_to_xyz(center_lon, center_lat, distance)
    return dict(eye=dict(x=float(x), y=float(y), z=float(z)), up=dict(x=0, y=0, z=1))


def sphere_surface(n_lon: int = 96, n_lat: int = 48, radius: float = 0.999):
    u = np.linspace(-180.0, 180.0, n_lon)
    v = np.linspace(-90.0, 90.0, n_lat)
    U, V = np.meshgrid(u, v)
    X, Y, Z = lonlat_to_xyz(U, V, radius)
    return X, Y, Z


def _rings_traces(rings: Iterable[np.ndarray], radius: float, color: str, width: float,
                  name: str, show_legend: bool) -> List[go.Scatter3d]:
    traces: List[go.Scatter3d] = []
    for i, ring in enumerate(rings):
        x, y, z = lonlat_to_xyz(ring[:, 0], ring[:, 1], radius)
        traces.append(
            go.Scatter3d(
                x=x, y=y, z=z,
                mode="lines",
                line=dict(color=color, width=width),
                name=name,
                legendgroup=name,
                showlegend=bool(show_legend and i == 0),
                hoverinfo="skip",
            )
        )
    return traces


def _graticule(radius: float = 1.001, color: str = "#173a50", width: float = 1.0):
    traces = []
    lats = np.linspace(-80, 80, 40)
    for lon in range(-180, 180, 30):
        x, y, z = lonlat_to_xyz(np.full_like(lats, lon), lats, radius)
        traces.append(go.Scatter3d(x=x, y=y, z=z, mode="lines",
                                   line=dict(color=color, width=width),
                                   hoverinfo="skip", showlegend=False))
    lons = np.linspace(-180, 180, 120)
    for lat in (-60, -30, 0, 30, 60):
        x, y, z = lonlat_to_xyz(lons, np.full_like(lons, lat), radius)
        traces.append(go.Scatter3d(x=x, y=y, z=z, mode="lines",
                                   line=dict(color=color, width=width),
                                   hoverinfo="skip", showlegend=False))
    return traces


# --------------------------------------------------------------------------- globe
def build_globe_figure(
    land_rings: List[np.ndarray],
    india_rings: List[np.ndarray],
    detections,
    workings,
    aoi_lon: float = 75.85,
    aoi_lat: float = 28.05,
    focus: str = "Khetri AOI",
    spin_deg: float = 0.0,
    show_land: bool = True,
    show_graticule: bool = True,
    show_detections: bool = True,
    show_workings: bool = True,
    score_scale: Optional[list] = None,
) -> go.Figure:
    """Build an interactive 3D globe with the Khetri AOI and predictions."""
    fig = go.Figure()

    X, Y, Z = sphere_surface()
    fig.add_trace(
        go.Surface(
            x=X, y=Y, z=Z,
            surfacecolor=np.zeros_like(X),
            colorscale=OCEAN_SCALE,
            showscale=False,
            lighting=dict(ambient=0.75, diffuse=0.9, specular=0.05, roughness=1.0),
            lightposition=dict(x=2.0, y=2.0, z=2.0),
            hoverinfo="skip",
            name="Earth",
            showlegend=False,
        )
    )

    if show_graticule:
        for tr in _graticule():
            fig.add_trace(tr)

    if show_land:
        fig.add_traces(_rings_traces(land_rings, 1.002, LAND_COLOR, 1.7, "Land", True))
    if india_rings:
        fig.add_traces(_rings_traces(india_rings, 1.004, INDIA_COLOR, 3.0, "India", True))

    # AOI halo + beam + label
    theta = np.linspace(0, 2 * np.pi, 90)
    halo_lon = aoi_lon + 0.42 * np.cos(theta) / max(np.cos(np.radians(aoi_lat)), 0.2)
    halo_lat = aoi_lat + 0.42 * np.sin(theta)
    hx, hy, hz = lonlat_to_xyz(halo_lon, halo_lat, 1.012)
    fig.add_trace(go.Scatter3d(
        x=hx, y=hy, z=hz, mode="lines",
        line=dict(color=AOI_COLOR, width=5), name="Khetri AOI",
        hovertemplate="Khetri Copper Belt AOI<extra></extra>",
    ))
    bx, by, bz = lonlat_to_xyz([aoi_lon, aoi_lon], [aoi_lat, aoi_lat], [1.0, 1.13])
    fig.add_trace(go.Scatter3d(
        x=bx, y=by, z=bz, mode="lines",
        line=dict(color=AOI_COLOR, width=3), showlegend=False, hoverinfo="skip",
    ))
    lx, ly, lz = lonlat_to_xyz(aoi_lon, aoi_lat, 1.15)
    fig.add_trace(go.Scatter3d(
        x=[lx], y=[ly], z=[lz], mode="text", text=["Khetri"],
        textfont=dict(color=AOI_COLOR, size=11), showlegend=False, hoverinfo="skip",
    ))

    if show_detections and detections is not None and len(detections) > 0:
        d = detections
        lons = d["centroid_lon"].to_numpy(dtype=float)
        lats = d["centroid_lat"].to_numpy(dtype=float)
        scores = d["score_mean"].to_numpy(dtype=float)
        areas = d["area_ha"].to_numpy(dtype=float) if "area_ha" in d else np.ones(len(d))
        sizes = np.clip(5.0 + 3.2 * np.sqrt(np.maximum(areas, 0.01)), 5, 16)
        dx, dy, dz = lonlat_to_xyz(lons, lats, 1.022)
        hover = [
            f"{r.target_id}<br>Score: {r.score_mean:.3f}<br>Confidence: {r.confidence}<br>"
            f"Lat/Lon: {r.centroid_lat:.4f}, {r.centroid_lon:.4f}"
            for r in d.itertuples()
        ]
        fig.add_trace(go.Scatter3d(
            x=dx, y=dy, z=dz, mode="markers",
            marker=dict(
                size=sizes, color=scores,
                colorscale=score_scale or [[0, "#1d2a3a"], [0.5, "#f6c343"], [1, "#ff2d2d"]],
                cmin=0.5, cmax=1.0, opacity=0.95,
                colorbar=dict(title="Prediction<br>score", thickness=12, len=0.55,
                              x=1.02, y=0.5),
                line=dict(width=0.6, color="white"),
            ),
            text=hover, hovertemplate="%{text}<extra></extra>",
            name="Predicted detections",
        ))

    if show_workings and workings is not None and len(workings) > 0:
        wl = workings
        wx, wy, wz = lonlat_to_xyz(
            wl["lon"].to_numpy(dtype=float), wl["lat"].to_numpy(dtype=float), 1.014
        )
        fig.add_trace(go.Scatter3d(
            x=wx, y=wy, z=wz, mode="markers",
            marker=dict(size=3.2, color=WORKING_COLOR, symbol="circle", opacity=0.85,
                        line=dict(width=0)),
            hovertemplate="Known copper working<extra></extra>",
            name="Known workings",
        ))

    presets = {
        "Khetri AOI": (aoi_lon, aoi_lat, 2.35),
        "India": (79.0, 22.0, 2.6),
        "World": (20.0, 12.0, 2.9),
    }
    clon, clat, dist = presets.get(focus, presets["Khetri AOI"])
    clon = ((clon + spin_deg + 180.0) % 360.0) - 180.0

    fig.update_layout(
        template="plotly_dark",
        height=720,
        margin=dict(l=0, r=0, t=0, b=0),
        showlegend=True,
        legend=dict(orientation="h", y=0.01, x=0.0, font=dict(size=9),
                    bgcolor="rgba(8,20,30,0.65)", borderwidth=0),
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            aspectmode="cube",
            camera=_camera(clon, clat, dist),
            dragmode="orbit",
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


# --------------------------------------------------------------------------- terrain improvements
def terrain_aspect(lons: np.ndarray, lats: np.ndarray, elevation: np.ndarray, exaggeration: float):
    """Compute sensible Plotly aspect ratios for a geographic terrain surface."""
    lat0 = float(np.nanmean(lats))
    x_span_m = max(1.0, float(np.nanmax(lons) - np.nanmin(lons)) * 111320.0 * np.cos(np.radians(lat0)))
    y_span_m = max(1.0, float(np.nanmax(lats) - np.nanmin(lats)) * 110570.0)
    z_span = float(np.nanmax(elevation) - np.nanmin(elevation)) if np.isfinite(elevation).any() else 1.0
    base = max(x_span_m, y_span_m)
    return dict(
        x=x_span_m / base,
        y=y_span_m / base,
        z=float(np.clip(9.0 * (z_span * exaggeration) / base, 0.03, 0.30)),
    )
