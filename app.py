#!/usr/bin/env python3
"""
Algeria Wildfire Analysis — Streamlit App
------------------------------------------------------
The displayed period is derived from the data, not hardcoded: it spans the
union of the burned-area record (MCD64A1) and the ignition record (FIRMS).
Rewritten to use pre-aggregated Parquet files instead of raw GeoTIFF rasters.
Dashboard startup: < 1 second (previously: minutes).

Data source: MODIS MCD64A1 (burned area) + MCD12Q1 (land cover) via Google Earth Engine
Spatial resolution: ADM1 (wilaya) and ADM2 (commune) level

Author: Zakaria Matougui, researcher at Territory Planning Research Centre
        (CRAT), Algeria
"""
from __future__ import annotations

import calendar
import json
import math
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Algeria Wildfire Analysis",
    page_icon="🔥",
    layout="wide",
    # "auto", not "expanded": on a phone the sidebar is a full-width
    # drawer, so forcing it open buries the dashboard behind Controls.
    initial_sidebar_state="auto",
)

# ── Chrome ────────────────────────────────────────────────────────────────────
# The section switch is this dashboard's primary navigation, but Streamlit sizes
# a radio like any other one — 14 px text and a 16 px mark — so it read as one
# more filter. Scaled through the widget's own st-key-main_view class, so the
# sidebar filters and the in-section metric radios keep the default size.
#
# Two selectors per rule because Streamlit changed the radio's internals: it
# used to render BaseWeb (label[data-baseweb="radio"], mark as the label's first
# div) and now renders React Aria (label[data-testid="stRadioOption"]). Both are
# matched; whichever is absent simply never applies.
#
# The React Aria mark is found by what it sits next to, not by how deep it is.
# Its wrapper depth has already changed once under a fixed selector, which then
# landed on the inner dot instead of the ring: on 1.68 the dot was stretched to
# 20 x 14 px inside a 16 px ring and every option rendered as "( )". The mark
# is always the element just before the option's text, so :has(+ text) holds
# however many wrappers Streamlit adds or removes around it.
#
# Sizes are in rem, not multiples of the inherited size, because the two
# versions disagree on the default (16 px then, 14 px now) and the switch should
# not silently shrink under us again. They are also the largest that keep all
# five sections on one row inside Streamlit's 810 px content column with the
# sidebar open; past that it wraps 4+1, which reads as a mistake.
st.markdown(
    """
    <style>
    .st-key-main_view div[role="radiogroup"] {
        flex-wrap: wrap;
        gap: 0.5rem 0.85rem;
    }
    /* The BaseWeb version spaces options with a margin on each label, which
       stacks on top of the gap above; spacing is handed to the gap alone. */
    .st-key-main_view label[data-baseweb="radio"],
    .st-key-main_view [data-testid="stRadioOption"] {
        margin-right: 0;
    }
    .st-key-main_view label[data-baseweb="radio"] p,
    .st-key-main_view [data-testid="stRadioOption"] p {
        font-size: 1.125rem;
        font-weight: 600;
    }
    /* The mark is the widget library's and sized in px, so it has to be scaled
       by hand or it stays a dot next to grown text. */
    .st-key-main_view label[data-baseweb="radio"] > div:first-of-type,
    .st-key-main_view [data-testid="stRadioOption"]
        div:has(+ [data-testid="stMarkdownContainer"]) {
        height: 1.25rem;
        width: 1.25rem;
        flex-shrink: 0;
    }
    .st-key-main_view label[data-baseweb="radio"] > div:first-of-type > div,
    .st-key-main_view [data-testid="stRadioOption"]
        div:has(+ [data-testid="stMarkdownContainer"]) > div {
        height: 0.5rem;
        width: 0.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Constants ─────────────────────────────────────────────────────────────────
DATA_DIR = Path("data")
IGNITION_FILE = DATA_DIR / "ignitions.parquet"
DAILY_FILE = DATA_DIR / "event_daily.parquet"   # per-event growth curves
WEATHER_FILE = DATA_DIR / "fire_weather.parquet"   # ERA5, by fetch_weather.py
SENSOR_CHECK_FILE = DATA_DIR / "sensor_check.parquet"   # by sensor_check.py

# Algeria's fire season. August dominates, but June through September is where
# essentially all of the burned area sits, and a season-window comparison is
# less noisy than a single month.
FIRE_SEASON = (6, 7, 8, 9)
# FAO GAUL 2015 wilaya boundaries, simplified to ~500 m by gee_export.js. Same
# source as the burned-area tables, so the 48 wilayas match the data exactly —
# unlike the old Dz_adm1.shp, which used the post-2019 58-wilaya scheme and left
# ten wilayas permanently unmatched.
PROVINCE_FILE = DATA_DIR / "gaul_adm1.geojson"
# The 1,541 GAUL communes, run through simplify_boundaries.py: the raw export is
# 8 MB and gitignored, and Plotly hands the whole FeatureCollection to the
# browser on every render.
COMMUNE_FILE = DATA_DIR / "gaul_adm2_simple.geojson"

BURN_COLS   = ["burned_forest_km2", "burned_shrubland_km2",
               "burned_cropland_km2", "burned_other_km2", "burned_total_km2"]
BURN_LABELS = {
    "burned_forest_km2":    "Forest",
    "burned_shrubland_km2": "Shrubland",
    "burned_cropland_km2":  "Cropland",
    "burned_other_km2":     "Other",
}
BURN_TYPE_COLS = list(BURN_LABELS.keys())   # excludes burned_total_km2

LC_COLS   = ["forest_km2", "shrubland_km2", "cropland_km2", "other_km2", "total_km2"]
LC_LABELS = {
    "forest_km2":    "Forest",
    "shrubland_km2": "Shrubland",
    "cropland_km2":  "Cropland",
    "other_km2":     "Other",
}
LC_TYPE_COLS = list(LC_LABELS.keys())   # excludes total_km2

ALL_COVERS = ["Forest", "Shrubland", "Cropland", "Other"]

# Column holding the burned area for the user's current land-cover selection.
SEL_COL = "burned_sel_km2"

MONTH_NAMES = {
    1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May",  6: "Jun",
    7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
}

SEASON_ORDER   = ["Spring", "Summer", "Autumn", "Winter"]
SEASON_COLOURS = {
    "Spring": "#52B788",
    "Summer": "#E63946",
    "Autumn": "#F4A261",
    "Winter": "#90E0EF",
}
COVER_COLOURS = {
    "Forest":    "#2D6A4F",
    "Shrubland": "#95D5B2",
    "Cropland":  "#F4A261",
    "Other":     "#ADB5BD",
}

NODATA_FILL = "#E9ECEF"
NODATA_LINE = "#ADB5BD"
HIGHLIGHT   = "#1D3557"
PARTIAL_FILL = "#C9CCD1"   # incomplete final year

ALL_WILAYAS = "All Wilayas"
ALL_COMMUNES = "All"

# ── Streamlit compatibility ───────────────────────────────────────────────────
# `use_container_width` is deprecated from Streamlit 1.49 in favour of
# `width="stretch"`. Pick the right keyword at import time so the app runs on
# both old and new releases.
def _streamlit_version() -> Tuple[int, int]:
    parts = st.__version__.split(".")
    try:
        return int(parts[0]), int(parts[1])
    except (IndexError, ValueError):
        return (0, 0)


STRETCH = ({"width": "stretch"} if _streamlit_version() >= (1, 49)
           else {"use_container_width": True})


# ── Data loading ──────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_data():
    b1  = pd.read_parquet(DATA_DIR / "burned_area_adm1.parquet")
    b2  = pd.read_parquet(DATA_DIR / "burned_area_adm2.parquet")
    lc1 = pd.read_parquet(DATA_DIR / "landcover_adm1.parquet")
    lc2 = pd.read_parquet(DATA_DIR / "landcover_adm2.parquet")
    with open(DATA_DIR / "admin_hierarchy.json", encoding="utf-8") as f:
        hierarchy = json.load(f)
    return b1, b2, lc1, lc2, hierarchy


def _polygonal(geom: dict) -> Optional[dict]:
    """Reduce any GeoJSON geometry to its polygonal parts.

    Simplifying in Earth Engine leaves degenerate slivers behind: 40 of the 48
    wilayas come back as a GeometryCollection mixing the real polygon with stray
    Points and LineStrings, which Plotly will not draw. Keep the polygons.
    """
    kind = geom.get("type")
    if kind in ("Polygon", "MultiPolygon"):
        return geom
    if kind == "GeometryCollection":
        parts: List = []
        for sub in geom.get("geometries", []):
            got = _polygonal(sub)
            if got is None:
                continue
            if got["type"] == "Polygon":
                parts.append(got["coordinates"])
            else:
                parts.extend(got["coordinates"])
        return {"type": "MultiPolygon", "coordinates": parts} if parts else None
    return None


def _coords_bounds(geom: dict) -> Tuple[float, float, float, float]:
    xs: List[float] = []
    ys: List[float] = []

    def walk(node) -> None:
        if node and isinstance(node[0], (int, float)):
            xs.append(node[0])
            ys.append(node[1])
        else:
            for child in node:
                walk(child)

    walk(geom["coordinates"])
    return min(xs), min(ys), max(xs), max(ys)


def _merge_bounds(all_bounds) -> Tuple[float, float, float, float]:
    xs0, ys0, xs1, ys1 = zip(*all_bounds)
    return min(xs0), min(ys0), max(xs1), max(ys1)


@st.cache_data(show_spinner=False)
def load_provinces() -> dict:
    """Wilaya boundaries as plain GeoJSON — no geopandas, no shapefile.

    Returns the cleaned FeatureCollection plus per-wilaya bounding boxes, which
    is everything the map needs.
    """
    with open(PROVINCE_FILE, encoding="utf-8") as f:
        raw = json.load(f)

    features, bounds = [], {}
    for feat in raw["features"]:
        geom = _polygonal(feat["geometry"])
        if geom is None:
            continue
        name = str(feat["properties"]["ADM1_NAME"])
        features.append({
            "type": "Feature",
            "id": name,
            "properties": {"ADM1_NAME": name},
            "geometry": geom,
        })
        bounds[name] = _coords_bounds(geom)

    return {
        "geojson": {"type": "FeatureCollection", "features": features},
        "names": [f["properties"]["ADM1_NAME"] for f in features],
        "bounds": bounds,
        "total_bounds": _merge_bounds(list(bounds.values())),
        "geoms": {f["properties"]["ADM1_NAME"]: f["geometry"] for f in features},
    }
@st.cache_data(show_spinner=False)
def load_communes() -> dict:
    """Commune boundaries, in the same shape load_provinces returns.

    Keyed on ADM2_CODE rather than name: 40 names are used by more than one
    commune (45 communes in all, since some names are used three times), so a
    name-keyed map would colour Ain Zitoun in Batna with Ain Zitoun in Souk
    Ahras's fires. Codes are strings because Plotly matches
    `locations` against `featureidkey` values literally, and an int on one side
    with a str on the other silently draws nothing.
    """
    if not COMMUNE_FILE.exists():
        return {}

    with open(COMMUNE_FILE, encoding="utf-8") as f:
        raw = json.load(f)

    features, bounds, labels = [], {}, {}
    for feat in raw["features"]:
        geom = _polygonal(feat["geometry"])
        if geom is None:
            continue
        props = feat["properties"]
        code = str(props["ADM2_CODE"])
        features.append({
            "type": "Feature",
            "id": code,
            "properties": {"ADM2_CODE": code},
            "geometry": geom,
        })
        labels[code] = f"{props['ADM2_NAME']}, {props['ADM1_NAME']}"
        bounds[code] = _coords_bounds(geom)

    return {
        "geojson": {"type": "FeatureCollection", "features": features},
        "keys": [f["properties"]["ADM2_CODE"] for f in features],
        "labels": labels,
        "bounds": bounds,
        "total_bounds": _merge_bounds(list(bounds.values())),
    }


@st.cache_data(show_spinner=False)
def load_ignitions() -> Optional[pd.DataFrame]:
    """FIRMS-derived ignition points, or None if the file has not been built."""
    if not IGNITION_FILE.exists():
        return None
    return pd.read_parquet(IGNITION_FILE)


@st.cache_data(show_spinner=False)
def partial_final_year() -> Optional[Tuple[int, int]]:
    """Detect an incomplete final year in the burned-area record.

    MCD64A1 trails real time by a couple of months, so a fresh export usually
    ends mid-year — but the GEE script emits a row for every month regardless,
    filling absent scenes with zeros. A zero month is therefore ambiguous: it
    can mean "no fires" or "no data".

    The record disambiguates itself. Some months are non-zero in *every*
    complete year (July and August, the core of Algeria's fire season). If one
    of those is empty in the final year, the data stops before it.

    Returns (year, last_covered_month), or None when the final year is complete.
    """
    b1, _, _, _, _ = load_data()
    monthly = (
        b1.groupby(["year", "month"])["burned_total_km2"].sum()
        .unstack(fill_value=0.0)
    )
    if len(monthly.index) < 5:            # too short to calibrate against
        return None

    last = int(monthly.index.max())
    prior = monthly.loc[monthly.index < last]
    always_active = [int(m) for m in monthly.columns if (prior[m] > 0).all()]
    empty_now = [m for m in always_active if monthly.loc[last, m] == 0]
    if not always_active or not empty_now:
        return None
    return last, int(min(empty_now)) - 1


@st.cache_data(show_spinner=False)
def to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialise once per unique frame instead of on every rerun."""
    return df.to_csv(index=False).encode("utf-8")


# ── Land-cover selection helpers ──────────────────────────────────────────────
def selected_burn_cols(categories: Sequence[str]) -> List[str]:
    """Burned-area columns matching the user's land-cover selection."""
    return [c for c in BURN_TYPE_COLS if BURN_LABELS[c] in categories]


def with_selected_total(df: pd.DataFrame, categories: Sequence[str]) -> pd.DataFrame:
    """Attach `SEL_COL`: burned area restricted to the selected cover types.

    Every KPI and chart reads this column, so the land-cover filter applies
    consistently across the whole dashboard instead of only two charts.
    """
    cols = selected_burn_cols(categories)
    out = df.copy()
    out[SEL_COL] = out[cols].sum(axis=1) if cols else 0.0
    return out


def cover_scope_label(categories: Sequence[str]) -> str:
    if not categories:
        return "no cover type selected"
    if set(categories) == set(ALL_COVERS):
        return "all cover types"
    return ", ".join(c for c in ALL_COVERS if c in categories)


# ── Filtering helpers ─────────────────────────────────────────────────────────
def filter_burn(
    b1: pd.DataFrame, b2: pd.DataFrame,
    wilaya: str, commune_code: Optional[int],
    yr_min: int, yr_max: int,
) -> pd.DataFrame:
    """Return burned-area DataFrame filtered to the selected scope and year range.

    Communes are matched on ADM2_CODE, not name: 40 commune names are shared by
    more than one wilaya, so name matching silently merged unrelated communes.
    """
    grp_cols_adm1 = ["ADM1_CODE", "ADM1_NAME", "year", "month", "season"]
    grp_cols_nat  = ["year", "month", "season"]

    if commune_code is not None:
        df = b2[b2["ADM2_CODE"] == commune_code].copy()
    elif wilaya != ALL_WILAYAS:
        df = (
            b2[b2["ADM1_NAME"] == wilaya]
            .groupby(grp_cols_adm1, observed=True)[BURN_COLS]
            .sum().reset_index()
        )
    else:
        df = (
            b1.groupby(grp_cols_nat, observed=True)[BURN_COLS]
            .sum().reset_index()
        )

    return df[(df["year"] >= yr_min) & (df["year"] <= yr_max)].copy()


def filter_lc(
    lc1: pd.DataFrame, lc2: pd.DataFrame,
    wilaya: str, commune_code: Optional[int],
    yr_min: int, yr_max: int,
) -> pd.DataFrame:
    """Return land-cover DataFrame filtered to the selected scope and year range."""
    if commune_code is not None:
        df = lc2[lc2["ADM2_CODE"] == commune_code].copy()
    elif wilaya != ALL_WILAYAS:
        df = (
            lc2[lc2["ADM1_NAME"] == wilaya]
            .groupby(["ADM1_CODE", "ADM1_NAME", "year"], observed=True)[LC_COLS]
            .sum().reset_index()
        )
    else:
        df = lc1.groupby("year", observed=True)[LC_COLS].sum().reset_index()

    return df[(df["year"] >= yr_min) & (df["year"] <= yr_max)].copy()


@st.cache_data(show_spinner=False)
def count_communes_with_fire(
    wilaya: str, commune_code: Optional[int],
    yr_min: int, yr_max: int, categories: Tuple[str, ...],
) -> int:
    """Distinct communes that actually recorded fire in the current selection.

    Counted on ADM2_CODE — counting distinct ADM2_NAME undercounts by 45,
    because 40 commune names are reused across wilayas.
    """
    _, b2, _, _, _ = load_data()
    cols = selected_burn_cols(categories)
    if not cols:
        return 0

    df = b2[(b2["year"] >= yr_min) & (b2["year"] <= yr_max)]
    if commune_code is not None:
        df = df[df["ADM2_CODE"] == commune_code]
    elif wilaya != ALL_WILAYAS:
        df = df[df["ADM1_NAME"] == wilaya]

    burned = df[cols].sum(axis=1)
    return int(df.loc[burned > 0, "ADM2_CODE"].nunique())


# ── Chart helpers ─────────────────────────────────────────────────────────────
def _empty_fig(msg: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=msg, showarrow=False, x=0.5, y=0.5,
                       xref="paper", yref="paper", font_size=14)
    fig.update_layout(template="plotly_white")
    return fig


def chart_annual_bar(
    df: pd.DataFrame, suffix: str, partial_year: Optional[int] = None,
) -> go.Figure:
    annual = df.groupby("year")[SEL_COL].sum().reset_index()
    if annual.empty:
        return _empty_fig("No data")
    fig = px.bar(
        annual, x="year", y=SEL_COL,
        title=f"Annual Burned Area{suffix}",
        labels={"year": "Year", SEL_COL: "Burned area (km²)"},
        template="plotly_white",
        color_discrete_sequence=["#E25822"],
    )
    # Grey the incomplete year so its short bar is not read as a real decline.
    if partial_year is not None and (annual["year"] == partial_year).any():
        fig.update_traces(marker_color=[
            PARTIAL_FILL if y == partial_year else "#E25822"
            for y in annual["year"]
        ])
    fig.update_layout(showlegend=False, xaxis=dict(dtick=2))
    return fig


# ── Trend test ────────────────────────────────────────────────────────────────
# Burned area is dominated by a few extreme years (2012 alone holds 13% of
# the record), so a least-squares line through it mostly reports where those
# years fall. Both tools here are rank-based instead: Theil-Sen takes the
# median of every pairwise slope, and Mann-Kendall asks only whether later
# years tend to sit above or below earlier ones. Neither needs scipy; on this
# record they match pymannkendall's original_test to the printed digit.
MIN_TREND_YEARS = 8


def mann_kendall(values: Sequence[float]) -> Tuple[float, float]:
    """Mann-Kendall S statistic and two-sided p-value (normal approximation).

    The variance carries the tie correction, which matters here: a quiet
    commune is mostly years of exactly zero.
    """
    x = [float(v) for v in values]
    n = len(x)
    s = sum((x[j] > x[i]) - (x[j] < x[i])
            for i in range(n) for j in range(i + 1, n))
    ties = pd.Series(x).value_counts()
    var = (n * (n - 1) * (2 * n + 5)
           - float((ties * (ties - 1) * (2 * ties + 5)).sum())) / 18.0
    if var <= 0 or s == 0:
        return float(s), 1.0
    z = (s - math.copysign(1, s)) / math.sqrt(var)   # continuity correction
    return float(s), math.erfc(abs(z) / math.sqrt(2))


def sen_slope(years: Sequence[float], values: Sequence[float]) -> Tuple[float, float]:
    """Theil-Sen slope and intercept: medians, so one extreme year cannot tilt it."""
    t = [float(v) for v in years]
    x = [float(v) for v in values]
    slopes = [(x[j] - x[i]) / (t[j] - t[i])
              for i in range(len(x)) for j in range(i + 1, len(x))
              if t[j] != t[i]]
    slope = float(pd.Series(slopes).median())
    intercept = float(pd.Series([xi - slope * ti for ti, xi in zip(t, x)]).median())
    return slope, intercept


def burn_trend(df: pd.DataFrame, partial_year: Optional[int] = None) -> Optional[dict]:
    """Trend of annual burned area over the complete years in `df`.

    None when there are too few years to say anything. The incomplete final
    year is left out, because its short total would otherwise read as part of
    a decline.
    """
    annual = df.groupby("year")[SEL_COL].sum()
    if partial_year is not None:
        annual = annual[annual.index != partial_year]
    if len(annual) < MIN_TREND_YEARS or float(annual.sum()) <= 0:
        return None
    s, p = mann_kendall(annual.to_numpy())
    slope, intercept = sen_slope(annual.index.to_numpy(), annual.to_numpy())
    mean = float(annual.mean())
    return dict(
        years=(int(annual.index.min()), int(annual.index.max())),
        n=len(annual), s=s, p=p, slope=slope, intercept=intercept,
        pct_decade=100.0 * 10.0 * slope / mean if mean else 0.0,
    )


def _p_text(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}" if p < 0.05 else f"p = {p:.2f}"


def trend_sentence(trend: dict) -> str:
    """One-line verdict, worded so 'no trend' is not read as 'stable'."""
    span = f"{trend['years'][0]}–{trend['years'][1]}"
    size = (f"{trend['slope']:+,.1f} km²/yr, {trend['pct_decade']:+.0f}% of the "
            f"period mean per decade")
    if trend["p"] < 0.05:
        way = "decline" if trend["slope"] < 0 else "rise"
        return (f"**Significant {way}** over {span} (Mann–Kendall "
                f"{_p_text(trend['p'])}): Sen's slope {size}.")
    return (f"**No significant trend** over {span} (Mann–Kendall "
            f"{_p_text(trend['p'])}). Sen's slope is {size}, but year-to-year "
            f"swings are too large to tell it from chance.")


def chart_trend_line(
    df: pd.DataFrame, suffix: str, partial_year: Optional[int] = None,
) -> go.Figure:
    """Annual totals with a 5-year mean and the Theil-Sen line through them.

    This chart used to redraw the annual bar chart above it as a line. It now
    answers the question its title asks.
    """
    annual = df.groupby("year")[SEL_COL].sum()
    if annual.empty:
        return _empty_fig("No data")
    full = annual[annual.index != partial_year] if partial_year else annual
    # Centred, and allowed to shorten at the ends rather than stop short.
    smooth = full.rolling(5, center=True, min_periods=3).mean()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=full.index, y=full.values, mode="lines+markers", name="Annual",
        line=dict(color="#F4A261", width=1), marker=dict(size=5),
        hovertemplate="%{x}: %{y:,.0f} km²<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=smooth.index, y=smooth.values, mode="lines", name="5-year mean",
        line=dict(color="#B5000A", width=3),
        hovertemplate="%{x}: %{y:,.0f} km² (5-yr mean)<extra></extra>",
    ))
    if partial_year is not None and partial_year in annual.index:
        fig.add_trace(go.Scatter(
            x=[partial_year], y=[float(annual[partial_year])], mode="markers",
            name=f"{partial_year} (incomplete)",
            marker=dict(size=7, color=PARTIAL_FILL,
                        line=dict(width=1, color="#868E96")),
            hovertemplate="%{x}: %{y:,.0f} km² so far, "
                          "not in the trend<extra></extra>",
        ))

    trend = burn_trend(df, partial_year)
    title = f"Burned Area Trend{suffix}"
    if trend is not None:
        y0, y1 = trend["years"]
        line = [trend["intercept"] + trend["slope"] * y for y in (y0, y1)]
        significant = trend["p"] < 0.05
        fig.add_trace(go.Scatter(
            x=[y0, y1], y=line, mode="lines", name="Sen's slope",
            line=dict(color="#1D3557", width=2,
                      dash="solid" if significant else "dash"),
            hovertemplate=f"Sen's slope: {trend['slope']:+,.1f} km²/yr"
                          f"<extra></extra>",
        ))
        title += (f"<br><sup>{trend['slope']:+,.1f} km²/yr · Mann–Kendall "
                  f"{_p_text(trend['p'])}"
                  f"{'' if significant else ' (not significant)'}</sup>")

    fig.update_layout(
        title=title, template="plotly_white",
        xaxis_title="Year", yaxis_title="Burned area (km²)",
        xaxis=dict(dtick=2), hovermode="x unified",
        legend=dict(orientation="h", y=-0.25, x=0, title=None),
    )
    return fig


def chart_monthly(df: pd.DataFrame, suffix: str) -> go.Figure:
    if df.empty:
        return _empty_fig("No data")
    monthly = (
        df.groupby("month")[SEL_COL].sum()
        .reindex(range(1, 13), fill_value=0).reset_index()
    )
    monthly["month_name"] = monthly["month"].map(MONTH_NAMES)
    fig = px.bar(
        monthly, x="month_name", y=SEL_COL,
        title=f"Monthly Fire Seasonality{suffix}",
        labels={"month_name": "Month", SEL_COL: "Burned area (km²)"},
        template="plotly_white",
        color_discrete_sequence=["#FF6B35"],
    )
    fig.update_layout(showlegend=False)
    return fig


def chart_fire_calendar(
    df: pd.DataFrame, suffix: str, partial: Optional[Tuple[int, int]] = None,
) -> go.Figure:
    """Burned area for every month of every year, as one grid.

    The monthly chart sums all years into one profile, and the annual chart
    sums all months into one bar, so neither can show a season starting
    earlier or running later. This keeps both axes.

    Coloured on a log scale. National months span four orders of magnitude, and
    on a linear scale August 2012 alone takes the top of the range and leaves
    nearly every other month the same pale colour. Months the record does not
    yet hold (after the incomplete final year's last month) are left empty,
    so they cannot be mistaken for months without fire.
    """
    if df.empty or float(df[SEL_COL].sum()) <= 0:
        return _empty_fig("No burned area in this selection")

    grid = (df.groupby(["month", "year"])[SEL_COL].sum()
              .unstack("year").reindex(range(1, 13)))
    if partial is not None and partial[0] in grid.columns:
        grid.loc[grid.index > partial[1], partial[0]] = float("nan")

    floor = 0.05      # km²: zero, and anything this small, shares one colour
    shown = grid.clip(lower=floor).where(grid.notna())
    z = shown.apply(lambda col: col.map(math.log10))
    # Top of the scale at the busiest month, not the next power of ten, so
    # the darkest colour is in use. Ticks stay on the powers of ten.
    top = max(float(z.max().max()), 0.0)
    ticks = list(range(-1, math.floor(top) + 1))

    hover = grid.apply(lambda col: col.map(
        lambda v: "not in the record yet" if pd.isna(v)
        else "no fire" if v <= 0 else f"{v:,.1f} km²"))
    fig = go.Figure(go.Heatmap(
        z=z.to_numpy(), x=grid.columns.astype(int),
        y=[MONTH_NAMES[m] for m in grid.index],
        customdata=hover.to_numpy(),
        hovertemplate="%{y} %{x}: %{customdata}<extra></extra>",
        colorscale=[[0.0, "#FFFFFF"], [0.02, "#FFF3C4"], [0.35, "#FEB24C"],
                    [0.7, "#E31A1C"], [1.0, "#67000D"]],
        zmin=math.log10(floor), zmax=top, hoverongaps=False,
        xgap=1, ygap=1,
        colorbar=dict(
            title="km²", tickvals=ticks,
            ticktext=[f"{10 ** t:g}" for t in ticks],
            thickness=12, len=0.9,
        ),
    ))
    fig.update_layout(
        # Short enough to fit a phone; the section heading names the chart.
        title=f"Burned Area by Month{suffix}",
        template="plotly_white", height=380,
        # Shows through only where there is no cell: months not yet in the
        # record, and the hairline gaps that keep the cells apart.
        plot_bgcolor=NODATA_FILL,
        xaxis=dict(dtick=2, title="Year", showgrid=False),
        yaxis=dict(autorange="reversed", showgrid=False, title=""),
        margin=dict(l=0, r=0, t=50, b=0),
    )
    return fig


def chart_seasonal(df: pd.DataFrame, suffix: str) -> go.Figure:
    if df.empty:
        return _empty_fig("No data")
    seasonal = (
        df.groupby("season", observed=True)[SEL_COL].sum()
        .reindex(SEASON_ORDER).fillna(0).reset_index()
    )
    fig = px.bar(
        seasonal, x="season", y=SEL_COL,
        title=f"Fire Activity by Season{suffix}",
        labels={"season": "Season", SEL_COL: "Burned area (km²)"},
        template="plotly_white",
        color="season",
        color_discrete_map=SEASON_COLOURS,
    )
    fig.update_layout(showlegend=False)
    return fig


def chart_burn_by_type(df: pd.DataFrame, categories: List[str], suffix: str) -> go.Figure:
    cols = selected_burn_cols(categories)
    if not cols:
        return _empty_fig("Select at least one land-cover type")
    annual = df.groupby("year")[cols].sum().reset_index()
    melted = annual.melt("year", value_vars=cols,
                         var_name="_col", value_name="Burned area (km²)")
    melted["Land cover"] = melted["_col"].map(BURN_LABELS)
    fig = px.bar(
        melted, x="year", y="Burned area (km²)", color="Land cover",
        barmode="stack",
        title=f"Burned Area by Cover Type{suffix}",
        template="plotly_white",
        color_discrete_map=COVER_COLOURS,
    )
    fig.update_layout(xaxis=dict(dtick=2))
    return fig


def chart_lc_composition(df: pd.DataFrame, categories: List[str], suffix: str) -> go.Figure:
    cols = [c for c in LC_TYPE_COLS if LC_LABELS[c] in categories]
    if df.empty or not cols:
        return _empty_fig("No land-cover data")
    annual = df.groupby("year")[cols].sum().reset_index()
    melted = annual.melt("year", value_vars=cols,
                         var_name="_col", value_name="Area (km²)")
    melted["Land cover"] = melted["_col"].map(LC_LABELS)
    fig = px.bar(
        melted, x="year", y="Area (km²)", color="Land cover",
        barmode="stack",
        title=f"Land Cover Composition{suffix}",
        template="plotly_white",
        color_discrete_map=COVER_COLOURS,
    )
    fig.update_layout(xaxis=dict(dtick=2))
    return fig


# ── Map ───────────────────────────────────────────────────────────────────────
def _view_from_bounds(bounds) -> Tuple[dict, float]:
    """Centre + zoom that frame the given (minx, miny, maxx, maxy) bounds."""
    minx, miny, maxx, maxy = bounds
    span = max(maxx - minx, maxy - miny, 0.05)
    zoom = min(9.0, max(3.5, math.log2(360.0 / span) - 0.3))
    return dict(lat=(miny + maxy) / 2, lon=(minx + maxx) / 2), zoom


# Four fifths of Algeria is Sahara and none of it burns, so a map framed on the
# country spends most of itself on empty desert. Both records agree on where the
# fire actually is: 99.9% of the burned area on file sits north of about 34°N,
# and the independent FIRMS ignition record puts 22,090 of its 22,106 ignitions
# there too, its southernmost detection anywhere being 32.4°N.
#
# This frames the view, it does not filter the data. Every Saharan commune is
# still drawn and still hoverable, and zooming out reaches all of them — the
# handful of oasis fires near Ghardaia included.
FIRE_EXTENT_COVERAGE = 0.999
# Vegetation fire only. "Other" cover is mostly bare ground, and counting its
# burned area would drag the frame back into the desert it exists to leave out.
EXTENT_BURN_COLS = ["burned_forest_km2", "burned_shrubland_km2",
                    "burned_cropland_km2"]


@st.cache_data(show_spinner=False)
def fire_extent() -> Tuple[float, float, float, float]:
    """Bounding box holding FIRE_EXTENT_COVERAGE of the burned area on record.

    Derived rather than hardcoded to a latitude: communes are taken from the
    south until the burned area left behind reaches 0.1% of the total, and the
    box is what remains. If the record ever changes, so does the frame.
    """
    prov = load_provinces()
    com = load_communes()
    if not com:
        return prov["total_bounds"]

    _, b2, _, _, _ = load_data()
    burned = (b2.assign(_s=b2[EXTENT_BURN_COLS].sum(axis=1))
                .groupby("ADM2_CODE", observed=True)["_s"].sum())
    total = float(burned.sum())
    if total <= 0:
        return prov["total_bounds"]

    frame = pd.DataFrame(
        [(float(burned.get(int(code), 0.0)), *box)
         for code, box in com["bounds"].items()],
        columns=["burned", "x0", "y0", "x1", "y1"],
    )
    frame = frame.assign(mid=(frame["y0"] + frame["y1"]) / 2).sort_values("mid")
    keep = frame[frame["burned"].cumsum()
                 >= total * (1.0 - FIRE_EXTENT_COVERAGE)]
    if keep.empty:
        return prov["total_bounds"]
    return (float(keep["x0"].min()), float(keep["y0"].min()),
            float(keep["x1"].max()), float(keep["y1"].max()))


def _outline_coords(geom: dict) -> Tuple[List[Optional[float]], List[Optional[float]]]:
    """Exterior ring coordinates, with None separators between parts."""
    lons: List[Optional[float]] = []
    lats: List[Optional[float]] = []
    polys = (geom["coordinates"] if geom["type"] == "MultiPolygon"
             else [geom["coordinates"]])
    for poly in polys:
        if not poly:
            continue
        for lon, lat in poly[0]:          # exterior ring
            lons.append(lon)
            lats.append(lat)
        lons.append(None)
        lats.append(None)
    return lons, lats


MAP_METRICS = {
    "Share of burnable land": "rate",
    "Total burned area": "total",
    "Years with fire": "recurrence",
}

METRIC_META = {
    "total": dict(
        bar="km²", fmt=":,.1f", title="Burned Area by {level}",
        label="Burned area (km²)",
    ),
    "rate": dict(
        bar="%/yr", fmt=":.2f", title="Annual Burn Rate by {level}",
        label="% of burnable land per year",
    ),
    "recurrence": dict(
        bar="years", fmt=":.0f", title="Years with Fire by {level}",
        label="Years with any fire",
    ),
}

# The two admin levels the burned-area tables carry. Everything that differs
# between a wilaya map and a commune map lives here.
#
# `floor` is the burnable area below which a rate is suppressed: one fire
# divided by almost nothing puts a place at the top of the map, so it is drawn
# as no data instead. The two numbers are not the same because the units are
# not. Wilayas hold a median 3,540 km² of forest, shrubland and cropland and
# the smallest holds 61, so 50 km² never actually excludes one — it is a guard.
# Communes hold a median 87 km², and 50 there would blank 28% of them and hide
# 7.9% of all burned area. At 10 km² it blanks 10% and hides 0.03%, which is
# the artefact without the amputation.
ADM1_LEVEL, ADM2_LEVEL = "Wilaya", "Commune"
MAP_LEVELS = {ADM1_LEVEL: "adm1", ADM2_LEVEL: "adm2"}
LEVELS = {
    "adm1": dict(name=ADM1_LEVEL, key="ADM1_NAME", floor=50.0),
    "adm2": dict(name=ADM2_LEVEL, key="ADM2_CODE", floor=10.0),
}


@st.cache_data(show_spinner=False)
def admin_metric(
    yr_min: int, yr_max: int, categories: Tuple[str, ...], metric: str,
    level: str = "adm1",
) -> pd.DataFrame:
    """One value per wilaya or commune for the chosen map metric.

    `total` ranks places largely by their size — Tlemcen and Sidi Bel Abbes sit
    in its top ten at ~12% of their burnable land, while Blida is tenth on area
    and first once normalised. `rate` divides by the land that could actually
    burn, so it measures fire regime rather than geography.

    Returns the level's key column (ADM1_NAME or ADM2_CODE) and `value`.
    """
    spec = LEVELS[level]
    key = spec["key"]
    burn_cols = selected_burn_cols(categories)
    if not burn_cols:
        return pd.DataFrame(columns=[key, "value"])

    b1, b2, lc1, lc2, _ = load_data()
    burn, land = (b1, lc1) if level == "adm1" else (b2, lc2)
    window = burn[(burn["year"] >= yr_min) & (burn["year"] <= yr_max)].copy()
    window["_sel"] = window[burn_cols].sum(axis=1)

    if metric == "recurrence":
        yearly = window.groupby([key, "year"], observed=True)["_sel"].sum()
        val = (yearly > 0).groupby(key, observed=True).sum()
        return val.rename("value").reset_index()

    if metric == "rate":
        # A partial final year would add its fires to the numerator while
        # counting as a whole year in the denominator, deflating every rate.
        # Drop it from both rather than quietly averaging it in.
        partial = partial_final_year()
        if partial and yr_min <= partial[0] <= yr_max:
            window = window[window["year"] != partial[0]]
        n_years = int(window["year"].nunique())
        if not n_years:
            return pd.DataFrame(columns=[key, "value"])

        lc_cols = [c for c in LC_TYPE_COLS if LC_LABELS[c] in categories]
        lcw = land[(land["year"] >= yr_min) & (land["year"] <= yr_max)]
        if lcw.empty or not lc_cols:
            return pd.DataFrame(columns=[key, "value"])

        burned = window.groupby(key, observed=True)["_sel"].sum()
        burnable = (lcw.assign(_b=lcw[lc_cols].sum(axis=1))
                       .groupby(key, observed=True)["_b"].mean())
        out = pd.concat([burned.rename("burned"),
                         burnable.rename("burnable")], axis=1).dropna()
        out = out[out["burnable"] >= spec["floor"]]
        out["value"] = 100.0 * out["burned"] / (out["burnable"] * n_years)
        return out.reset_index()[[key, "value"]]

    total = window.groupby(key, observed=True)["_sel"].sum()
    return total.rename("value").reset_index()


@st.cache_data(show_spinner=False)
def build_choropleth(
    yr_min: int, yr_max: int, wilaya: str, categories: Tuple[str, ...],
    metric: str = "rate", level: str = "adm1",
) -> go.Figure:
    """Choropleth of the chosen metric, by wilaya or by commune.

    Cached on its scalar arguments: the geometry is re-serialised only when the
    selection actually changes, not on every widget interaction.
    """
    cols = selected_burn_cols(categories)
    if not cols:
        return _empty_fig("Select at least one land-cover type")

    b1, _, _, _, _ = load_data()
    prov = load_provinces()
    spec = LEVELS[level]
    key = spec["key"]
    meta = METRIC_META[metric]

    shapes = prov if level == "adm1" else load_communes()
    if not shapes:
        return _empty_fig(
            "Commune boundaries not built<br>"
            "<sub>Run simplify_boundaries.py to create "
            f"{COMMUNE_FILE.name}</sub>"
        )
    ids = shapes["names"] if level == "adm1" else shapes["keys"]

    totals = admin_metric(yr_min, yr_max, categories, metric, level)
    if not totals.empty:
        totals[key] = totals[key].astype(str)

    frame = pd.DataFrame({key: ids}).merge(
        totals, on=key, how="left"
    ) if not totals.empty else pd.DataFrame({key: ids, "value": float("nan")})
    # What the hover shows. At commune level the name alone is ambiguous — 45
    # of them are shared — so the wilaya rides along.
    frame["label"] = (frame[key] if level == "adm1"
                      else frame[key].map(shapes["labels"]).fillna(frame[key]))
    known = frame[frame["value"].notna()]
    unknown = frame[frame["value"].isna()]

    # Nothing to colour: the selected years lie outside the burned-area record.
    # An all-grey map with no explanation looks like a rendering failure.
    if known.empty:
        extra = ("<br><sub>Rates exclude the incomplete final year</sub>"
                 if metric == "rate" else "")
        return _empty_fig(
            f"No burned-area data for {yr_min}–{yr_max}<br>"
            f"<sub>MCD64A1 covers {int(b1['year'].min())}–{int(b1['year'].max())}"
            f"</sub>{extra}"
        )

    # Title the years the map actually draws from. The slider spans the
    # ignition record too, which starts a year before MCD64A1 does.
    shown = (max(yr_min, int(b1["year"].min())), min(yr_max, int(b1["year"].max())))
    fig = px.choropleth_map(
        known,
        geojson=shapes["geojson"],
        locations=key,
        featureidkey=f"properties.{key}",
        color="value",
        hover_name="label",
        hover_data={"value": meta["fmt"], key: False, "label": False},
        map_style="carto-positron",
        opacity=0.75,
        color_continuous_scale="YlOrRd",
        labels={"value": meta["label"]},
        title=f"{meta['title'].format(level=spec['name'])} "
              f"({shown[0]}–{shown[1]})",
    )

    # 48 wilaya outlines are structure; 1,541 commune outlines are noise. At
    # national zoom the default border is wider than the northern communes it
    # encloses, so the Tell — the part with all the fire in it — renders as a
    # black smudge instead of a heat map.
    #
    # The right width depends on the zoom, and MapLibre will not interpolate one
    # for a Plotly trace. But the zoom is not free-floating: the map frames the
    # sidebar's wilaya, so the selection says which of the two cases this is.
    commune_line = 0.15 if wilaya == ALL_WILAYAS else 0.6
    if level == "adm2":
        fig.update_traces(
            marker_line_width=commune_line,
            marker_line_color="rgba(90,90,90,0.45)",
            selector=dict(type="choroplethmap"),
        )

    # At wilaya level boundaries and data come from the same GAUL 2015 release,
    # so this is normally empty. At commune level it is where the places whose
    # burnable land is under the floor go.
    #
    # This trace gets only the features it draws, not the whole collection.
    # Plotly serialises `geojson` once per trace, so handing both traces all
    # 1,541 communes sent the commune map's geometry twice — 4.36 MB where
    # 2.28 MB says the same thing.
    if not unknown.empty:
        wanted = set(unknown[key])
        fig.add_trace(go.Choroplethmap(
            geojson={
                "type": "FeatureCollection",
                "features": [f for f in shapes["geojson"]["features"]
                             if f["properties"][key] in wanted],
            },
            locations=unknown[key],
            featureidkey=f"properties.{key}",
            z=[0] * len(unknown),
            text=unknown["label"],
            colorscale=[[0, NODATA_FILL], [1, NODATA_FILL]],
            showscale=False,
            marker=dict(opacity=0.6,
                        line=dict(width=0.5 if level == "adm1" else commune_line,
                                  color=NODATA_LINE)),
            hovertemplate="<b>%{text}</b><br>No data<extra></extra>",
            name="No data",
        ))

    # Frame the selected wilaya and outline it, so the map tracks the sidebar.
    # Communes are far too small to read at national zoom, so this matters more
    # at ADM2 than at ADM1.
    if wilaya in prov["bounds"]:
        center, zoom = _view_from_bounds(prov["bounds"][wilaya])
        lons, lats = _outline_coords(prov["geoms"][wilaya])
        fig.add_trace(go.Scattermap(
            lon=lons, lat=lats, mode="lines",
            line=dict(width=2.5, color=HIGHLIGHT),
            hoverinfo="skip", showlegend=False,
        ))
    else:
        center, zoom = _view_from_bounds(fire_extent())

    fig.update_layout(
        map=dict(center=center, zoom=zoom),
        margin=dict(r=0, t=40, l=0, b=0),
        # Overlay the colourbar on the map. With a zero right margin there is no
        # gutter for it to sit in, so anchoring it outside gets it clipped.
        coloraxis_colorbar=dict(
            title=meta["bar"], len=0.7, thickness=12,
            x=0.98, xanchor="right", y=0.5, yanchor="middle",
            bgcolor="rgba(255,255,255,0.75)", outlinewidth=0,
        ),
        showlegend=False,
    )
    return fig


@st.cache_data(show_spinner=False)
def chart_recurrence(
    yr_min: int, yr_max: int, categories: Tuple[str, ...],
    wilaya: str, suffix: str, top_n: int = 15,
) -> go.Figure:
    """Communes that burn most often — a fuel-management list, not a total.

    Cumulative area answers "where was the most lost". How often a place burns
    is a different question, and the one that identifies somewhere the fire
    regime keeps returning to. Across all cover types Ain Zitoun burned in 22
    of the record's 26 years; restricted to forest, shrubland and cropland the
    list is led by Messelmoun and Ouled Hellal at 20.
    """
    cols = selected_burn_cols(categories)
    if not cols:
        return _empty_fig("Select at least one land-cover type")

    _, b2, _, _, _ = load_data()
    window = b2[(b2["year"] >= yr_min) & (b2["year"] <= yr_max)].copy()
    if wilaya != ALL_WILAYAS:
        window = window[window["ADM1_NAME"] == wilaya]
    if window.empty:
        return _empty_fig("No burned-area data in this selection")

    window["_sel"] = window[cols].sum(axis=1)
    yearly = window.groupby(
        ["ADM1_NAME", "ADM2_NAME", "year"], observed=True)["_sel"].sum()
    years = (yearly > 0).groupby(
        ["ADM1_NAME", "ADM2_NAME"], observed=True).sum().rename("years")
    top = years[years > 0].sort_values(ascending=False).head(top_n).reset_index()
    if top.empty:
        return _empty_fig("No commune burned in this selection")

    top["label"] = top["ADM2_NAME"].astype(str) + ", " + top["ADM1_NAME"].astype(str)
    # Out of the years the burned-area record holds, not the years the slider
    # spans: the slider reaches back to the ignition record's 2000, which
    # MCD64A1 does not cover, so counting it made every commune look one year
    # less fire-prone than it is ("of 27" for a 26-year record).
    span = int(window["year"].nunique())
    fig = px.bar(
        top.iloc[::-1], x="years", y="label", orientation="h",
        title=f"Most Frequently Burning Communes{suffix}",
        labels={"years": f"Years with fire (of {span})", "label": ""},
        template="plotly_white", color_discrete_sequence=["#9D0208"],
    )
    fig.update_layout(showlegend=False, margin=dict(l=0, r=10, t=40, b=0))
    return fig


# ── Ignition analysis ─────────────────────────────────────────────────────────
# Ignitions are derived from NASA FIRMS active-fire detections by
# prepare_ignitions.py: detections are clustered in space and time into fire
# events, and the earliest detection of each event becomes its ignition point.
# MCD64A1 alone cannot answer "where do fires start" — it is a monthly burned
# -area mask with no ignition location.
def filter_ignitions(
    ign: pd.DataFrame, wilaya: str, commune_code: Optional[int],
    yr_min: int, yr_max: int,
) -> pd.DataFrame:
    df = ign[(ign["year"] >= yr_min) & (ign["year"] <= yr_max)]
    # ADM2_CODE is -1 when the ignitions were built without the GAUL commune
    # boundaries. Fall back to the wilaya rather than returning nothing.
    resolved = (df["ADM2_CODE"] > 0).any()
    if commune_code is not None and resolved:
        df = df[df["ADM2_CODE"] == commune_code]
    elif wilaya != ALL_WILAYAS:
        df = df[df["ADM1_NAME"] == wilaya]
    return df.copy()


def provisional_years(ign: Optional[pd.DataFrame]) -> List[int]:
    """Years whose ignitions include near-real-time data.

    NRT rows have no `type` field, so they are never screened for static
    industrial sources, and they are not reprocessed the way archive rows are.
    Mixing them into a year silently makes that year non-comparable, so the
    affected years are marked rather than blended.
    """
    if ign is None or ign.empty or "source" not in ign.columns:
        return []
    return sorted(int(y) for y in ign.loc[ign["source"] == "nrt", "year"].unique())


def communes_resolved(ign: Optional[pd.DataFrame]) -> bool:
    return ign is not None and not ign.empty and bool((ign["ADM2_CODE"] > 0).any())


def _ignition_hover(df: pd.DataFrame) -> Tuple[Sequence, str]:
    """Per-point tooltip text: ignition date first, then place, size, sensor.

    The strings are assembled here rather than inside the hovertemplate because
    the wording has to bend to the data — a one-overpass fire is not "0 days",
    an unresolved commune must not print an empty line, and NRT points have to
    admit they are provisional.
    """
    date = df["date"].dt.strftime("%d %b %Y")

    place = df["ADM1_NAME"].astype(str)
    has_commune = (df["ADM2_CODE"] > 0) & df["ADM2_NAME"].notna()
    place = place.mask(has_commune, df["ADM2_NAME"].astype(str) + ", " + place)

    n = df["n_detections"].astype(int)
    days = df["duration_days"].fillna(0).round().astype(int)
    size = n.astype(str) + " detection" + n.gt(1).map({True: "s", False: ""})
    # duration_days is a span: 0 means the fire was seen on a single overpass.
    size = size.mask(days > 0, size + " over " + (days + 1).astype(str) + " days")

    frp = df["frp_max_mw"]
    frp_txt = ("peak " + frp.map(lambda v: f"{v:,.0f}") + " MW FRP").where(
        frp.notna() & (frp > 0), "FRP not reported")

    sensor = df["instrument"].astype(str) + " " + df["satellite"].astype(str)
    sensor = sensor.mask(df["source"].astype(str) == "nrt",
                         sensor + " · NRT, provisional")

    template = (
        # Constant text belongs in the template, not in customdata: the
        # template ships once, customdata ships per point.
        "<b>Ignited %{customdata[0]}</b><br>"
        "%{customdata[1]}<br>"
        "%{customdata[2]} · %{customdata[3]}<br>"
        "<span style='font-size:0.85em'>%{customdata[4]}</span>"
        "<extra></extra>"
    )
    cd = pd.DataFrame({"date": date, "place": place, "size": size,
                       "frp": frp_txt, "sensor": sensor})
    return cd.to_numpy(), template


def _selected_ignition(event, df: pd.DataFrame) -> Optional[str]:
    """Detail line for a tapped point — the touch equivalent of the tooltip.

    Plotly binds map hover to mousemove on the MapLibre canvas, and a
    touchscreen never fires one, so on a phone the dots are inert. Selection
    does fire on tap, so the same fields are rendered under the map instead.
    """
    try:
        points = event["selection"]["points"]
    except (TypeError, KeyError, IndexError):
        return None
    if not points:
        return None

    fields = points[-1].get("customdata")          # last tap wins
    if not fields:
        # Older Streamlit builds omit customdata from the event; the trace is
        # plotted straight from df, so the point index still resolves.
        idx = points[-1].get("point_index", points[-1].get("point_number"))
        if idx is None or not 0 <= int(idx) < len(df):
            return None
        fields = _ignition_hover(df.iloc[[int(idx)]])[0][0]

    fields = list(fields)
    if len(fields) < 5:
        return None
    date, place, size, frp, sensor = fields[:5]
    return f"**Ignited {date}** · {place} · {size} · {frp} · {sensor}"


def map_ignitions(
    df: pd.DataFrame, bounds, suffix: str, mode: str = "points",
) -> go.Figure:
    """Where fires start — a wilaya choropleth cannot show ignition corridors.

    Two mutually exclusive renderings, because they cannot be stacked: 22,000
    markers drawn over the heatmap at national zoom cover it completely, and
    the heatmap is a smoothed raster whose hover can only report a bin's
    intensity, never a fire. Points carry the per-event detail; the heatmap
    reads better as a pure density surface.
    """
    if df.empty:
        return _empty_fig("No ignitions in this selection")
    center, zoom = _view_from_bounds(bounds)

    if mode == "heatmap":
        fig = px.density_map(
            df, lat="lat", lon="lon", radius=10,
            center=center, zoom=zoom, map_style="carto-positron",
            color_continuous_scale="Inferno",
            title=f"Ignition Density{suffix}",
        )
        fig.update_layout(
            margin=dict(r=0, t=40, l=0, b=0),
            coloraxis_colorbar=dict(
                title="Ignitions", len=0.7, thickness=12,
                x=0.98, xanchor="right", y=0.5, yanchor="middle",
                bgcolor="rgba(255,255,255,0.75)", outlinewidth=0,
            ),
        )
        return fig

    customdata, template = _ignition_hover(df)
    # Marker area tracks detection count so large fires read as large, clamped
    # so a 408-detection event cannot swallow its neighbours. Semi-transparent
    # so that overlapping dots still pile up into a visible density.
    n = df["n_detections"].clip(lower=1, upper=40)
    # Everything here is serialised per point and shipped to the browser.
    # Plotly base64-encodes numeric numpy arrays but writes plain JSON for
    # Python lists, so keep these float32 arrays — .tolist() would roughly
    # triple the cost of the coordinate and size channels.
    fig = go.Figure(go.Scattermap(
        lat=df["lat"], lon=df["lon"], mode="markers",
        marker=dict(size=(2.5 + 1.2 * (n ** 0.5)).astype("float32"),
                    color="#D00000", opacity=0.55),
        customdata=customdata, hovertemplate=template,
        name="", showlegend=False,
        hoverlabel=dict(bgcolor="white", bordercolor="#9D0208",
                        font=dict(color="#1B1B1F")),
    ))
    fig.update_layout(
        title=f"Ignitions{suffix}", showlegend=False,
        margin=dict(r=0, t=40, l=0, b=0),
        map=dict(style="carto-positron", center=center, zoom=zoom),
    )
    return fig


def chart_ign_annual(
    df: pd.DataFrame, suffix: str, provisional: Optional[List[int]] = None,
) -> go.Figure:
    if df.empty:
        return _empty_fig("No ignitions in this selection")
    annual = df.groupby("year").size().reset_index(name="ignitions")
    fig = px.bar(
        annual, x="year", y="ignitions",
        title=f"Ignitions per Year{suffix}",
        labels={"year": "Year", "ignitions": "Ignitions"},
        template="plotly_white", color_discrete_sequence=["#9D0208"],
    )
    if provisional:
        fig.update_traces(marker_color=[
            PARTIAL_FILL if y in provisional else "#9D0208"
            for y in annual["year"]
        ])
    fig.update_layout(showlegend=False, xaxis=dict(dtick=2))
    return fig


def chart_ign_seasonality(df: pd.DataFrame, suffix: str) -> go.Figure:
    if df.empty:
        return _empty_fig("No ignitions in this selection")
    monthly = (
        df.groupby("month").size().reindex(range(1, 13), fill_value=0)
        .reset_index(name="ignitions")
    )
    monthly["month_name"] = monthly["month"].map(MONTH_NAMES)
    fig = px.bar(
        monthly, x="month_name", y="ignitions",
        title=f"Ignition Seasonality{suffix}",
        labels={"month_name": "Month", "ignitions": "Ignitions"},
        template="plotly_white", color_discrete_sequence=["#DC2F02"],
    )
    fig.update_layout(showlegend=False)
    return fig


def chart_ign_season_timing(
    df: pd.DataFrame, suffix: str, last_full_year: Optional[int] = None,
) -> go.Figure:
    """First, median and last ignition day per year — does the season lengthen?

    A partial final year (the FIRMS archive typically ends mid-year) would drag
    every percentile down and fake a trend, so it is excluded.
    """
    note = ""
    if last_full_year is not None and not df.empty:
        dropped = sorted(df.loc[df["year"] > last_full_year, "year"].unique())
        if dropped:
            df = df[df["year"] <= last_full_year]
            note = f"  ·  {dropped[0]}+ excluded (incomplete year)"

    if df.empty or df["year"].nunique() < 3:
        return _empty_fig("Need at least 3 complete years of ignitions")
    suffix = f"{suffix}{note}"
    # Percentiles are robust to a single stray winter ignition.
    g = df.groupby("year")["doy"]
    timing = pd.DataFrame({
        "Season start (5th pct)":  g.quantile(0.05),
        "Season midpoint (median)": g.median(),
        "Season end (95th pct)":   g.quantile(0.95),
    }).reset_index()
    melted = timing.melt("year", var_name="Measure", value_name="Day of year")
    fig = px.line(
        melted, x="year", y="Day of year", color="Measure", markers=True,
        title=f"Fire Season Timing{suffix}",
        labels={"year": "Year"}, template="plotly_white",
        color_discrete_sequence=["#52B788", "#E25822", "#6A040F"],
    )
    fig.update_layout(xaxis=dict(dtick=2),
                      legend=dict(orientation="h", y=-0.25, title=None))
    return fig


def chart_ign_size_dist(df: pd.DataFrame, suffix: str) -> go.Figure:
    """Fire size is heavy-tailed: a few events dominate the burned total."""
    if df.empty or "extent_km2" not in df.columns:
        return _empty_fig("No ignitions in this selection")
    sizes = df.loc[df["extent_km2"] > 0, "extent_km2"]
    if sizes.empty:
        return _empty_fig("No sized events in this selection")
    fig = px.histogram(
        sizes, x="extent_km2", nbins=40, log_y=True,
        title=f"Fire Event Size Distribution{suffix}",
        labels={"extent_km2": "Detected extent (km²)"},
        template="plotly_white", color_discrete_sequence=["#6A040F"],
    )
    fig.update_layout(showlegend=False, yaxis_title="Events (log scale)")
    return fig


def chart_burned_per_ignition(
    df_burn: pd.DataFrame, df_ign: pd.DataFrame, suffix: str,
    partial_year: Optional[int] = None,
) -> go.Figure:
    """km² burned per ignition — separates many small starts from few big ones.

    The two records end at different times, so in the burned-area record's
    incomplete final year the numerator stops months before the denominator
    does: 2026 read 0.05 km² per ignition against a typical ~1 because
    MCD64A1 ends in June and FIRMS runs into September. That bar is greyed,
    as on the annual burned-area chart.
    """
    if df_ign.empty:
        return _empty_fig("No ignitions in this selection")
    burned = df_burn.groupby("year")[SEL_COL].sum()
    counts = df_ign.groupby("year").size()
    joined = pd.concat([burned.rename("km2"), counts.rename("n")], axis=1).dropna()
    joined = joined[joined["n"] > 0]
    if joined.empty:
        return _empty_fig("No overlapping years between burned area and ignitions")
    joined["per_ignition"] = joined["km2"] / joined["n"]
    joined = joined.reset_index()
    fig = px.bar(
        joined, x="year", y="per_ignition",
        title=f"Burned Area per Ignition{suffix}",
        labels={"year": "Year", "per_ignition": "km² per ignition"},
        template="plotly_white", color_discrete_sequence=["#BC6C25"],
    )
    if partial_year is not None and (joined["year"] == partial_year).any():
        fig.update_traces(marker_color=[
            PARTIAL_FILL if y == partial_year else "#BC6C25"
            for y in joined["year"]
        ])
    fig.update_layout(showlegend=False, xaxis=dict(dtick=2))
    return fig


# ── Sensor stability ──────────────────────────────────────────────────────────
# A MODIS-only record is internally homogeneous, which is not the same as
# being correct. Terra and Aqua are long past design life and their orbits
# have drifted, and fire detection has a strong diurnal cycle — so a drifting
# overpass changes what a satellite sees regardless of what is burning. These
# two panels let the trend be checked instead of trusted.
@st.cache_data(show_spinner=False)
def load_sensor_check() -> Optional[pd.DataFrame]:
    if not SENSOR_CHECK_FILE.exists():
        return None
    return pd.read_parquet(SENSOR_CHECK_FILE)


def chart_overpass_drift(ign: pd.DataFrame) -> go.Figure:
    """Mean local detection hour per satellite per year.

    Measured from the record itself rather than quoted from a mission page.
    Archive rows only: NRT timestamps are not reprocessed.
    """
    d = ign[(ign["source"].astype(str) == "archive")
            & (ign["daynight"].astype(str) == "D")]
    if d.empty:
        return _empty_fig("No archive detections to measure")

    hours = (d.groupby(["satellite", "year"], observed=True)["hour_local"]
              .agg(["mean", "size"]).reset_index())
    hours = hours[hours["size"] >= 20]      # a handful of fires is not a mean
    if hours.empty:
        return _empty_fig("Not enough detections per year")

    fig = px.line(
        hours, x="year", y="mean", color="satellite", markers=True,
        title="Satellite Overpass Drift",
        labels={"mean": "Mean local detection hour", "year": "Year",
                "satellite": ""},
        template="plotly_white",
    )
    fig.update_layout(
        xaxis=dict(dtick=2), hovermode="x unified",
        legend=dict(orientation="h", y=1.1, x=0, yanchor="bottom"),
    )
    return fig


def chart_sensor_agreement(check: pd.DataFrame) -> go.Figure:
    """Each satellite's fire-season ignitions indexed to its own baseline.

    Indexed rather than raw because VIIRS at 375 m detects far more fires than
    MODIS at 1 km; the question is not how many each sees but whether they
    move together.
    """
    wide = check.pivot(index="year", columns="product",
                       values="ignitions").dropna()
    if len(wide) < 6:
        return _empty_fig("Not enough overlapping years to compare")
    base = wide.iloc[:5].mean()
    idx = 100 * wide / base

    fig = go.Figure()
    for col in idx.columns:
        fig.add_trace(go.Scatter(
            x=idx.index, y=idx[col], mode="lines+markers", name=str(col),
            hovertemplate=f"{col}: %{{y:.0f}}<extra></extra>",
        ))
    fig.add_hline(y=100, line_dash="dash", line_color="#ADB5BD",
                  annotation_text="each sensor's own 2013–17 baseline",
                  annotation_position="top left")
    fig.update_layout(
        title="Do Two Different Satellites Agree?", template="plotly_white",
        xaxis_title="Year", yaxis_title="Fire-season ignitions (baseline = 100)",
        xaxis=dict(dtick=2), hovermode="x unified",
        legend=dict(orientation="h", y=1.1, x=0, yanchor="bottom"),
    )
    return fig


def render_sensor_section(ign: Optional[pd.DataFrame]) -> None:
    st.subheader("🛰️ Sensor Check")

    if ign is None or ign.empty:
        st.info("Needs `data/ignitions.parquet`.")
        return

    st.caption(
        "The ignition record is MODIS-only, which keeps it internally "
        "consistent but does not make it right. Terra and Aqua are both far "
        "past design life and their orbits have drifted. These panels test the "
        "trend rather than assume it."
    )

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(chart_overpass_drift(ign), key="sensor_drift",
                        **STRETCH)
        st.caption(
            "Fire activity peaks in mid-afternoon, so when a satellite passes "
            "over decides how much it can see. Terra has slipped earlier into "
            "the morning and Aqua later into the afternoon — both away from "
            "where they were calibrated by two decades of record."
        )
    with c2:
        check = load_sensor_check()
        if check is None:
            st.info(
                "**No cross-sensor check yet.** Build it with "
                "`python sensor_check.py`, which runs the identical pipeline "
                "over VIIRS S-NPP — a different instrument on a maintained "
                "orbit — so the MODIS trend can be compared against something "
                "independent."
            )
        else:
            st.plotly_chart(chart_sensor_agreement(check),
                            key="sensor_agreement", **STRETCH)
            st.caption(
                "VIIRS S-NPP is a different instrument, at 375 m against "
                "MODIS's 1 km, on an orbit that has been maintained. If the "
                "fall after 2020 were the ageing MODIS sensors, VIIRS would "
                "not follow it. It does: **−75% for MODIS and −71% for VIIRS** "
                "between 2013–17 and 2021–25. The decline is in the fires."
            )

    st.caption(
        "What this does **not** clear: the drift is accelerating, and 2024 "
        "onward is the first stretch where Terra's overpass has moved more "
        "than an hour from its long-run position. Treat the most recent years "
        "as the ones most likely to need revisiting, and re-run "
        "`sensor_check.py` when extending the record."
    )


# ── Fire weather ──────────────────────────────────────────────────────────────
# Counts alone invite the wrong conclusion: 2021 had far fewer ignitions than
# 2020 and burned Kabylie to the ground. This layer supplies the other half of
# the question — whether a season's weather made fire easy.
@st.cache_data(show_spinner=False)
def load_weather() -> Optional[pd.DataFrame]:
    if not WEATHER_FILE.exists():
        return None
    return pd.read_parquet(WEATHER_FILE)


# Days in a full fire season. No February in it, so no leap-year case.
SEASON_DAYS = sum(calendar.monthrange(2001, m)[1] for m in FIRE_SEASON)


def weather_seasons(
    w: pd.DataFrame, wilaya: str, yr_min: int, yr_max: int,
) -> pd.DataFrame:
    """Fire-season weather per year, averaged over the wilayas in scope.

    Averaged rather than summed: a national total would just count wilayas.
    And when no wilaya is chosen, only those sampled at an ignition centroid
    are averaged — the Saharan units bake at 45 C with 10% humidity every
    summer and have nothing to burn, so including them would swamp the signal
    with weather that never starts a fire.

    `complete` is False for a season the record stops partway through. The
    fetch runs up to the day it is made, so the newest season is usually cut
    short: 2026 holds 97-98 of its 122 days, missing most of September.
    Rainfall is a sum, so a short season always looks dry, and a missing
    September (cooler than August) makes it look hot. Left in, it won both
    "hottest" and "driest" on missing days alone.
    """
    season = w[w["month"].isin(FIRE_SEASON)
               & (w["year"] >= yr_min) & (w["year"] <= yr_max)]
    if wilaya != ALL_WILAYAS:
        season = season[season["ADM1_NAME"] == wilaya]
    elif "sample_basis" in season.columns:
        season = season[season["sample_basis"].astype(str) == "ignition centroid"]
    if season.empty:
        return season

    per_wilaya = season.groupby(["ADM1_NAME", "year"], observed=True).agg(
        fire_weather_days=("fire_weather_days", "sum"),
        t_max_c=("t_max_c", "mean"),
        rh_min_pct=("rh_min_pct", "mean"),
        wind_max_kmh=("wind_max_kmh", "mean"),
        precip_mm=("precip_mm", "sum"),
        season_days=("n_days", "sum"),
    ).reset_index()
    out = per_wilaya.groupby("year", observed=True).mean(
        numeric_only=True).reset_index()
    # The shortest wilaya decides: an average over a mix of full and cut
    # seasons is still a cut season.
    shortest = per_wilaya.groupby("year", observed=True)["season_days"].min()
    out["season_days"] = out["year"].map(shortest).astype(int)
    out["complete"] = out["season_days"] >= SEASON_DAYS
    return out


def complete_seasons(seasons: pd.DataFrame) -> pd.DataFrame:
    """The full seasons, or every season if none is full.

    The fallback is for a year range holding nothing but the cut season: a
    figure with a caveat beats an empty panel, and the caller flags it.
    """
    full = seasons[seasons["complete"]]
    return full if not full.empty else seasons


def _season_note(seasons: pd.DataFrame) -> List[str]:
    """Per-season hover text: '' for a full season, else how much is held."""
    return [
        "" if done else f"<br><i>partial: {int(d)} of {SEASON_DAYS} days</i>"
        for done, d in zip(seasons["complete"], seasons["season_days"])
    ]


def chart_fire_weather_days(seasons: pd.DataFrame, suffix: str) -> go.Figure:
    """Fire-weather days per season against the period's own normal.

    The normal is taken over full seasons only, and a cut season is greyed
    the way the burned-area chart greys its incomplete year: its bar can only
    grow, so colouring it against the median would be a guess.
    """
    if seasons.empty:
        return _empty_fig("No weather data in this selection")
    normal = float(complete_seasons(seasons)["fire_weather_days"].median())
    colours = [
        PARTIAL_FILL if not done else "#9D0208" if v >= normal else "#F48C06"
        for v, done in zip(seasons["fire_weather_days"], seasons["complete"])
    ]
    fig = px.bar(
        seasons, x="year", y="fire_weather_days",
        title=f"Fire-Weather Days per Season{suffix}",
        labels={"year": "Year", "fire_weather_days": "Days (Jun–Sep)"},
        template="plotly_white",
    )
    fig.update_traces(
        marker_color=colours, customdata=_season_note(seasons),
        hovertemplate="<b>%{x}</b><br>%{y:.0f} fire-weather days"
                      "%{customdata}<extra></extra>",
    )
    fig.add_hline(y=normal, line_dash="dash", line_color="#495057",
                  annotation_text=f"median {normal:.0f}",
                  annotation_position="top left")
    fig.update_layout(showlegend=False, xaxis=dict(dtick=2))
    return fig


def chart_weather_vs_fire(
    seasons: pd.DataFrame, ign: Optional[pd.DataFrame],
    wilaya: str, suffix: str,
) -> go.Figure:
    """Fire-weather days against ignitions, one point per year.

    The point of the whole layer: a year sitting far above the cloud burned
    despite ordinary weather, which points at ignition pressure; one far to
    the right burned in conditions that would have carried any spark.
    """
    if seasons.empty or ign is None or ign.empty:
        return _empty_fig("Needs both weather and ignition data")

    fires = ign[ign["month"].isin(FIRE_SEASON)]
    if wilaya != ALL_WILAYAS:
        fires = fires[fires["ADM1_NAME"] == wilaya]
    counts = fires.groupby("year").size().rename("ignitions").reset_index()

    merged = seasons.merge(counts, on="year", how="inner")
    if merged.empty:
        return _empty_fig("No overlapping years")

    # A cut season sits low-left on both axes for want of days, not of fire,
    # so it is drawn hollow and grey rather than as a peer of the others.
    done = merged["complete"].to_numpy()
    fig = go.Figure(go.Scatter(
        x=merged["fire_weather_days"], y=merged["ignitions"],
        mode="markers+text",
        text=[str(int(y)) + ("" if ok else "*")
              for y, ok in zip(merged["year"], done)],
        customdata=_season_note(merged),
        marker=dict(
            size=11, opacity=0.8,
            color=["#9D0208" if ok else "rgba(0,0,0,0)" for ok in done],
            line=dict(width=[0 if ok else 2 for ok in done],
                      color=["#9D0208" if ok else "#868E96" for ok in done]),
        ),
        textposition="top center", textfont=dict(size=9, color="#495057"),
        hovertemplate="<b>%{text}</b><br>%{x:.0f} fire-weather days"
                      "<br>%{y:,} ignitions%{customdata}<extra></extra>",
    ))
    fig.update_layout(
        title=f"Weather against Ignitions{suffix}", template="plotly_white",
        xaxis_title="Fire-weather days (Jun–Sep)",
        yaxis_title="Ignitions (Jun–Sep)", showlegend=False,
    )
    return fig


def chart_weather_drivers(seasons: pd.DataFrame, suffix: str) -> go.Figure:
    """The four drivers as deviations from their own period mean.

    Plotted as anomalies because the raw units share no scale — 34 °C, 22%,
    25 km/h and 12 mm cannot sit on one axis and be read.

    Full seasons only. A cut season's rainfall is a sum over fewer days, so
    its anomaly measures the gap in the record, and it would also pull the
    mean and spread every other year is measured against.
    """
    seasons = seasons[seasons["complete"]]
    if len(seasons) < 2:
        return _empty_fig("Not enough complete seasons to show anomalies")
    fields = {
        "t_max_c": "Max temperature",
        "rh_min_pct": "Min humidity",
        "wind_max_kmh": "Max wind",
        "precip_mm": "Rainfall",
    }
    fig = go.Figure()
    for col, label in fields.items():
        series = seasons[col]
        sd = float(series.std())
        if not sd:
            continue
        fig.add_trace(go.Scatter(
            x=seasons["year"], y=(series - series.mean()) / sd,
            mode="lines+markers", name=label,
            hovertemplate=f"{label}: %{{y:+.2f}} sd<extra></extra>",
        ))
    fig.add_hline(y=0, line_color="#ADB5BD", line_width=1)
    fig.update_layout(
        title=f"Fire-Season Drivers{suffix}", template="plotly_white",
        yaxis_title="Standard deviations from the period mean",
        xaxis_title="Year", xaxis=dict(dtick=2), hovermode="x unified",
        legend=dict(orientation="h", y=1.1, x=0, yanchor="bottom"),
    )
    return fig


def render_weather_section(
    wilaya: str, yr_min: int, yr_max: int, suffix: str,
) -> None:
    st.subheader("🌡️ Fire Weather")

    w = load_weather()
    if w is None:
        st.info(
            "**No fire-weather data yet.** This panel needs "
            "`data/fire_weather.parquet`.\n\n"
            "Build it with `python fetch_weather.py` — it pulls ERA5 daily "
            "reanalysis from the Open-Meteo archive, which needs no API key."
        )
        return

    seasons = weather_seasons(w, wilaya, yr_min, yr_max)
    if seasons.empty:
        covered = set(w["ADM1_NAME"].astype(str))
        if wilaya != ALL_WILAYAS and wilaya not in covered:
            st.info(
                f"**{wilaya} is not in the fire-weather layer.** It is fetched "
                f"only for the wilayas that actually record fires, since the "
                f"rest have no fire weather worth the request. Add them with "
                f"`python fetch_weather.py --all-wilayas`."
            )
        else:
            st.warning("No weather data for this year range.")
        return

    # Every headline figure is drawn from full seasons, so a season the record
    # stops partway through cannot be the latest, the hottest or the driest.
    full = complete_seasons(seasons)
    latest = full.iloc[-1]
    normal = full["fire_weather_days"].median()
    hottest = full.loc[full["t_max_c"].idxmax()]
    driest = full.loc[full["precip_mm"].idxmin()]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(f"🔥 Fire-weather days {int(latest['year'])}",
              f"{latest['fire_weather_days']:.0f}",
              f"{latest['fire_weather_days'] - normal:+.0f} vs median",
              delta_color="inverse")
    k2.metric("📊 Season median", f"{normal:.0f} days")
    k3.metric("🌡️ Hottest season", f"{int(hottest['year'])}",
              f"{hottest['t_max_c']:.1f} °C mean daily max", delta_color="off")
    k4.metric("🏜️ Driest season", f"{int(driest['year'])}",
              f"{driest['precip_mm']:.0f} mm total", delta_color="off")

    cut = seasons[~seasons["complete"]]
    if not cut.empty and len(full) < len(seasons):
        c = cut.iloc[-1]
        st.caption(
            f"⚠️ **The {int(c['year'])} season is incomplete** — the weather "
            f"record holds {int(c['season_days'])} of its {SEASON_DAYS} days. "
            f"It already counts **{c['fire_weather_days']:.0f} fire-weather "
            f"days**, a floor that can only rise, but it is left out of the "
            f"figures above and the anomalies below, greyed in the bar chart "
            f"and hollow (*) in the scatter."
        )
    elif not cut.empty:
        st.caption(
            "⚠️ Every season in this range is incomplete, so the figures "
            "above describe partial seasons. Widen the year range for a "
            "fair comparison."
        )

    st.caption(
        f"A **fire-weather day** is a day whose maximum temperature reached "
        f"30 °C, minimum humidity fell to 30% or below, and maximum wind "
        f"reached 20 km/h — an explicit rule, not a named index, so the four "
        f"drivers below can be read against it. Season is June–September."
    )

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(chart_fire_weather_days(seasons, suffix),
                        key="wx_days", **STRETCH)
    with c2:
        st.plotly_chart(
            chart_weather_vs_fire(seasons, load_ignitions(), wilaya, suffix),
            key="wx_vs_fire", **STRETCH,
        )
    st.caption(
        "A year high on the ignition axis but ordinary on the weather axis "
        "burned because something started fires, not because conditions were "
        "exceptional. A year far to the right faced conditions that would "
        "have carried almost any spark."
    )

    st.plotly_chart(chart_weather_drivers(seasons, suffix),
                    key="wx_drivers", **STRETCH)

    basis = w[w["ADM1_NAME"] == wilaya]["sample_basis"] if wilaya != ALL_WILAYAS \
        else pd.Series(dtype=object)
    where = (f"sampled at {basis.iloc[0]}" if len(basis)
             else "averaged over the wilayas that actually record fires")
    st.caption(
        f"ERA5 reanalysis (~11 km), {where}. Each wilaya is sampled at the "
        f"mean position of its own ignitions rather than its geometric centre, "
        f"so the series describes conditions where that wilaya burns rather "
        f"than an average over land that never does. Rebuild with "
        f"`python fetch_weather.py`."
    )


# ── Fire event catalogue ──────────────────────────────────────────────────────
# Every other panel aggregates events into counts and totals, which answers
# "how much" and never "which fire". The August 2021 Kabylie disaster is in
# this dataset and was unreachable through the UI until this section existed.
EVENT_RANKS = {
    "Detected extent": ("extent_km2", "%.0f km²"),
    "Cumulative FRP":     ("frp_sum_mw",    "%,.0f MW"),
    "Peak FRP":           ("frp_max_mw",    "%,.0f MW"),
    "Detections":         ("n_detections",  "%d"),
    "Duration":           ("duration_days", "%.1f days"),
}


def event_table(
    df: pd.DataFrame, rank_by: str, top_n: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """The top `top_n` events by the chosen measure: (display table, raw rows).

    Both share one positional index, so a row selected in the table is the
    same position in the raw rows. They used to travel together as
    `table.attrs["rows"]`, but Streamlit serialises a frame's attrs to JSON
    when it displays it, and on pandas 3 a DataFrame in there makes every
    render log a warning.
    """
    col, _ = EVENT_RANKS[rank_by]
    top = df.nlargest(top_n, col).copy()
    out = pd.DataFrame({
        "Date": top["date"].dt.date,
        "Commune": top["ADM2_NAME"].astype(str),
        "Wilaya": top["ADM1_NAME"].astype(str),
        # Cast before rounding: these are float32 on disk, and rounding one
        # in place leaves values like 28.200001 in the table.
        "Extent (km²)": top["extent_km2"].astype("float64").round(0),
        "Detections": top["n_detections"],
        "Days": top["duration_days"].astype("float64").round(1),
        "Peak FRP (MW)": top["frp_max_mw"].astype("float64").round(0),
        "Total FRP (MW)": top["frp_sum_mw"].astype("float64").round(0),
        "Source": top["source"].astype(str),
    })
    return out.reset_index(drop=True), top.reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_daily() -> Optional[pd.DataFrame]:
    """Per-event daily progression, written alongside the ignitions."""
    if not DAILY_FILE.exists():
        return None
    return pd.read_parquet(DAILY_FILE)


def chart_growth(daily: pd.DataFrame, row: pd.Series) -> go.Figure:
    """How one fire developed: extent gained per day against total reached.

    New cells rather than detections, because re-detecting yesterday's ground
    adds radiative power but no area. The two together separate a fire that
    kept spreading from one that burned hard in place.
    """
    d = daily[daily["ignition_id"] == row["ignition_id"]].sort_values("day")
    if d.empty:
        return _empty_fig("No daily record for this event")
    d = d.copy()
    d["cumulative"] = d["new_cells"].cumsum()

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=d["day"], y=d["new_cells"], name="New extent that day",
        marker_color="#F48C06",
        hovertemplate="%{x|%d %b}<br>%{y} km² newly detected<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=d["day"], y=d["cumulative"], name="Cumulative extent",
        mode="lines+markers", line=dict(color="#9D0208", width=2.5),
        hovertemplate="%{x|%d %b}<br>%{y} km² total<extra></extra>",
    ))
    single = len(d) == 1
    fig.update_layout(
        title="Growth" + (" — seen on a single day" if single else ""),
        template="plotly_white", margin=dict(l=0, r=10, t=40, b=0),
        yaxis_title="km² (1 km cells)", xaxis_title="",
        legend=dict(orientation="h", y=1.12, x=0, yanchor="bottom"),
        bargap=0.35,
    )
    return fig


def map_single_event(row: pd.Series, context: pd.DataFrame) -> go.Figure:
    """One fire in place, with that year's other ignitions around it."""
    others = context[context["ignition_id"] != row["ignition_id"]]
    fig = go.Figure()
    if not others.empty:
        fig.add_trace(go.Scattermap(
            lat=others["lat"], lon=others["lon"], mode="markers",
            marker=dict(size=6, color="#9AA0A6", opacity=0.55),
            hoverinfo="skip", showlegend=False, name="",
        ))
    fig.add_trace(go.Scattermap(
        lat=[row["lat"]], lon=[row["lon"]], mode="markers",
        marker=dict(size=20, color="#D00000", opacity=0.9),
        hovertemplate=(f"<b>{row['date']:%d %b %Y}</b><br>"
                       f"{row['ADM2_NAME']}, {row['ADM1_NAME']}<extra></extra>"),
        showlegend=False, name="",
    ))
    fig.update_layout(
        margin=dict(r=0, t=30, l=0, b=0), showlegend=False,
        title=f"{row['ADM2_NAME']}, {row['ADM1_NAME']} — {row['date']:%d %b %Y}",
        map=dict(style="carto-positron",
                 center=dict(lat=float(row["lat"]), lon=float(row["lon"])),
                 zoom=8.5),
    )
    return fig


def render_event_catalogue(
    ign: Optional[pd.DataFrame], wilaya: str, commune_code: Optional[int],
    yr_min: int, yr_max: int, suffix: str,
) -> None:
    st.subheader("📇 Fire Event Catalogue")

    if ign is None or ign.empty:
        st.info("**No ignition data yet.** This panel needs "
                "`data/ignitions.parquet` — run `prepare_ignitions.py`.")
        return

    df = filter_ignitions(ign, wilaya, commune_code, yr_min, yr_max)
    if df.empty:
        st.warning("No fire events in this selection. Widen the year range or "
                   "clear the wilaya filter.")
        return

    c1, c2 = st.columns([2, 1])
    with c1:
        rank_by = st.radio(
            "Rank by", list(EVENT_RANKS), horizontal=True,
            key="event_rank", label_visibility="collapsed",
        )
    with c2:
        top_n = st.selectbox("Show", [25, 50, 100, 250], index=1,
                             key="event_top_n", label_visibility="collapsed")

    table, rows = event_table(df, rank_by, int(top_n))

    st.caption(
        f"The {len(table)} largest of **{len(df):,}** events{suffix}, by "
        f"**{rank_by.lower()}**. Click a row to place it on the map."
    )
    event = st.dataframe(
        table, key="event_table", hide_index=True,
        on_select="rerun", selection_mode="single-row", **STRETCH,
    )

    picked = None
    try:
        chosen = event["selection"]["rows"]
        if chosen:
            picked = rows.iloc[int(chosen[0])]
    except (TypeError, KeyError, IndexError, ValueError):
        picked = None

    if picked is None:
        st.caption("No row selected — pick one to see where it burned.")
    else:
        same_year = ign[(ign["year"] == int(picked["year"]))
                        & (ign["ADM1_NAME"] == picked["ADM1_NAME"])]
        m1, m2 = st.columns([1.3, 1])
        with m1:
            st.plotly_chart(map_single_event(picked, same_year),
                            key="event_map", **STRETCH)
            st.caption("Grey points are the other ignitions recorded in that "
                       "wilaya that year.")
        with m2:
            rank_col, _ = EVENT_RANKS[rank_by]
            better = int((df[rank_col] > picked[rank_col]).sum()) + 1
            e1, e2 = st.columns(2)
            e1.metric("🔥 Detected extent",
                      f"{picked['extent_km2']:,.0f} km²")
            e2.metric("🛰️ Detections", f"{int(picked['n_detections']):,}")
            e3, e4 = st.columns(2)
            e3.metric("⚡ Peak FRP", f"{picked['frp_max_mw']:,.0f} MW")
            e4.metric("⏱️ Duration", f"{picked['duration_days']:.1f} days")
            daily = load_daily()
            if daily is not None:
                st.plotly_chart(chart_growth(daily, picked),
                                key="event_growth", **STRETCH)
            st.caption(
                f"Ranked **#{better:,}** of {len(df):,} events in this "
                f"selection by {rank_by.lower()}. First detected "
                f"{picked['date']:%d %B %Y} by {picked['instrument']} "
                f"{picked['satellite']}."
            )
            if str(picked["source"]) == "nrt":
                st.caption("⚠️ Near-real-time: never screened for static "
                           "industrial sources, and not reprocessed.")

    st.caption(
        "**Detected extent counts distinct 1 km ground cells**, so a patch "
        "seen on five overpasses counts once. It is a lower bound on burned "
        "area, not a measurement: ground that burns between overpasses, under "
        "cloud, or below a 1 km MODIS pixel is missed entirely. "
        "**Cumulative FRP sums instantaneous readings** across detections, so "
        "it rewards fires that happened to be seen more often — compare it "
        "against detection count rather than reading it as released energy."
    )


def render_ignition_section(
    ign: Optional[pd.DataFrame], df_burn: pd.DataFrame,
    wilaya: str, commune_code: Optional[int],
    yr_min: int, yr_max: int, suffix: str,
) -> None:
    st.subheader("🎯 Ignition Analysis")

    if ign is None:
        st.info(
            "**No ignition data yet.** This panel needs `data/ignitions.parquet`.\n\n"
            "1. Download the Algeria active-fire archive (MODIS `MCD14ML`, and "
            "optionally VIIRS 375 m) as CSV from "
            "[NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/download/).\n"
            "2. Run section 6 of `gee_export.js` to export `gaul_adm2.geojson`.\n"
            "3. Run `python prepare_ignitions.py`.",
            icon="🎯",
        )
        return

    df = filter_ignitions(ign, wilaya, commune_code, yr_min, yr_max)
    prov = load_provinces()
    bounds = prov["bounds"].get(wilaya, fire_extent())

    n_ign = len(df)
    years_span = max(yr_max - yr_min + 1, 1)
    # Median duration is 0 for most events — a MODIS fire is usually seen on a
    # single overpass — so it says nothing. Detections per fire is the useful
    # size proxy: it is what separates August 2021 (8.1) from August 2020 (3.2).
    det_per_fire = float(df["n_detections"].mean()) if n_ign else 0.0

    # Burned area and ignitions can cover different periods. Compute the ratio
    # only over years where both exist, otherwise it silently reads low. The
    # burned-area record's incomplete final year is not one of them: it ends
    # months before the ignitions in that year do.
    partial = partial_final_year()
    partial_year = partial[0] if partial else None
    burn_years = set(df_burn.loc[df_burn[SEL_COL] > 0, "year"].unique())
    burn_years.discard(partial_year)
    both = df[df["year"].isin(burn_years)]
    burned_total = float(
        df_burn.loc[df_burn["year"].isin(burn_years), SEL_COL].sum())
    ratio = f"{burned_total / len(both):,.2f} km²" if len(both) else "—"

    i1, i2, i3, i4 = st.columns(4)
    i1.metric("🎯 Ignitions", f"{n_ign:,}")
    i2.metric("📈 Ignitions per year", f"{n_ign / years_span:,.0f}")
    i3.metric("🛰️ Detections per fire", f"{det_per_fire:.2f}",
              help="Mean MODIS/VIIRS detections per fire event — a proxy for "
                   "fire size. Higher means fewer, larger fires.")
    i4.metric("🔥 Burned per ignition", ratio,
              help="Averaged over the complete years both the burned-area "
                   "and the ignition record hold.")

    provisional = provisional_years(ign)
    shown = [y for y in provisional if yr_min <= y <= yr_max]
    if shown:
        span = f"{shown[0]}" if len(shown) == 1 else f"{shown[0]}–{shown[-1]}"
        st.caption(
            f"⚠️ **{span} is provisional** — it includes near-real-time "
            f"detections, which carry no `type` field and are therefore never "
            f"screened for static industrial sources. Treat the count as "
            f"indicative and exclude it from trend fits. Its bar is greyed below."
        )

    if not communes_resolved(ign):
        st.caption(
            "Ignitions were matched to wilayas only — run section 6 of "
            "`gee_export.js` and rebuild to enable commune-level filtering."
        )

    c1, c2 = st.columns([1.3, 1])
    with c1:
        map_mode = st.radio(
            "Map style", ["Individual ignitions", "Density heatmap"],
            horizontal=True, key="ign_map_mode", label_visibility="collapsed",
            help="**Individual ignitions** draws one dot per fire event at its "
                 "first detection — hover a dot for its ignition date, place, "
                 "size and sensor; dot size tracks detection count. "
                 "**Density heatmap** smooths them into a continuous surface, "
                 "which reads better at national scale but cannot be hovered.",
        )
        points_mode = not map_mode.startswith("Density")
        fig = map_ignitions(df, bounds, suffix,
                            "points" if points_mode else "heatmap")
        if points_mode:
            # The detail line sits above the map, not below: MapLibre draws its
            # basemap attribution outside Plotly's margin box, where on a narrow
            # screen it overlaps whatever follows the chart. Above also keeps
            # the map from shifting under your finger when a tap selects.
            detail = st.empty()
            # on_select is what makes the map work on a touchscreen: a tap
            # cannot raise a hover tooltip, but it does select a point.
            event = st.plotly_chart(
                fig, key="ign_map_points", on_select="rerun",
                selection_mode="points", **STRETCH,
            )
            detail.caption(
                _selected_ignition(event, df)
                or "Tap a dot for its ignition details — with a mouse, hovering "
                   "one shows the same thing."
            )
        else:
            st.plotly_chart(fig, key="ign_map_heat", **STRETCH)
    with c2:
        st.plotly_chart(chart_ign_annual(df, suffix, provisional),
                        key="ign_annual", **STRETCH)
        st.plotly_chart(chart_ign_seasonality(df, suffix),
                        key="ign_seasonality", **STRETCH)

    # Work out the last year the archive actually covers through the fire
    # season, from the unfiltered record so a quiet wilaya cannot skew it.
    last_year = int(ign["year"].max())
    tail_doy = int(ign.loc[ign["year"] == last_year, "doy"].max())
    last_full_year = last_year - (1 if tail_doy < 300 else 0)

    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(
            chart_ign_season_timing(df, suffix, last_full_year),
            key="ign_season_timing", **STRETCH,
        )
    with c4:
        st.plotly_chart(
            chart_burned_per_ignition(df_burn, df, suffix, partial_year),
            key="ign_burned_per", **STRETCH)

    st.plotly_chart(chart_ign_size_dist(df, suffix), key="ign_size_dist",
                    **STRETCH)

    st.caption(
        "Ignitions are derived from NASA FIRMS active-fire detections, clustered "
        "in space and time into fire events; the earliest detection of each event "
        "is its ignition. Detected extent is a lower bound — it counts distinct "
        "1 km cells flagged at an overpass, so it is not the true burned area. "
        "Ignition counts are **not** filtered by land cover: FIRMS detections "
        "carry no land-cover attribute."
    )


def coverage_notes(partial: Optional[Tuple[int, int]]) -> str:
    """Nested Markdown bullets: the span each record actually holds.

    Read from the files, because a typed-in span goes stale the first time a
    record is extended. The note this replaced still said the August 2021
    Kabylie fires fell outside the window, long after the record grew to
    include them.
    """
    b1, _, _, _, _ = load_data()
    burn_end = (f"{MONTH_NAMES[partial[1]]} {partial[0]}" if partial
                else str(int(b1["year"].max())))
    lines = [f"  - Burned area and land cover: {int(b1['year'].min())} – "
             f"{burn_end}"]

    ign = load_ignitions()
    if ign is not None and not ign.empty:
        first, last_ign = ign["date"].min(), ign["date"].max()
        lines.append(f"  - Ignitions: {first.day} {first:%b %Y} – "
                     f"{last_ign.day} {last_ign:%b %Y}")

    w = load_weather()
    if w is not None and not w.empty:
        last = w[w["year"] == w["year"].max()]
        last = last[last["month"] == last["month"].max()]
        end_day = int(last["n_days"].max())
        lines.append(
            f"  - Fire weather: {int(w['year'].min())} – {end_day} "
            f"{MONTH_NAMES[int(last['month'].iloc[0])]} "
            f"{int(last['year'].iloc[0])}")

    check = load_sensor_check()
    if check is not None and not check.empty:
        lines.append(f"  - Sensor check: {int(check['year'].min())} – "
                     f"{int(check['year'].max())}")
    return "\n".join(lines)


# ── Main app ──────────────────────────────────────────────────────────────────
def main() -> None:
    # Load all data (instant — Parquet cached on first run)
    with st.spinner("Loading data…"):
        b1, b2, lc1, lc2, hierarchy = load_data()

    burn_yr_min, burn_yr_max = int(b1["year"].min()), int(b1["year"].max())

    # The FIRMS ignition record usually runs years past the MCD64A1 burned-area
    # record. Span the union so the later years — including the August 2021
    # Kabylie fires — are reachable, rather than clipping to the shorter series.
    partial = partial_final_year()
    _ign_years = load_ignitions()
    data_yr_min, data_yr_max = burn_yr_min, burn_yr_max
    if _ign_years is not None and not _ign_years.empty:
        data_yr_min = min(data_yr_min, int(_ign_years["year"].min()))
        data_yr_max = max(data_yr_max, int(_ign_years["year"].max()))

    st.title(f"🔥 Algeria Wildfire Analysis ({data_yr_min}–{data_yr_max})")
    st.caption(
        "**Author:** Zakaria Matougui, researcher at Territory Planning "
        "Research Centre (CRAT), Algeria · "
        "**Data:** MODIS MCD64A1 (burned area) + MCD12Q1 (land cover), "
        "NASA FIRMS (ignitions), ERA5 (fire weather)"
    )
    st.markdown("---")

    # ── Sidebar ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.header("🎛️ Controls")

        yr_min, yr_max = st.slider(
            "📅 Year range", data_yr_min, data_yr_max,
            (data_yr_min, data_yr_max), key="year_range",
        )

        wilaya_names = [ALL_WILAYAS] + [w["name"] for w in hierarchy]
        selected_wilaya = st.selectbox(
            "🗺️ Wilaya", wilaya_names, index=0, key="wilaya_sel"
        )

        # Commune list is dynamic based on selected wilaya. Options are ADM2
        # codes, not names — commune names are not unique across Algeria.
        commune_labels = {ALL_COMMUNES: ALL_COMMUNES}
        commune_options: List = [ALL_COMMUNES]
        if selected_wilaya != ALL_WILAYAS:
            w_entry = next((w for w in hierarchy if w["name"] == selected_wilaya), None)
            for c in (w_entry["communes"] if w_entry else []):
                commune_options.append(c["code"])
                commune_labels[c["code"]] = c["name"]

        selected_commune = st.selectbox(
            "🏘️ Commune",
            commune_options,
            index=0,
            key="commune_sel",
            format_func=lambda v: commune_labels.get(v, str(v)),
            disabled=(selected_wilaya == ALL_WILAYAS),
        )
        commune_code = None if selected_commune == ALL_COMMUNES else int(selected_commune)
        commune_name = commune_labels.get(selected_commune, ALL_COMMUNES)

        categories = st.multiselect(
            "🌳 Land-cover types",
            ALL_COVERS,
            default=["Forest", "Shrubland", "Cropland"],
            key="lc_cats",
        )

        st.markdown("---")

    cat_key = tuple(c for c in ALL_COVERS if c in categories)

    # ── Filter ────────────────────────────────────────────────────────────────
    df_burn = with_selected_total(
        filter_burn(b1, b2, selected_wilaya, commune_code, yr_min, yr_max), categories
    )
    df_lc = filter_lc(lc1, lc2, selected_wilaya, commune_code, yr_min, yr_max)

    if commune_code is not None:
        scope_label = f"{commune_name} ({selected_wilaya})"
    elif selected_wilaya != ALL_WILAYAS:
        scope_label = selected_wilaya
    else:
        scope_label = "Algeria"
    title_suffix = f" — {scope_label}"

    # ── KPI row ───────────────────────────────────────────────────────────────
    total_burned = float(df_burn[SEL_COL].sum())
    annual_totals = df_burn.groupby("year")[SEL_COL].sum()
    annual_totals = annual_totals[annual_totals > 0]
    has_fire = not annual_totals.empty

    peak_year = int(annual_totals.idxmax()) if has_fire else "—"
    peak_km2  = float(annual_totals.max()) if has_fire else 0.0

    monthly_totals = df_burn.groupby("month")[SEL_COL].sum()
    monthly_totals = monthly_totals[monthly_totals > 0]
    peak_month = (MONTH_NAMES.get(int(monthly_totals.idxmax()), "—")
                  if not monthly_totals.empty else "—")

    n_communes = count_communes_with_fire(
        selected_wilaya, commune_code, yr_min, yr_max, cat_key
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("🔥 Burned area", f"{total_burned:,.0f} km²")
    k2.metric("📅 Peak year", str(peak_year),
              f"{peak_km2:,.0f} km²" if has_fire else None,
              delta_color="off")
    k3.metric("📆 Peak fire month", peak_month)
    k4.metric("🏘️ Communes with fire", f"{n_communes:,}")

    st.caption(
        f"Scope: **{scope_label}** · {yr_min}–{yr_max} · "
        f"cover types: **{cover_scope_label(categories)}**"
    )

    st.markdown("---")

    # A segmented control rather than st.tabs: Streamlit builds every tab's
    # body, hidden ones included, and a Plotly map first painted into a
    # zero-width container falls back to Plotly's default 700 px width and
    # never re-fits. On a phone the map was then drawn wider than its column,
    # leaving the fires outside the visible slice. Only the chosen section is
    # built here, which also stops shipping both sections' charts every rerun.
    # A radio rather than st.segmented_control: AppTest cannot drive a
    # segmented control on this Streamlit line — every run after one exists
    # raises inside its own widget-state serialisation — which would leave the
    # whole ignition half untestable.
    BURN_VIEW, IGN_VIEW = "🔥 Burned area", "🎯 Ignitions"
    EVENT_VIEW, WX_VIEW = "📇 Fire events", "🌡️ Fire weather"
    SENSOR_VIEW = "🛰️ Sensor check"
    view = st.radio(
        "Section", [BURN_VIEW, IGN_VIEW, EVENT_VIEW, WX_VIEW, SENSOR_VIEW],
        horizontal=True, key="main_view", label_visibility="collapsed",
    )

    if view == BURN_VIEW:
        if yr_max > burn_yr_max:
            st.caption(
                f"⚠️ Burned-area data (MODIS MCD64A1) ends in **{burn_yr_max}**. "
                f"Years {burn_yr_max + 1}–{yr_max} appear under **Ignitions** only."
            )
        if partial and yr_min <= partial[0] <= yr_max:
            st.caption(
                f"⚠️ **{partial[0]} is incomplete** — MCD64A1 covers it only "
                f"through **{MONTH_NAMES[partial[1]]} {partial[0]}**, so its "
                f"annual total is not comparable with earlier years and should "
                f"be excluded from any trend fit. Its bar is greyed below."
            )

        # ── Row 1: Map + Annual bar ──────────────────────────────────────────
        col_map, col_bar = st.columns([1.3, 1])

        with col_map:
            # The heading names the level, so it has to know it before the radio
            # is drawn. On a rerun the key already holds the new value; on the
            # first run it is absent and the default matches the radio's own.
            st.subheader(
                f"🗺️ {st.session_state.get('burn_level', ADM1_LEVEL)} Fire Map")
            level_label = st.radio(
                "Map level", list(MAP_LEVELS), horizontal=True,
                key="burn_level", label_visibility="collapsed",
                help="The same burned-area record at two resolutions. "
                     "**Wilaya** is the 48-unit administrative view. "
                     "**Commune** breaks it into 1,541 units, which is where "
                     "a fire regime is actually legible — a wilaya average "
                     "hides the handful of communes doing most of the burning.",
            )
            level = MAP_LEVELS[level_label]
            metric_label = st.radio(
                "Map metric", list(MAP_METRICS), horizontal=True,
                key="burn_metric", label_visibility="collapsed",
                help=f"**Share of burnable land** divides by the forest, "
                     f"shrubland and cropland each {level_label.lower()} "
                     f"actually holds, so it measures fire regime rather than "
                     f"size. **Total burned area** is the raw km² — useful, "
                     f"but it ranks places largely by how big they are. "
                     f"**Years with fire** counts how often somewhere burns "
                     f"at all.",
            )
            metric = MAP_METRICS[metric_label]
            st.plotly_chart(
                build_choropleth(yr_min, yr_max, selected_wilaya, cat_key,
                                 metric, level),
                key=f"burn_map_{level}", **STRETCH,
            )
            if selected_wilaya == ALL_WILAYAS:
                note = (
                    "🗺️ Framed on the fire belt — the band holding "
                    f"{FIRE_EXTENT_COVERAGE:.1%} of the burned area on record. "
                    "The Sahara is still drawn and still hoverable; zoom out "
                    "to reach it."
                )
                if level == "adm2":
                    note += (" 1,541 communes are a few pixels each even here "
                             "— pick a wilaya in the sidebar for a readable "
                             "view.")
                st.caption(note)
            if metric == "rate":
                st.caption(
                    f"Cumulative burned area divided by the "
                    f"{level_label.lower()}'s own burnable land, per year. "
                    f"Places with under {LEVELS[level]['floor']:.0f} km² of "
                    f"the selected cover types are shown as no data — the "
                    f"ratio is meaningless there. An incomplete final year is "
                    f"excluded from both sides."
                )
            elif metric == "total":
                st.caption(
                    "Raw km². A large wilaya burns more because it is large: "
                    "Tlemcen and Sidi Bel Abbes rank high here but sit near "
                    "12% of their burnable land, while Blida is tenth on area "
                    "and first on share."
                )

        with col_bar:
            st.subheader("📊 Annual Burned Area")
            st.plotly_chart(
                chart_annual_bar(df_burn, title_suffix,
                                 partial[0] if partial else None),
                key="burn_annual", **STRETCH)
            partial_year = partial[0] if partial else None
            st.plotly_chart(
                chart_trend_line(df_burn, title_suffix, partial_year),
                key="burn_trend", **STRETCH)
            trend = burn_trend(df_burn, partial_year)
            if trend is None:
                st.caption(
                    f"A trend needs at least {MIN_TREND_YEARS} complete years "
                    f"with some fire. Widen the year range to test one.")
            else:
                st.caption(
                    trend_sentence(trend) + " Both measures are rank-based, "
                    "so a single extreme season cannot manufacture a trend "
                    "on its own. Mann–Kendall treats years as independent; "
                    "a run of linked years would make p look smaller than "
                    "it is.")

        # ── Row 2: Recurrence ───────────────────────────────────────────────
        st.markdown("---")
        st.subheader("🔁 Fire Recurrence")
        st.plotly_chart(
            chart_recurrence(yr_min, yr_max, cat_key, selected_wilaya,
                             title_suffix),
            key="burn_recurrence", **STRETCH,
        )
        st.caption(
            "How often a place burns, not how much it lost. Totals point at "
            "the single worst season; recurrence points at where the fire "
            "regime keeps returning, which is what fuel management acts on."
        )

        # ── Row 3: Fire calendar ────────────────────────────────────────────
        st.markdown("---")
        st.subheader("🗓️ Fire Calendar")
        st.plotly_chart(chart_fire_calendar(df_burn, title_suffix, partial),
                        key="burn_calendar", **STRETCH)
        st.caption(
            "Every month of every year in one grid: read along a row to see "
            "whether that month burns more or less over time, down a column "
            "to see how long each season ran. The colour scale is "
            "logarithmic, each step ten times the last, so a quiet month "
            "still shows next to August 2012. White is no fire; grey is a "
            "month the record does not hold yet."
        )

        # ── Row 4: Seasonality + Land cover ─────────────────────────────────
        st.markdown("---")
        col_season, col_cover = st.columns(2)

        with col_season:
            st.subheader("📆 Fire Seasonality")
            st.plotly_chart(chart_monthly(df_burn, title_suffix),
                            key="burn_monthly", **STRETCH)
            st.plotly_chart(chart_seasonal(df_burn, title_suffix),
                            key="burn_seasonal", **STRETCH)

        with col_cover:
            st.subheader("🌳 Land Cover Analysis")
            st.plotly_chart(chart_burn_by_type(df_burn, categories, title_suffix),
                            key="burn_by_type", **STRETCH)
            st.plotly_chart(chart_lc_composition(df_lc, categories, title_suffix),
                            key="lc_composition", **STRETCH)

    elif view == IGN_VIEW:
        render_ignition_section(
            load_ignitions(), df_burn, selected_wilaya, commune_code,
            yr_min, yr_max, title_suffix,
        )

    elif view == EVENT_VIEW:
        render_event_catalogue(
            load_ignitions(), selected_wilaya, commune_code,
            yr_min, yr_max, title_suffix,
        )

    elif view == WX_VIEW:
        render_weather_section(selected_wilaya, yr_min, yr_max, title_suffix)

    else:
        render_sensor_section(load_ignitions())

    # ── Data notes ────────────────────────────────────────────────────────────
    st.markdown("---")
    with st.expander("ℹ️ Data notes and caveats"):
        st.markdown(
            f"""
- **Coverage** — each record ends where its source does, so they do not line up:
{coverage_notes(partial)}
- **Burned area** — MODIS **MCD64A1** (500 m). Fires smaller than roughly one
  500 m pixel are not detected, so totals are a **lower bound**, and small
  agricultural or urban-edge fires are systematically under-represented.
- **Land cover** — MODIS **MCD12Q1**, reported per year and intersected with the
  burned-area mask.
- **Administrative units** — FAO **GAUL 2015**: 48 wilayas and 1,541 communes,
  the pre-2019 scheme. Boundaries and burned-area tables come from the same
  release, so every unit on the map has data. The wilayas created since 2019
  are not separate units here; their fires are counted within their former
  parent wilayas.
- **Communes** are identified by `ADM2_CODE`. 40 commune names are shared by more
  than one wilaya, so name-based selection is not reliable.
- **Ignitions** — NASA FIRMS active-fire detections (MODIS `MCD14ML`, 1 km,
  Terra and Aqua), clustered in space and time (1.5 km / 5 days) into fire
  events; the earliest detection of each event is taken as its ignition. MODIS
  only, so the record is one consistent instrument from 2000 on; the
  **Sensor check** section tests it against VIIRS.
- **Fire weather** — ERA5 reanalysis (~11 km) via the Open-Meteo archive,
  sampled per wilaya at the mean position of its own ignitions, June–September.
- **Ignition filtering** — Algeria's Saharan oil and gas fields are the single
  largest source of thermal anomalies in the archive, so four filters are
  applied: FIRMS `type` must be *presumed vegetation fire* (this alone removes
  about **64%** of detections), low-confidence detections are dropped, grid
  cells burning in more than 24 distinct months are treated as static sources,
  and events lasting over 30 days are discarded. Finally a **vegetation mask**
  removes ignitions in administrative units with under 5% burnable cover — the
  hyper-arid south has nothing to burn, so detections there are industrial or
  surface artefacts rather than wildfires.
- Note that `acq_time` reflects fixed satellite overpasses (Terra ~10:30/22:30,
  Aqua and VIIRS ~13:30/01:30 local), so time of day carries **no** information
  about how a fire started.
            """
        )

    # ── Sidebar exports ───────────────────────────────────────────────────────
    with st.sidebar:
        st.caption("Export")
        st.download_button(
            "⬇️ Burned area CSV",
            to_csv_bytes(df_burn),
            file_name="burned_area_selection.csv",
            mime="text/csv",
        )
        st.download_button(
            "⬇️ Land cover CSV",
            to_csv_bytes(df_lc),
            file_name="landcover_selection.csv",
            mime="text/csv",
        )
        # The ignition events were browsable but not exportable, so the one
        # record that places individual fires could not be taken elsewhere.
        # Same scope and years as everything else on the page.
        ign_all = load_ignitions()
        if ign_all is not None and not ign_all.empty:
            ign_sel = filter_ignitions(ign_all, selected_wilaya, commune_code,
                                       yr_min, yr_max)
            st.download_button(
                f"⬇️ Ignitions CSV ({len(ign_sel):,} events)",
                to_csv_bytes(ign_sel),
                file_name="ignitions_selection.csv",
                mime="text/csv",
                disabled=ign_sel.empty,
            )

    st.caption(
        "Algeria Wildfire Analysis · Built with Streamlit + Plotly · "
        "Data: NASA MODIS and FIRMS, Copernicus ERA5"
    )


if __name__ == "__main__":
    main()
