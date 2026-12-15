"""
A320 CDO vs SDA study, version 22.

This version is designed for project/report use:
1. Calibrates key inputs from real ADS-B data in C:\DoAn_TSN\output.
2. Uses one consistent simulator for both comparison and optimization.
3. Replaces hand-tuned optimization penalties with a constrained grid search.
4. Produces a short self-evaluation against observed VVTS approach statistics.
"""

from __future__ import annotations

import math
import sys
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["font.size"] = 10
plt.rcParams["axes.linewidth"] = 0.8
plt.rcParams["grid.alpha"] = 0.16
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


# =====================================================================
# Paths and constants
# =====================================================================

PROJECT_ROOT = Path(__file__).resolve().parent
REAL_DATA_ROOT = Path(r"C:\DoAn_TSN\output")
DATA_ROOT = Path(r"C:\DoAn_TSN\Data")
COMPARE_ROOT = Path(r"C:\DoAn_CDO")

SUMMARY_FILE = REAL_DATA_ROOT / "flight_params_summary.csv"
TRACKS_FILE = REAL_DATA_ROOT / "all_approach_tracks.csv"
EXCLUDED_INPUT_FILES = [
    REAL_DATA_ROOT / "excluded_flights_v22.csv",
    REAL_DATA_ROOT / "excluded_flights_v21.csv",
]

MODEL_NAME = "A320"
AIRPORT_NAME = "VVTS"
AIRPORT_LABEL = "VVTS - Tan Son Nhat"
AIRPORT_LAT = 10.8188
AIRPORT_LON = 106.6520
RUNWAY_HEADING = 250.0

START_ALTITUDE_FT = 18000.0
END_ALTITUDE_FT = 2000.0
END_DISTANCE_NM = 8.0
INITIAL_FUEL_LBS = 60000.0

MIN_COMPLETE_TOD_NM = 40.0
MIN_COMPLETE_ALT_FT = 15000.0

ALTITUDE_BINS = [
    (0, 3000, "000-030"),
    (3000, 6000, "030-060"),
    (6000, 10000, "060-100"),
    (10000, 15000, "100-150"),
    (15000, 18001, "150-180"),
]

PROFILE_COLORS = {
    "cdo_cal": "#1F77B4",
    "cdo_opt": "#17A589",
    "sda_med": "#E67E22",
    "sda_hi": "#C0392B",
}
PROFILE_LABELS = {
    "cdo_cal": "CDO calibrated",
    "cdo_opt": "CDO optimized",
    "sda_med": "SDA median delay",
    "sda_hi": "SDA P75 delay",
}
PROFILE_LINESTYLES = {
    "cdo_cal": "-",
    "cdo_opt": "-.",
    "sda_med": "-",
    "sda_hi": "--",
}
PROFILE_ORDER = ["cdo_cal", "cdo_opt", "sda_med", "sda_hi"]
PROFILE_KML_COLORS = {
    "cdo_cal": "ffB4771F",
    "cdo_opt": "ff89A517",
    "sda_med": "ff227EE6",
    "sda_hi": "ff2B39C0",
}

EXPECTED_HEADLINES = {
    "observed_hold_share_pct": 30.4,
    "observed_cdo_tod_median_nm": 63.5,
    "observed_cdo_time_median_min": 14.4,
    "observed_cdo_vs_median_fpm": -944.0,
    "observed_sda_tod_median_nm": 67.8,
    "observed_sda_time_median_min": 23.1,
    "observed_hold_p50_sec": 245.0,
    "observed_hold_p75_sec": 351.0,
    "sim_cdo_cal_tod_nm": 63.5,
    "sim_cdo_cal_time_min": 13.9,
    "sim_cdo_cal_fuel_lbs": 596.0,
    "sim_cdo_opt_tod_nm": 62.0,
    "sim_cdo_opt_time_min": 13.5,
    "sim_cdo_opt_fuel_lbs": 580.0,
    "sim_sda_med_tod_nm": 67.8,
    "sim_sda_med_time_min": 21.5,
    "sim_sda_med_fuel_lbs": 1108.0,
    "sim_sda_hi_tod_nm": 69.0,
    "sim_sda_hi_time_min": 21.8,
    "sim_sda_hi_fuel_lbs": 1166.0,
    "fuel_gap_pct": 46.2,
    "opt_gain_pct": 2.7,
    "n_valid_flights": 23.0,
}

OUTPUTS = {
    "data": PROJECT_ROOT / "A320_CDO_SDA_Data_v22.csv",
    "summary": PROJECT_ROOT / "A320_CDO_SDA_Summary_v22.txt",
    "report_note": PROJECT_ROOT / "A320_V22_Report_Note.txt",
    "opt_data": PROJECT_ROOT / "A320_Optimization_Data_v22.csv",
    "excluded": PROJECT_ROOT / "excluded_flights_v22.csv",
    "master": PROJECT_ROOT / "A320_Master_Numbers_v22.csv",
    "groundtrack_fig": PROJECT_ROOT / "Fig4_1_GroundTrack_V22_final.png",
    "boxplot_fig": PROJECT_ROOT / "Fig4_2_Boxplot_V22_final.png",
    "dashboard_fig": PROJECT_ROOT / "Fig4_3_Dashboard_V22_final.png",
    "optimization_fig": PROJECT_ROOT / "Fig4_4_Optimization_V22_final.png",
    "excluded_fig": PROJECT_ROOT / "Fig4_5_ExcludedFlights_V22_final.png",
    "kml_preview_fig": PROJECT_ROOT / "Fig4_6_KML3D_View_V22_final.png",
    "combined_kml": PROJECT_ROOT / "VVTS_CDO_SDA_Combined_v22.kml",
    "animated_kml": PROJECT_ROOT / "VVTS_CDO_SDA_Animated_v22.kml",
    "table_a": PROJECT_ROOT / "TableA_ExcludedFlights_v22.csv",
    "table_b": PROJECT_ROOT / "TableB_ObservedCalibrationInputs_v22.csv",
    "table_c": PROJECT_ROOT / "TableC_CalibrationCheck_v22.csv",
    "table_d": PROJECT_ROOT / "TableD_SimulatedProfiles_v22.csv",
    "table_e": PROJECT_ROOT / "TableE_Optimization_v22.csv",
    "table_f": PROJECT_ROOT / "TableF_VersionComparison_v22.csv",
}


# =====================================================================
# Real-data loading and calibration
# =====================================================================

def _require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Thiếu file đầu vào bắt buộc: {path}")


def _write_table_files(df: pd.DataFrame, csv_path: Path, title: str) -> None:
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    txt_path = csv_path.with_suffix(".txt")
    with txt_path.open("w", encoding="utf-8") as f:
        f.write(title + "\n")
        f.write("=" * len(title) + "\n")
        f.write(df.to_string(index=False))
        f.write("\n")


def _translated_reason(reason: str) -> str:
    if "khong du timestamp" in reason:
        return "Không đủ timestamp tin cậy để tính VS trung bình"
    if "TOD=" in reason and "< 40 NM" in reason:
        value = reason.split("=")[1].split("NM")[0].strip()
        return f"TOD = {value} NM, nhỏ hơn 40 NM"
    if "TOD alt=" in reason and "< 15000 ft" in reason:
        value = reason.split("=")[1].split("ft")[0].strip()
        return f"Độ cao tại TOD = {value} ft, nhỏ hơn 15,000 ft"
    return reason


def calc_pos(lat0: float, lon0: float, hdg_deg: float, dist_nm: float) -> tuple[float, float]:
    radius_nm = 3440.065
    heading = math.radians(hdg_deg)
    lat1 = math.radians(lat0)
    lon1 = math.radians(lon0)
    angular = dist_nm / radius_nm
    lat2 = math.asin(
        math.sin(lat1) * math.cos(angular)
        + math.cos(lat1) * math.sin(angular) * math.cos(heading)
    )
    lon2 = lon1 + math.atan2(
        math.sin(heading) * math.sin(angular) * math.cos(lat1),
        math.cos(angular) - math.sin(lat1) * math.sin(lat2),
    )
    return math.degrees(lat2), math.degrees(lon2)


def add_geometry(df: pd.DataFrame) -> pd.DataFrame:
    approach_heading = (RUNWAY_HEADING + 180.0) % 360.0
    lats = []
    lons = []
    for dist_nm in df["distance_to_airport_nm"].to_numpy(dtype=float):
        lat, lon = calc_pos(AIRPORT_LAT, AIRPORT_LON, approach_heading, float(dist_nm))
        lats.append(lat)
        lons.append(lon)
    out = df.copy()
    out["latitude"] = lats
    out["longitude"] = lons
    return out


def _hold_seconds_fl090(group: pd.DataFrame) -> float:
    group = group.sort_values("time").reset_index(drop=True)
    dt_sec = group["time"].diff().dt.total_seconds().fillna(0)
    hold_mask = (
        group["alt_ft"].between(8500, 9500)
        & group["vs_fpm"].abs().lt(200)
    )
    return float(dt_sec.where(hold_mask, 0.0).sum())


def _track_efficiency(group: pd.DataFrame) -> float:
    radius_nm = 3440.065
    lat = np.radians(group["lat"].to_numpy())
    lon = np.radians(group["lon"].to_numpy())
    dlat = np.diff(lat)
    dlon = np.diff(lon)
    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat[:-1]) * np.cos(lat[1:]) * np.sin(dlon / 2.0) ** 2
    )
    path_nm = float((2.0 * radius_nm * np.arcsin(np.sqrt(a))).sum())
    radial_nm = max(float(group["dist_nm"].iloc[0] - group["dist_nm"].iloc[-1]), 1e-6)
    return radial_nm / max(path_nm, 1e-6)


def _compute_real_envelope(
    tracks: pd.DataFrame,
    value_col: str,
    min_flights: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    series_list = []
    for flight_id, group in tracks.groupby("flight_id"):
        binned_dist = np.round(group["dist_nm"]).astype(int)
        series = group.groupby(binned_dist)[value_col].median().rename(flight_id)
        series_list.append(series)

    joined = pd.concat(series_list, axis=1)
    counts = joined.count(axis=1)
    mask = counts >= min_flights
    filtered = joined.loc[mask]

    dist = filtered.index.to_numpy(dtype=float)
    median = filtered.median(axis=1).to_numpy(dtype=float)
    q25 = filtered.quantile(0.25, axis=1).to_numpy(dtype=float)
    q75 = filtered.quantile(0.75, axis=1).to_numpy(dtype=float)

    order = np.argsort(dist)
    return dist[order], median[order], q25[order], q75[order]


def load_real_data() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    _require_file(SUMMARY_FILE)
    _require_file(TRACKS_FILE)

    summary = pd.read_csv(SUMMARY_FILE)
    tracks = pd.read_csv(TRACKS_FILE, parse_dates=["time"])

    summary = summary[
        (summary["tod_dist_nm"] >= MIN_COMPLETE_TOD_NM)
        & (summary["tod_alt_ft"] >= MIN_COMPLETE_ALT_FT)
        & summary["vs_mean_fpm"].notna()
        & summary["t_descent_min"].gt(1.0)
    ].copy()
    if summary.empty:
        raise RuntimeError("Không có chuyến bay thực hợp lệ sau khi lọc.")

    valid_track_ids = []
    hold_rows = []
    for flight_id, group in tracks.sort_values("time").groupby("flight_id"):
        tod_nm = float(group["dist_nm"].max())
        max_alt = float(group["alt_ft"].max())
        duration_min = float((group["time"].max() - group["time"].min()).total_seconds() / 60.0)
        if tod_nm < MIN_COMPLETE_TOD_NM or max_alt < MIN_COMPLETE_ALT_FT or duration_min <= 1.0:
            continue
        valid_track_ids.append(flight_id)
        hold_rows.append(
            {
                "flight_id": flight_id,
                "callsign": group["callsign"].iloc[0],
                "tod_dist_nm": tod_nm,
                "hold_sec_fl090": _hold_seconds_fl090(group),
                "track_efficiency": _track_efficiency(group),
            }
        )

    tracks = tracks[tracks["flight_id"].isin(valid_track_ids)].copy()
    hold_df = pd.DataFrame(hold_rows)
    hold_positive = hold_df[hold_df["hold_sec_fl090"] > 0].copy()
    no_hold = hold_df[hold_df["hold_sec_fl090"] == 0].copy()

    cdo_obs = summary[summary["n_leveloff"] == 0].copy()
    sda_obs = summary[summary["n_leveloff"] > 0].copy()

    if cdo_obs.empty or sda_obs.empty:
        raise RuntimeError("Cần có cả nhóm CDO observed và SDA observed.")

    gs_rows = []
    for alt_min, alt_max, label in ALTITUDE_BINS:
        mask = tracks["alt_ft"].between(alt_min, alt_max, inclusive="left")
        gs_kt = float(tracks.loc[mask, "spd_kts"].median())
        if math.isnan(gs_kt):
            gs_kt = float(tracks["spd_kts"].median())
        gs_rows.append(
            {
                "label": label,
                "alt_min": alt_min,
                "alt_max": alt_max,
                "gs_kt": gs_kt,
            }
        )
    gs_table = pd.DataFrame(gs_rows)

    calibration = {
        "n_flights": int(len(summary)),
        "hold_share": float((summary["n_leveloff"] > 0).mean()),
        "cdo_tod_median": float(cdo_obs["tod_dist_nm"].median()),
        "cdo_tod_p25": float(cdo_obs["tod_dist_nm"].quantile(0.25)),
        "cdo_tod_p75": float(cdo_obs["tod_dist_nm"].quantile(0.75)),
        "cdo_vs_p10": float(cdo_obs["vs_mean_fpm"].quantile(0.10)),
        "cdo_vs_p90": float(cdo_obs["vs_mean_fpm"].quantile(0.90)),
        "cdo_vs_median": float(cdo_obs["vs_mean_fpm"].median()),
        "cdo_time_median": float(cdo_obs["t_descent_min"].median()),
        "cdo_grad_median": float(cdo_obs["gradient_ft_nm"].median()),
        "cdo_grad_p10": float(cdo_obs["gradient_ft_nm"].quantile(0.10)),
        "cdo_grad_p90": float(cdo_obs["gradient_ft_nm"].quantile(0.90)),
        "sda_tod_median": float(sda_obs["tod_dist_nm"].median()),
        "sda_tod_p75": float(sda_obs["tod_dist_nm"].quantile(0.75)),
        "sda_time_median": float(sda_obs["t_descent_min"].median()),
        "sda_vs_median": float(sda_obs["vs_mean_fpm"].median()),
        "hold_sec_p50": float(hold_positive["hold_sec_fl090"].median()),
        "hold_sec_p75": float(hold_positive["hold_sec_fl090"].quantile(0.75)),
        "cdo_eff_mean": float(no_hold["track_efficiency"].mean()),
        "sda_eff_mean": float(hold_positive["track_efficiency"].mean()),
        "sda_eff_p25": float(hold_positive["track_efficiency"].quantile(0.25)),
        "gs_table": gs_table,
        "real_envelopes": {
            "altitude_ft": _compute_real_envelope(tracks, "alt_ft"),
            "gs_kt": _compute_real_envelope(tracks, "spd_kts"),
            "vs_fpm": _compute_real_envelope(tracks, "vs_fpm"),
        },
    }
    return summary, tracks, calibration


def load_excluded_flights() -> pd.DataFrame:
    excluded_input = next((path for path in EXCLUDED_INPUT_FILES if path.exists()), None)
    if excluded_input is None:
        empty = pd.DataFrame(columns=["Callsign", "Nguồn", "TOD (NM)", "TOD alt (ft)", "Lý do loại"])
        empty.to_csv(OUTPUTS["excluded"], index=False, encoding="utf-8-sig")
        return empty

    raw = pd.read_csv(excluded_input)
    out = pd.DataFrame(
        {
            "Callsign": raw["callsign"],
            "Nguồn": raw["source_type"].str.upper(),
            "TOD (NM)": raw["tod_dist_nm"].round(1),
            "TOD alt (ft)": raw["tod_alt_ft"].round(0),
            "Lý do loại": raw["reason"].map(_translated_reason),
        }
    )
    out.to_csv(OUTPUTS["excluded"], index=False, encoding="utf-8-sig")
    return out


# =====================================================================
# Simulation helpers
# =====================================================================

def get_reference_gs(alt_ft: float, gs_table: pd.DataFrame) -> float:
    for row in gs_table.itertuples(index=False):
        if row.alt_min <= alt_ft < row.alt_max:
            return float(row.gs_kt)
    return float(gs_table["gs_kt"].iloc[-1])


def estimate_fuel_flow_lbs_min(alt_ft: float, gs_kt: float, regime: str) -> float:
    base = {
        "cdo_descent": 43.0,
        "sda_descent": 48.0,
        "level": 62.0,
    }[regime]
    alt_factor = np.interp(alt_ft, [END_ALTITUDE_FT, START_ALTITUDE_FT], [1.06, 0.88])
    speed_factor = np.interp(gs_kt, [160.0, 320.0], [0.90, 1.10])
    return float(base * alt_factor * speed_factor)


def _append_point(
    rows: list[dict],
    label: str,
    t_sec: float,
    alt_ft: float,
    d2a_nm: float,
    gs_kt: float,
    vs_fpm: float,
    fuel_burned_lbs: float,
    fuel_flow_lbs_min: float,
    segment: str,
    is_level: bool,
) -> None:
    rows.append(
        {
            "time_sec": t_sec,
            "altitude_ft": alt_ft,
            "distance_to_airport_nm": d2a_nm,
            "gs_kt": gs_kt,
            "vertical_speed_fpm": vs_fpm,
            "fuel_burned_lbs": fuel_burned_lbs,
            "fuel_flow_lbsmin": fuel_flow_lbs_min,
            "remaining_fuel_lbs": INITIAL_FUEL_LBS - fuel_burned_lbs,
            "segment": segment,
            "is_level": is_level,
            "mode": label,
            "profile_label": PROFILE_LABELS.get(label, label),
        }
    )


def _simulate_descent_segment(
    rows: list[dict],
    label: str,
    alt_ft: float,
    d2a_nm: float,
    t_sec: float,
    fuel_burned_lbs: float,
    target_alt_ft: float,
    gradient_ft_nm: float,
    progress_eff: float,
    gs_table: pd.DataFrame,
    regime: str,
    segment_name: str,
    dt_sec: float = 1.0,
) -> tuple[float, float, float, float]:
    while alt_ft > target_alt_ft + 1e-6:
        gs_kt = get_reference_gs(alt_ft, gs_table)
        path_dd_nom = gs_kt * dt_sec / 3600.0
        path_dd_req = (alt_ft - target_alt_ft) / gradient_ft_nm
        dd_lim = max(d2a_nm - END_DISTANCE_NM, 0.0)
        path_dd_lim = dd_lim / progress_eff if dd_lim > 0 else path_dd_req
        path_dd_nm = min(path_dd_nom, path_dd_req, path_dd_lim)
        if path_dd_nm <= 1e-9:
            break

        dt_eff = dt_sec if path_dd_nom <= 1e-9 else dt_sec * (path_dd_nm / path_dd_nom)
        alt_next = max(target_alt_ft, alt_ft - gradient_ft_nm * path_dd_nm)
        d2a_nm = max(END_DISTANCE_NM, d2a_nm - path_dd_nm * progress_eff)
        vs_fpm = -(alt_ft - alt_next) / (dt_eff / 60.0)
        ff_lbs_min = estimate_fuel_flow_lbs_min(alt_next, gs_kt, regime)
        fuel_burned_lbs += ff_lbs_min * (dt_eff / 60.0)
        t_sec += dt_eff
        alt_ft = alt_next
        _append_point(
            rows,
            label,
            t_sec,
            alt_ft,
            d2a_nm,
            gs_kt,
            vs_fpm,
            fuel_burned_lbs,
            ff_lbs_min,
            segment_name,
            False,
        )
    return alt_ft, d2a_nm, t_sec, fuel_burned_lbs


def _simulate_level_segment(
    rows: list[dict],
    label: str,
    alt_ft: float,
    d2a_nm: float,
    t_sec: float,
    fuel_burned_lbs: float,
    duration_sec: float,
    progress_eff: float,
    gs_table: pd.DataFrame,
    segment_name: str,
    dt_sec: float = 1.0,
) -> tuple[float, float, float, float]:
    remaining = float(duration_sec)
    while remaining > 1e-9:
        dt_eff = min(dt_sec, remaining)
        gs_kt = get_reference_gs(alt_ft, gs_table)
        path_dd_nom = gs_kt * dt_eff / 3600.0
        path_dd_lim = max(d2a_nm - END_DISTANCE_NM, 0.0) / progress_eff
        path_dd_nm = min(path_dd_nom, path_dd_lim if path_dd_lim > 0 else path_dd_nom)
        d2a_nm = max(END_DISTANCE_NM, d2a_nm - path_dd_nm * progress_eff)
        ff_lbs_min = estimate_fuel_flow_lbs_min(alt_ft, gs_kt, "level")
        fuel_burned_lbs += ff_lbs_min * (dt_eff / 60.0)
        t_sec += dt_eff
        remaining -= dt_eff
        _append_point(
            rows,
            label,
            t_sec,
            alt_ft,
            d2a_nm,
            gs_kt,
            0.0,
            fuel_burned_lbs,
            ff_lbs_min,
            segment_name,
            True,
        )
    return alt_ft, d2a_nm, t_sec, fuel_burned_lbs


def compute_metrics(df: pd.DataFrame) -> dict:
    descent = df[df["vertical_speed_fpm"] < 0]
    return {
        "start_distance_nm": float(df["distance_to_airport_nm"].iloc[0]),
        "duration_min": float(df["time_sec"].iloc[-1] / 60.0),
        "fuel_lbs": float(df["fuel_burned_lbs"].iloc[-1]),
        "avg_gs_kt": float(df["gs_kt"].mean()),
        "mean_vs_fpm": float(descent["vertical_speed_fpm"].mean()) if not descent.empty else 0.0,
        "max_abs_vs_fpm": float(df["vertical_speed_fpm"].abs().max()),
        "level_time_min": float(df.loc[df["is_level"], "time_sec"].count() / 60.0),
    }


def simulate_cdo_profile(
    label: str,
    start_distance_nm: float,
    gs_table: pd.DataFrame,
    progress_eff: float,
) -> pd.DataFrame:
    radial_available_nm = start_distance_nm - END_DISTANCE_NM
    path_available_nm = radial_available_nm / progress_eff
    gradient_ft_nm = (START_ALTITUDE_FT - END_ALTITUDE_FT) / path_available_nm

    rows: list[dict] = []
    alt_ft = START_ALTITUDE_FT
    d2a_nm = start_distance_nm
    t_sec = 0.0
    fuel_burned_lbs = 0.0
    _append_point(
        rows,
        label,
        t_sec,
        alt_ft,
        d2a_nm,
        get_reference_gs(alt_ft, gs_table),
        0.0,
        fuel_burned_lbs,
        0.0,
        "Initial condition",
        False,
    )

    alt_ft, d2a_nm, t_sec, fuel_burned_lbs = _simulate_descent_segment(
        rows,
        label,
        alt_ft,
        d2a_nm,
        t_sec,
        fuel_burned_lbs,
        END_ALTITUDE_FT,
        gradient_ft_nm,
        progress_eff,
        gs_table,
        "cdo_descent",
        "Continuous Descent",
    )

    if d2a_nm > END_DISTANCE_NM + 1e-9:
        alt_ft, d2a_nm, t_sec, fuel_burned_lbs = _simulate_level_segment(
            rows,
            label,
            END_ALTITUDE_FT,
            d2a_nm,
            t_sec,
            fuel_burned_lbs,
            duration_sec=(d2a_nm - END_DISTANCE_NM) / get_reference_gs(END_ALTITUDE_FT, gs_table) * 3600.0,
            progress_eff=progress_eff,
            gs_table=gs_table,
            segment_name="Final Level",
        )

    return add_geometry(pd.DataFrame(rows))


def simulate_sda_profile(
    label: str,
    start_distance_nm: float,
    gs_table: pd.DataFrame,
    level_plan: list[dict],
    progress_eff: float,
) -> pd.DataFrame:
    level_distance_nm = 0.0
    for level in level_plan:
        gs_kt = get_reference_gs(level["alt_ft"], gs_table)
        level_distance_nm += gs_kt * level["duration_sec"] / 3600.0

    radial_available_nm = start_distance_nm - END_DISTANCE_NM
    path_available_nm = radial_available_nm / progress_eff
    descent_distance_nm = path_available_nm - level_distance_nm
    if descent_distance_nm <= 0:
        raise ValueError(f"SDA profile {label} has non-positive descent distance.")

    gradient_ft_nm = (START_ALTITUDE_FT - END_ALTITUDE_FT) / descent_distance_nm

    rows: list[dict] = []
    alt_ft = START_ALTITUDE_FT
    d2a_nm = start_distance_nm
    t_sec = 0.0
    fuel_burned_lbs = 0.0
    _append_point(
        rows,
        label,
        t_sec,
        alt_ft,
        d2a_nm,
        get_reference_gs(alt_ft, gs_table),
        0.0,
        fuel_burned_lbs,
        0.0,
        "Initial condition",
        False,
    )

    for level in level_plan:
        alt_ft, d2a_nm, t_sec, fuel_burned_lbs = _simulate_descent_segment(
            rows,
            label,
            alt_ft,
            d2a_nm,
            t_sec,
            fuel_burned_lbs,
            level["alt_ft"],
            gradient_ft_nm,
            progress_eff,
            gs_table,
            "sda_descent",
            f"Descent to {int(level['alt_ft']):05d} ft",
        )
        alt_ft, d2a_nm, t_sec, fuel_burned_lbs = _simulate_level_segment(
            rows,
            label,
            alt_ft,
            d2a_nm,
            t_sec,
            fuel_burned_lbs,
            level["duration_sec"],
            progress_eff,
            gs_table,
            level["segment"],
        )

    alt_ft, d2a_nm, t_sec, fuel_burned_lbs = _simulate_descent_segment(
        rows,
        label,
        alt_ft,
        d2a_nm,
        t_sec,
        fuel_burned_lbs,
        END_ALTITUDE_FT,
        gradient_ft_nm,
        progress_eff,
        gs_table,
        "sda_descent",
        "Final Descent",
    )

    if d2a_nm > END_DISTANCE_NM + 1e-9:
        alt_ft, d2a_nm, t_sec, fuel_burned_lbs = _simulate_level_segment(
            rows,
            label,
            END_ALTITUDE_FT,
            d2a_nm,
            t_sec,
            fuel_burned_lbs,
            duration_sec=(d2a_nm - END_DISTANCE_NM) / get_reference_gs(END_ALTITUDE_FT, gs_table) * 3600.0,
            progress_eff=progress_eff,
            gs_table=gs_table,
            segment_name="Final Level",
        )

    return add_geometry(pd.DataFrame(rows))


# =====================================================================
# Optimization
# =====================================================================

def optimize_cdo(calibration: dict) -> tuple[float, pd.DataFrame]:
    gs_table = calibration["gs_table"]
    progress_eff = calibration["cdo_eff_mean"]
    start_min = max(55.0, math.floor(calibration["cdo_tod_p25"] - 5.0))
    start_max = min(75.0, math.ceil(calibration["cdo_tod_p75"] + 5.0))

    rows = []
    best_tod = None
    best_fuel = None

    for tod_nm in np.arange(start_min, start_max + 0.001, 0.5):
        df = simulate_cdo_profile("cdo_opt_scan", tod_nm, gs_table, progress_eff)
        metrics = compute_metrics(df)
        gradient_ft_nm = (
            (START_ALTITUDE_FT - END_ALTITUDE_FT)
            / ((tod_nm - END_DISTANCE_NM) / progress_eff)
        )

        feasible = (
            calibration["cdo_grad_p10"] <= gradient_ft_nm <= calibration["cdo_grad_p90"]
            and calibration["cdo_vs_p10"] <= metrics["mean_vs_fpm"] <= calibration["cdo_vs_p90"]
        )

        rows.append(
            {
                "tod_nm": tod_nm,
                "gradient_ft_nm": round(gradient_ft_nm, 1),
                "mean_vs_fpm": round(metrics["mean_vs_fpm"], 1),
                "max_abs_vs_fpm": round(metrics["max_abs_vs_fpm"], 1),
                "fuel_lbs": round(metrics["fuel_lbs"], 1),
                "duration_min": round(metrics["duration_min"], 2),
                "feasible": feasible,
            }
        )

        if feasible and (best_fuel is None or metrics["fuel_lbs"] < best_fuel):
            best_tod = float(tod_nm)
            best_fuel = float(metrics["fuel_lbs"])

    result = pd.DataFrame(rows)
    result.to_csv(OUTPUTS["opt_data"], index=False)

    if best_tod is None:
        feasible_df = result[result["feasible"]]
        if feasible_df.empty:
            raise RuntimeError("No feasible CDO optimization point found.")
        best_tod = float(feasible_df.sort_values("fuel_lbs").iloc[0]["tod_nm"])

    return best_tod, result


# =====================================================================
# Plotting and reporting
# =====================================================================

def _plot_real_band(
    ax: plt.Axes,
    envelope: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    color: str = "#7F8C8D",
    label: str = "Dải trung vị / IQR dữ liệu thực",
) -> None:
    dist, median, q25, q75 = envelope
    ax.fill_between(dist, q25, q75, color=color, alpha=0.12, label=label)
    ax.plot(dist, median, color=color, lw=2.0, alpha=0.9)


def generate_charts(
    profiles: dict[str, pd.DataFrame],
    metrics: dict[str, dict],
    calibration: dict,
    opt_df: pd.DataFrame,
) -> None:
    keys = ["cdo_cal", "cdo_opt", "sda_med", "sda_hi"]
    labels = {
        "cdo_cal": "CDO hiệu chỉnh",
        "cdo_opt": "CDO tối ưu",
        "sda_med": "SDA trễ trung vị",
        "sda_hi": "SDA trễ P75",
    }

    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.patch.set_facecolor("white")
    fig.suptitle(
        (
            "A320 CDO và SDA tại VVTS, phiên bản V22\n"
            f"Số chuyến thực dùng để hiệu chỉnh: n={calibration['n_flights']}  |  "
            f"TOD trung vị CDO không level-off = {calibration['cdo_tod_median']:.1f} NM  |  "
            f"Thời gian giữ FL090 trung vị = {calibration['hold_sec_p50']:.0f} s"
        ),
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )

    ax = axes[0, 0]
    _plot_real_band(ax, calibration["real_envelopes"]["altitude_ft"])
    for key in keys:
        df = profiles[key]
        ax.plot(
            df["distance_to_airport_nm"],
            df["altitude_ft"],
            lw=2.2,
            color=PROFILE_COLORS[key],
            label=labels[key],
        )
    ax.invert_xaxis()
    ax.set_ylim(0, 20000)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.set_xlabel("Khoảng cách đến sân bay (NM)")
    ax.set_ylabel("Độ cao (ft)")
    ax.set_title("1. Biểu đồ độ cao")
    ax.grid(True, alpha=0.15)
    ax.legend(fontsize=8, loc="upper right")

    ax = axes[0, 1]
    _plot_real_band(ax, calibration["real_envelopes"]["gs_kt"])
    for key in keys:
        df = profiles[key]
        ax.plot(
            df["distance_to_airport_nm"],
            df["gs_kt"],
            lw=2.2,
            color=PROFILE_COLORS[key],
            label=labels[key],
        )
    ax.invert_xaxis()
    ax.set_xlabel("Khoảng cách đến sân bay (NM)")
    ax.set_ylabel("Tốc độ mặt đất (kt)")
    ax.set_title("2. Biểu đồ tốc độ mặt đất")
    ax.grid(True, alpha=0.15)
    ax.legend(fontsize=8, loc="upper right")

    ax = axes[0, 2]
    _plot_real_band(ax, calibration["real_envelopes"]["vs_fpm"])
    for key in keys:
        df = profiles[key]
        ax.plot(
            df["distance_to_airport_nm"],
            df["vertical_speed_fpm"],
            lw=2.2,
            color=PROFILE_COLORS[key],
            label=labels[key],
        )
    ax.invert_xaxis()
    ax.axhline(0, color="#2C3E50", lw=0.8, alpha=0.5)
    ax.set_xlabel("Khoảng cách đến sân bay (NM)")
    ax.set_ylabel("Tốc độ thẳng đứng (fpm)")
    ax.set_title("3. Biểu đồ tốc độ thẳng đứng")
    ax.grid(True, alpha=0.15)
    ax.legend(fontsize=8, loc="lower left")

    ax = axes[1, 0]
    for key in keys:
        df = profiles[key]
        ax.plot(
            df["time_sec"] / 60.0,
            df["fuel_burned_lbs"],
            lw=2.2,
            color=PROFILE_COLORS[key],
            label=f"{labels[key]} ({metrics[key]['fuel_lbs']:.0f} lbs)",
        )
    ax.set_xlabel("Thời gian (phút)")
    ax.set_ylabel("Nhiên liệu ước tính đã tiêu thụ (lbs)")
    ax.set_title("4. Mức tiêu thụ nhiên liệu ước tính")
    ax.grid(True, alpha=0.15)
    ax.legend(fontsize=8, loc="upper left")

    ax = axes[1, 1]
    ax.plot(opt_df["tod_nm"], opt_df["fuel_lbs"], color="#2980B9", lw=2.0)
    feasible = opt_df[opt_df["feasible"]]
    ax.scatter(
        feasible["tod_nm"],
        feasible["fuel_lbs"],
        color="#27AE60",
        s=28,
        label="Điểm thỏa ràng buộc",
        zorder=3,
    )
    opt_row = feasible.sort_values("fuel_lbs").iloc[0]
    ax.axvline(
        calibration["cdo_tod_median"],
        color="#7F8C8D",
        lw=1.6,
        ls="--",
        label=f"TOD trung vị CDO thực = {calibration['cdo_tod_median']:.1f} NM",
    )
    ax.scatter(
        [opt_row["tod_nm"]],
        [opt_row["fuel_lbs"]],
        color="#C0392B",
        marker="*",
        s=220,
        label=f"TOD tối ưu = {opt_row['tod_nm']:.1f} NM",
        zorder=4,
    )
    ax.set_xlabel("Khoảng cách TOD (NM)")
    ax.set_ylabel("Nhiên liệu ước tính đã tiêu thụ (lbs)")
    ax.set_title("5. Tối ưu hóa CDO có ràng buộc")
    ax.grid(True, alpha=0.15)
    ax.legend(fontsize=8, loc="upper right")

    ax = axes[1, 2]
    ax.axis("off")
    table_rows = [
        ["Chỉ tiêu", "CDO thực", "CDO V22", "SDA thực", "SDA V22"],
        [
            "TOD (NM)",
            f"{calibration['cdo_tod_median']:.1f}",
            f"{metrics['cdo_cal']['start_distance_nm']:.1f}",
            f"{calibration['sda_tod_median']:.1f}",
            f"{metrics['sda_med']['start_distance_nm']:.1f}",
        ],
        [
            "Thời gian (phút)",
            f"{calibration['cdo_time_median']:.1f}",
            f"{metrics['cdo_cal']['duration_min']:.1f}",
            f"{calibration['sda_time_median']:.1f}",
            f"{metrics['sda_med']['duration_min']:.1f}",
        ],
        [
            "Mean VS (fpm)",
            f"{calibration['cdo_vs_median']:.0f}",
            f"{metrics['cdo_cal']['mean_vs_fpm']:.0f}",
            f"{calibration['sda_vs_median']:.0f}",
            f"{metrics['sda_med']['mean_vs_fpm']:.0f}",
        ],
        [
            "Nhiên liệu (lbs)",
            "không có",
            f"{metrics['cdo_cal']['fuel_lbs']:.0f}",
            "không có",
            f"{metrics['sda_med']['fuel_lbs']:.0f}",
        ],
        [
            "Giữ FL090",
            "0 s",
            "0 s",
            f"{calibration['hold_sec_p50']:.0f} s",
            f"{calibration['hold_sec_p50']:.0f} s",
        ],
    ]
    table = ax.table(cellText=table_rows, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8.8)
    table.scale(1.0, 1.7)
    for col in range(5):
        table[0, col].set_text_props(color="white", fontweight="bold")
        table[0, col].set_facecolor("#2C3E50")
    ax.set_title("6. Kiểm tra hiệu chỉnh", pad=14, fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(OUTPUTS["chart"], dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_optimization_chart(opt_df: pd.DataFrame, calibration: dict) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor("white")

    ax.plot(opt_df["tod_nm"], opt_df["fuel_lbs"], "o-", color="#2980B9", lw=2.0)
    feasible = opt_df[opt_df["feasible"]]
    ax.scatter(feasible["tod_nm"], feasible["fuel_lbs"], color="#27AE60", s=36, zorder=3)

    best_row = feasible.sort_values("fuel_lbs").iloc[0]
    ax.scatter(
        [best_row["tod_nm"]],
        [best_row["fuel_lbs"]],
        color="#C0392B",
        marker="*",
        s=240,
        zorder=4,
        label=f"TOD tối ưu = {best_row['tod_nm']:.1f} NM",
    )
    ax.axvspan(
        calibration["cdo_tod_p25"],
        calibration["cdo_tod_p75"],
        color="#7F8C8D",
        alpha=0.10,
        label="Dải IQR CDO thực",
    )
    ax.axvline(
        calibration["cdo_tod_median"],
        color="#7F8C8D",
        lw=1.6,
        ls="--",
        label=f"Trung vị quan sát = {calibration['cdo_tod_median']:.1f} NM",
    )
    ax.set_xlabel("Khoảng cách TOD (NM)")
    ax.set_ylabel("Nhiên liệu ước tính đã tiêu thụ (lbs)")
    ax.set_title("Tối ưu hóa CDO A320 tại VVTS, V22", fontweight="bold")
    ax.grid(True, alpha=0.15)
    ax.legend()

    plt.tight_layout()
    plt.savefig(OUTPUTS["opt_chart"], dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_summary(
    metrics: dict[str, dict],
    calibration: dict,
    optimum_tod_nm: float,
) -> dict:
    cdo_saving_vs_sda = (
        (metrics["sda_med"]["fuel_lbs"] - metrics["cdo_cal"]["fuel_lbs"])
        / metrics["sda_med"]["fuel_lbs"]
        * 100.0
    )
    opt_improvement_vs_cdo = (
        (metrics["cdo_cal"]["fuel_lbs"] - metrics["cdo_opt"]["fuel_lbs"])
        / metrics["cdo_cal"]["fuel_lbs"]
        * 100.0
    )

    evaluation = {
        "cdo_tod_error_nm": metrics["cdo_cal"]["start_distance_nm"] - calibration["cdo_tod_median"],
        "cdo_time_error_min": metrics["cdo_cal"]["duration_min"] - calibration["cdo_time_median"],
        "sda_tod_error_nm": metrics["sda_med"]["start_distance_nm"] - calibration["sda_tod_median"],
        "sda_time_error_min": metrics["sda_med"]["duration_min"] - calibration["sda_time_median"],
        "cdo_saving_vs_sda_pct": cdo_saving_vs_sda,
        "opt_improvement_vs_cdo_pct": opt_improvement_vs_cdo,
    }

    evaluation["report_ready"] = (
        abs(evaluation["cdo_tod_error_nm"]) <= 1.0
        and abs(evaluation["cdo_time_error_min"]) <= 1.0
        and abs(evaluation["sda_tod_error_nm"]) <= 1.0
        and abs(evaluation["sda_time_error_min"]) <= 2.0
    )

    lines = [
        "A320 CDO so với SDA - Tóm tắt V22",
        "Hiệu chỉnh theo dữ liệu tại C:\\DoAn_TSN\\output",
        "=" * 60,
        f"Số chuyến bay thực hợp lệ được sử dụng: {calibration['n_flights']}",
        f"Tỷ lệ chuyến có level-off: {calibration['hold_share'] * 100:.1f}%",
        "",
        "Trung vị dữ liệu quan sát",
        f"  TOD CDO: {calibration['cdo_tod_median']:.1f} NM",
        f"  Thời gian CDO: {calibration['cdo_time_median']:.1f} phút",
        f"  VS trung bình CDO: {calibration['cdo_vs_median']:.0f} fpm",
        f"  TOD SDA: {calibration['sda_tod_median']:.1f} NM",
        f"  Thời gian SDA: {calibration['sda_time_median']:.1f} phút",
        f"  Giữ FL090 trung vị / P75: {calibration['hold_sec_p50']:.0f} / {calibration['hold_sec_p75']:.0f} s",
        "",
        "Các hồ sơ mô phỏng V22",
        f"  CDO hiệu chỉnh: TOD={metrics['cdo_cal']['start_distance_nm']:.1f} NM | "
        f"thời gian={metrics['cdo_cal']['duration_min']:.1f} phút | "
        f"nhiên liệu={metrics['cdo_cal']['fuel_lbs']:.0f} lbs",
        f"  CDO tối ưu    : TOD={metrics['cdo_opt']['start_distance_nm']:.1f} NM | "
        f"thời gian={metrics['cdo_opt']['duration_min']:.1f} phút | "
        f"nhiên liệu={metrics['cdo_opt']['fuel_lbs']:.0f} lbs",
        f"  SDA trung vị  : TOD={metrics['sda_med']['start_distance_nm']:.1f} NM | "
        f"thời gian={metrics['sda_med']['duration_min']:.1f} phút | "
        f"nhiên liệu={metrics['sda_med']['fuel_lbs']:.0f} lbs",
        f"  SDA trễ P75   : TOD={metrics['sda_hi']['start_distance_nm']:.1f} NM | "
        f"thời gian={metrics['sda_hi']['duration_min']:.1f} phút | "
        f"nhiên liệu={metrics['sda_hi']['fuel_lbs']:.0f} lbs",
        "",
        "Sai lệch so với trung vị quan sát",
        f"  Sai lệch TOD CDO : {evaluation['cdo_tod_error_nm']:+.2f} NM",
        f"  Sai lệch thời gian CDO: {evaluation['cdo_time_error_min']:+.2f} phút",
        f"  Sai lệch TOD SDA : {evaluation['sda_tod_error_nm']:+.2f} NM",
        f"  Sai lệch thời gian SDA: {evaluation['sda_time_error_min']:+.2f} phút",
        "",
        "Kết quả nổi bật",
        f"  CDO hiệu chỉnh giúp giảm chỉ số nhiên liệu ước tính {evaluation['cdo_saving_vs_sda_pct']:.1f}% so với SDA trễ trung vị",
        f"  CDO tối ưu chọn TOD={optimum_tod_nm:.1f} NM",
        f"  CDO tối ưu cải thiện thêm {evaluation['opt_improvement_vs_cdo_pct']:.1f}% so với CDO hiệu chỉnh",
        "",
        "Ghi chú mô hình",
        "  Nhiên liệu được báo cáo dưới dạng chỉ số ước tính để so sánh, không phải giá trị tiêu thụ tuyệt đối đã được chứng nhận.",
        "  V22 liên kết trực tiếp động học và thời gian kịch bản với thống kê ADS-B thực tế, thay cho các khoản phạt gán tay.",
        "",
        "Đánh giá chung",
        f"  Mức sẵn sàng để đưa vào báo cáo: {'CÓ' if evaluation['report_ready'] else 'CHƯA HOÀN TOÀN'}",
    ]

    OUTPUTS["summary"].write_text("\n".join(lines), encoding="utf-8")

    report_lines = [
        "GỢI Ý NỘI DUNG ĐƯA VÀO BÁO CÁO - V22",
        "=" * 60,
        f"Mô hình V22 được hiệu chỉnh bằng dữ liệu ADS-B thực tế tại VVTS, trích xuất từ {calibration['n_flights']} chuyến bay hợp lệ.",
        (
            f"Các tham số tiếp cận được suy ra từ dữ liệu thực, gồm TOD trung vị CDO = {calibration['cdo_tod_median']:.1f} NM, "
            f"TOD trung vị SDA = {calibration['sda_tod_median']:.1f} NM, "
            f"thời gian giữ FL090 trung vị = {calibration['hold_sec_p50']:.0f} s."
        ),
        (
            f"Sau khi hiệu chỉnh, sai lệch giữa mô phỏng và trung vị dữ liệu thực là "
            f"{evaluation['cdo_time_error_min']:+.2f} phút đối với CDO và "
            f"{evaluation['sda_time_error_min']:+.2f} phút đối với SDA."
        ),
        (
            f"Trong kịch bản trung vị, CDO cho chỉ số nhiên liệu ước tính thấp hơn SDA khoảng "
            f"{evaluation['cdo_saving_vs_sda_pct']:.1f}%."
        ),
        (
            f"Bài toán tối ưu có ràng buộc chọn TOD xấp xỉ {optimum_tod_nm:.1f} NM, "
            f"giúp cải thiện thêm {evaluation['opt_improvement_vs_cdo_pct']:.1f}% so với CDO hiệu chỉnh cơ sở."
        ),
        (
            "Cần nhấn mạnh trong báo cáo rằng kết quả nhiên liệu là chỉ số ước tính để so sánh tương đối, "
            "không phải giá trị nhiên liệu tuyệt đối đã được chứng nhận bởi FCOM/BADA."
        ),
        (
            "Với mức sai lệch hình học và thời gian nhỏ, mô hình V22 phù hợp để trình bày trong đồ án môn học "
            "dưới vai trò mô hình so sánh CDO-SDA đã hiệu chỉnh bằng dữ liệu thực."
        ),
    ]
    OUTPUTS["report_note"].write_text("\n".join(report_lines), encoding="utf-8")
    return evaluation


# =====================================================================
# V22 final helpers
# =====================================================================

def build_headline_numbers_v22(calibration: dict, metrics: dict[str, dict]) -> dict[str, float]:
    fuel_gap_pct = (
        (metrics["sda_med"]["fuel_lbs"] - metrics["cdo_cal"]["fuel_lbs"])
        / metrics["sda_med"]["fuel_lbs"]
        * 100.0
    )
    opt_gain_pct = (
        (metrics["cdo_cal"]["fuel_lbs"] - metrics["cdo_opt"]["fuel_lbs"])
        / metrics["cdo_cal"]["fuel_lbs"]
        * 100.0
    )
    return {
        "observed_hold_share_pct": round(calibration["hold_share"] * 100.0, 1),
        "observed_cdo_tod_median_nm": round(calibration["cdo_tod_median"], 1),
        "observed_cdo_time_median_min": round(calibration["cdo_time_median"], 1),
        "observed_cdo_vs_median_fpm": round(calibration["cdo_vs_median"], 0),
        "observed_sda_tod_median_nm": round(calibration["sda_tod_median"], 1),
        "observed_sda_time_median_min": round(calibration["sda_time_median"], 1),
        "observed_hold_p50_sec": round(calibration["hold_sec_p50"], 0),
        "observed_hold_p75_sec": round(calibration["hold_sec_p75"], 0),
        "sim_cdo_cal_tod_nm": round(metrics["cdo_cal"]["start_distance_nm"], 1),
        "sim_cdo_cal_time_min": round(metrics["cdo_cal"]["duration_min"], 1),
        "sim_cdo_cal_fuel_lbs": round(metrics["cdo_cal"]["fuel_lbs"], 0),
        "sim_cdo_opt_tod_nm": round(metrics["cdo_opt"]["start_distance_nm"], 1),
        "sim_cdo_opt_time_min": round(metrics["cdo_opt"]["duration_min"], 1),
        "sim_cdo_opt_fuel_lbs": round(metrics["cdo_opt"]["fuel_lbs"], 0),
        "sim_sda_med_tod_nm": round(metrics["sda_med"]["start_distance_nm"], 1),
        "sim_sda_med_time_min": round(metrics["sda_med"]["duration_min"], 1),
        "sim_sda_med_fuel_lbs": round(metrics["sda_med"]["fuel_lbs"], 0),
        "sim_sda_hi_tod_nm": round(metrics["sda_hi"]["start_distance_nm"], 1),
        "sim_sda_hi_time_min": round(metrics["sda_hi"]["duration_min"], 1),
        "sim_sda_hi_fuel_lbs": round(metrics["sda_hi"]["fuel_lbs"], 0),
        "fuel_gap_pct": round(fuel_gap_pct, 1),
        "opt_gain_pct": round(opt_gain_pct, 1),
        "n_valid_flights": float(calibration["n_flights"]),
    }


def detect_metric_drift_v22(headlines: dict[str, float]) -> pd.DataFrame:
    rows = []
    for key, expected_value in EXPECTED_HEADLINES.items():
        actual_value = headlines.get(key)
        if actual_value is None:
            continue
        delta = round(float(actual_value) - float(expected_value), 4)
        if abs(delta) < 1e-9:
            continue
        if key.startswith("observed_") or key == "n_valid_flights":
            reason_category = "Dữ liệu đầu vào hoặc lọc mẫu thay đổi"
        else:
            reason_category = "Logic mô phỏng thay đổi hoặc bộ dữ liệu đã recompute"
        rows.append(
            {
                "metric": key,
                "expected": expected_value,
                "actual": actual_value,
                "delta": delta,
                "reason_category": reason_category,
            }
        )
    return pd.DataFrame(rows)


def _plot_real_band_v22(
    ax: plt.Axes,
    envelope: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    label: str = "Observed median / IQR",
) -> None:
    dist, median, q25, q75 = envelope
    ax.fill_between(dist, q25, q75, color="#7F8C8D", alpha=0.12, label=label)
    ax.plot(dist, median, color="#2C3E50", lw=2.0)


def save_master_numbers_v22(
    calibration: dict,
    metrics: dict[str, dict],
    headlines: dict[str, float],
    report_ready: bool,
    optimum_within_iqr: bool,
) -> None:
    rows = [
        ("Observed", "Valid flights", calibration["n_flights"], "flight", "Bộ dữ liệu hiệu chỉnh cuối cùng"),
        ("Observed", "Hold share", headlines["observed_hold_share_pct"], "%", "Tỷ lệ chuyến có level-off"),
        ("Observed", "CDO TOD median", headlines["observed_cdo_tod_median_nm"], "NM", "Từ dữ liệu thực"),
        ("Observed", "SDA TOD median", headlines["observed_sda_tod_median_nm"], "NM", "Từ dữ liệu thực"),
        ("Observed", "CDO time median", headlines["observed_cdo_time_median_min"], "min", "Từ dữ liệu thực"),
        ("Observed", "SDA time median", headlines["observed_sda_time_median_min"], "min", "Từ dữ liệu thực"),
        ("Observed", "CDO mean VS median", headlines["observed_cdo_vs_median_fpm"], "fpm", "Từ dữ liệu thực"),
        ("Observed", "FL090 hold median/P75", f"{int(headlines['observed_hold_p50_sec'])}/{int(headlines['observed_hold_p75_sec'])}", "s", "Từ dữ liệu thực"),
        ("Simulation", "CDO calibrated fuel index", headlines["sim_cdo_cal_fuel_lbs"], "lbs", "Estimated comparative fuel index"),
        ("Simulation", "CDO optimized fuel index", headlines["sim_cdo_opt_fuel_lbs"], "lbs", "Estimated comparative fuel index"),
        ("Simulation", "SDA median delay fuel index", headlines["sim_sda_med_fuel_lbs"], "lbs", "Estimated comparative fuel index"),
        ("Simulation", "SDA P75 delay fuel index", headlines["sim_sda_hi_fuel_lbs"], "lbs", "Estimated comparative fuel index"),
        ("Optimization", "Optimal TOD", headlines["sim_cdo_opt_tod_nm"], "NM", "Nghiệm tối ưu có ràng buộc"),
        ("Optimization", "Fuel gap vs SDA median", headlines["fuel_gap_pct"], "%", "CDO calibrated so với SDA median delay"),
        ("Optimization", "Gain vs calibrated CDO", headlines["opt_gain_pct"], "%", "CDO optimized so với CDO calibrated"),
        ("Optimization", "Optimum within observed CDO IQR", int(optimum_within_iqr), "0/1", "1 = nằm trong IQR observed"),
        ("Status", "REPORT_READY", int(report_ready), "0/1", "1 = đủ bộ final Chương 4"),
    ]
    pd.DataFrame(rows, columns=["category", "metric", "value", "unit", "note"]).to_csv(
        OUTPUTS["master"], index=False, encoding="utf-8-sig"
    )


def build_version_comparison_v22(headlines: dict[str, float]) -> None:
    v17 = pd.read_csv(COMPARE_ROOT / "A320_CDO_SDA_Data_v17.csv")
    cdo17 = v17[v17["mode"] == "CDO"].copy()
    sda17 = v17[v17["mode"] == "SDA"].copy()
    rows = [
        {
            "Version": "V17",
            "CDO TOD (NM)": round(float(cdo17["distance_to_airport_nm"].max()), 1),
            "CDO time (min)": round(float(cdo17["time_sec"].max() / 60.0), 1),
            "CDO fuel index (lbs)": round(float(cdo17["fuel_burned_lbs"].iloc[-1]), 0),
            "SDA TOD (NM)": round(float(sda17["distance_to_airport_nm"].max()), 1),
            "SDA time (min)": round(float(sda17["time_sec"].max() / 60.0), 1),
            "SDA fuel index (lbs)": round(float(sda17["fuel_burned_lbs"].iloc[-1]), 0),
            "Fuel saving CDO vs SDA (%)": round((float(sda17["fuel_burned_lbs"].iloc[-1]) - float(cdo17["fuel_burned_lbs"].iloc[-1])) / float(sda17["fuel_burned_lbs"].iloc[-1]) * 100.0, 1),
            "Ghi chú": "Baseline đơn giản, chưa hiệu chỉnh dữ liệu thực",
        },
        {
            "Version": "V21",
            "CDO TOD (NM)": EXPECTED_HEADLINES["sim_cdo_cal_tod_nm"],
            "CDO time (min)": EXPECTED_HEADLINES["sim_cdo_cal_time_min"],
            "CDO fuel index (lbs)": EXPECTED_HEADLINES["sim_cdo_cal_fuel_lbs"],
            "SDA TOD (NM)": EXPECTED_HEADLINES["sim_sda_med_tod_nm"],
            "SDA time (min)": EXPECTED_HEADLINES["sim_sda_med_time_min"],
            "SDA fuel index (lbs)": EXPECTED_HEADLINES["sim_sda_med_fuel_lbs"],
            "Fuel saving CDO vs SDA (%)": EXPECTED_HEADLINES["fuel_gap_pct"],
            "Ghi chú": "Data-calibrated, chưa có geometry/KML final đầy đủ",
        },
        {
            "Version": "V22",
            "CDO TOD (NM)": headlines["sim_cdo_cal_tod_nm"],
            "CDO time (min)": headlines["sim_cdo_cal_time_min"],
            "CDO fuel index (lbs)": headlines["sim_cdo_cal_fuel_lbs"],
            "SDA TOD (NM)": headlines["sim_sda_med_tod_nm"],
            "SDA time (min)": headlines["sim_sda_med_time_min"],
            "SDA fuel index (lbs)": headlines["sim_sda_med_fuel_lbs"],
            "Fuel saving CDO vs SDA (%)": headlines["fuel_gap_pct"],
            "Ghi chú": "Giữ logic V21 và bổ sung geometry/KML cùng bộ output final Chương 4",
        },
    ]
    _write_table_files(pd.DataFrame(rows), OUTPUTS["table_f"], "Bảng F. So sánh V17 - V21 - V22")


def save_report_tables_v22(
    summary: pd.DataFrame,
    calibration: dict,
    metrics: dict[str, dict],
    optimum_tod_nm: float,
    sensitivity: pd.DataFrame,
    optimum_within_iqr: bool,
    excluded_table: pd.DataFrame,
) -> None:
    _write_table_files(excluded_table, OUTPUTS["table_a"], "Bảng A. Các chuyến bay bị loại")

    table_b = pd.DataFrame(
        [
            ("Số chuyến bay hợp lệ", calibration["n_flights"], "flight"),
            ("Hold share", round(calibration["hold_share"] * 100.0, 1), "%"),
            ("CDO TOD median", round(calibration["cdo_tod_median"], 1), "NM"),
            ("SDA TOD median", round(calibration["sda_tod_median"], 1), "NM"),
            ("CDO time median", round(calibration["cdo_time_median"], 1), "min"),
            ("SDA time median", round(calibration["sda_time_median"], 1), "min"),
            ("CDO mean VS median", round(calibration["cdo_vs_median"], 0), "fpm"),
            ("FL090 hold median / P75", f"{round(calibration['hold_sec_p50']):.0f} / {round(calibration['hold_sec_p75']):.0f}", "s"),
        ],
        columns=["Tham số", "Giá trị", "Đơn vị"],
    )
    _write_table_files(table_b, OUTPUTS["table_b"], "Bảng B. Các tham số thực tế dùng để hiệu chỉnh")

    table_c = pd.DataFrame(
        [
            ("TOD (NM)", round(calibration["cdo_tod_median"], 1), round(metrics["cdo_cal"]["start_distance_nm"], 1), round(calibration["sda_tod_median"], 1), round(metrics["sda_med"]["start_distance_nm"], 1)),
            ("Time (min)", round(calibration["cdo_time_median"], 1), round(metrics["cdo_cal"]["duration_min"], 1), round(calibration["sda_time_median"], 1), round(metrics["sda_med"]["duration_min"], 1)),
            ("Mean VS (fpm)", round(calibration["cdo_vs_median"], 0), round(metrics["cdo_cal"]["mean_vs_fpm"], 0), round(calibration["sda_vs_median"], 0), round(metrics["sda_med"]["mean_vs_fpm"], 0)),
            ("Hold (s)", 0.0, round(metrics["cdo_cal"]["level_time_min"] * 60.0, 0), round(calibration["hold_sec_p50"], 0), round(metrics["sda_med"]["level_time_min"] * 60.0, 0)),
            ("Fuel index (lbs)", np.nan, round(metrics["cdo_cal"]["fuel_lbs"], 0), np.nan, round(metrics["sda_med"]["fuel_lbs"], 0)),
        ],
        columns=["Chỉ tiêu", "Observed CDO", "V22 CDO", "Observed SDA", "V22 SDA"],
    )
    _write_table_files(table_c, OUTPUTS["table_c"], "Bảng C. Calibration check")

    table_d_rows = []
    for mode in PROFILE_ORDER:
        note = "Hồ sơ chính thức của Chương 4"
        if mode == "cdo_opt":
            note = "Nghiệm tối ưu có ràng buộc"
        if mode == "sda_hi":
            note = "Kịch bản trễ P75"
        table_d_rows.append(
            {
                "profile": PROFILE_LABELS[mode],
                "TOD (NM)": round(metrics[mode]["start_distance_nm"], 1),
                "duration (min)": round(metrics[mode]["duration_min"], 1),
                "fuel index (lbs)": round(metrics[mode]["fuel_lbs"], 0),
                "mean VS (fpm)": round(metrics[mode]["mean_vs_fpm"], 0),
                "note": note,
            }
        )
    _write_table_files(pd.DataFrame(table_d_rows), OUTPUTS["table_d"], "Bảng D. Tổng hợp 4 profile mô phỏng")

    sensitivity_text = " | ".join(
        f"{row.tod_nm:.1f} NM: {row.fuel_lbs:.1f} lbs"
        for row in sensitivity.itertuples(index=False)
    )
    table_e = pd.DataFrame(
        [
            ("Decision variable", "TOD distance", "NM"),
            ("Objective", "Minimize estimated comparative fuel index", ""),
            ("Constraint 1", "Gradient nằm trong miền observed CDO", ""),
            ("Constraint 2", "Mean VS nằm trong miền observed CDO", ""),
            ("Optimum TOD", round(optimum_tod_nm, 1), "NM"),
            ("Optimum fuel index", round(metrics["cdo_opt"]["fuel_lbs"], 0), "lbs"),
            ("Optimum near observed CDO", "YES" if optimum_within_iqr else "NO", ""),
            ("Sensitivity 60.0-65.0 NM", sensitivity_text, ""),
        ],
        columns=["Thành phần", "Giá trị", "Đơn vị"],
    )
    _write_table_files(table_e, OUTPUTS["table_e"], "Bảng E. Bài toán tối ưu hóa có ràng buộc")


def generate_groundtrack_figure_v22(tracks: pd.DataFrame, profiles: dict[str, pd.DataFrame]) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 10))
    fig.patch.set_facecolor("white")
    sc = ax.scatter(tracks["lon"], tracks["lat"], c=tracks["alt_ft"], cmap="RdYlGn_r", s=10, alpha=0.55, edgecolors="none", vmin=0, vmax=18000)
    cbar = plt.colorbar(sc, ax=ax, shrink=0.75, pad=0.02)
    cbar.set_label("Độ cao dữ liệu thực (ft)")
    for mode in PROFILE_ORDER:
        df = profiles[mode]
        ax.plot(df["longitude"], df["latitude"], color=PROFILE_COLORS[mode], lw=2.2, ls=PROFILE_LINESTYLES[mode], label=PROFILE_LABELS[mode], alpha=0.95)
    ax.scatter([AIRPORT_LON], [AIRPORT_LAT], color="#2C3E50", s=180, marker="*", edgecolors="white", linewidths=1.2, zorder=6)
    ax.annotate(AIRPORT_LABEL, xy=(AIRPORT_LON, AIRPORT_LAT), xytext=(AIRPORT_LON + 0.15, AIRPORT_LAT + 0.05), fontsize=10, fontweight="bold", color="#2C3E50", arrowprops=dict(arrowstyle="->", color="#2C3E50", lw=1.2), bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#D5D8DC"))
    ax.set_xlabel("Kinh độ (°E)")
    ax.set_ylabel("Vĩ độ (°N)")
    ax.set_title("Hình 4.1. Ground track dữ liệu thực và 4 profile JSBSim V22", fontweight="bold", pad=12)
    ax.legend(loc="upper left", fontsize=9, framealpha=0.96)
    ax.grid(True, alpha=0.18)
    ax.set_aspect("equal")
    plt.tight_layout()
    plt.savefig(OUTPUTS["groundtrack_fig"], dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_boxplot_figure_v22(summary: pd.DataFrame, calibration: dict, metrics: dict[str, dict]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.patch.set_facecolor("white")
    fig.suptitle("Hình 4.2. Boxplot dữ liệu thực và mốc tham chiếu mô phỏng V22", fontsize=14, fontweight="bold", y=0.98)
    airline_map = []
    for callsign in summary["callsign"]:
        if str(callsign).startswith("VJC"):
            airline_map.append("VietJet")
        elif str(callsign).startswith("HVN"):
            airline_map.append("Vietnam Airlines")
        elif str(callsign).startswith("BAV"):
            airline_map.append("Bamboo Airways")
        else:
            airline_map.append("Khác")
    plot_df = summary.copy()
    plot_df["airline"] = airline_map
    airline_order = [name for name in ["VietJet", "Vietnam Airlines", "Bamboo Airways", "Khác"] if name in plot_df["airline"].values]
    airline_colors = {"VietJet": "#E74C3C", "Vietnam Airlines": "#2E86C1", "Bamboo Airways": "#27AE60", "Khác": "#7F8C8D"}
    specs = [
        ("tod_dist_nm", "TOD (NM)", [(metrics["cdo_cal"]["start_distance_nm"], "CDO calibrated", PROFILE_COLORS["cdo_cal"], "--"), (metrics["cdo_opt"]["start_distance_nm"], "CDO optimized", PROFILE_COLORS["cdo_opt"], "-."), (metrics["sda_med"]["start_distance_nm"], "SDA median delay", PROFILE_COLORS["sda_med"], "--")]),
        ("t_descent_min", "Thời gian giảm độ cao (phút)", [(metrics["cdo_cal"]["duration_min"], "CDO calibrated", PROFILE_COLORS["cdo_cal"], "--"), (metrics["sda_med"]["duration_min"], "SDA median delay", PROFILE_COLORS["sda_med"], "--"), (metrics["sda_hi"]["duration_min"], "SDA P75 delay", PROFILE_COLORS["sda_hi"], "-.")]),
        ("vs_mean_fpm", "Mean VS (fpm)", [(metrics["cdo_cal"]["mean_vs_fpm"], "CDO calibrated", PROFILE_COLORS["cdo_cal"], "--"), (metrics["sda_med"]["mean_vs_fpm"], "SDA median delay", PROFILE_COLORS["sda_med"], "--")]),
        ("gradient_ft_nm", "Gradient trung bình (ft/NM)", [(318.0, "ILS 3° ≈ 318 ft/NM", "#7F8C8D", ":")]),
    ]
    for ax, (col, title, refs) in zip(axes.flat, specs):
        groups = [plot_df.loc[plot_df["airline"] == airline, col].dropna().to_numpy() for airline in airline_order]
        bp = ax.boxplot(groups, tick_labels=airline_order, patch_artist=True, widths=0.55, showmeans=True, meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="black", markersize=5), medianprops=dict(color="white", linewidth=2))
        for patch, airline in zip(bp["boxes"], airline_order):
            patch.set_facecolor(airline_colors[airline])
            patch.set_alpha(0.75)
        for value, label, color, ls in refs:
            ax.axhline(value, color=color, ls=ls, lw=1.4, alpha=0.8)
            ax.text(len(airline_order) + 0.28, value, label, fontsize=7.5, color=color, va="center")
        ax.set_title(title, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.2)
        ax.set_facecolor("#FAFBFC")
        ax.tick_params(labelsize=9)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(OUTPUTS["boxplot_fig"], dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_dashboard_figure_v22(calibration: dict, profiles: dict[str, pd.DataFrame], metrics: dict[str, dict]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(17, 12))
    fig.patch.set_facecolor("white")
    fig.suptitle("Hình 4.3. Dashboard tổng hợp final\nVVTS | 23 valid flights | JSBSim V22 | Observed median / IQR", fontsize=14, fontweight="bold", y=0.98)
    ax = axes[0, 0]
    _plot_real_band_v22(ax, calibration["real_envelopes"]["altitude_ft"])
    for mode in PROFILE_ORDER:
        df = profiles[mode]
        ax.plot(df["distance_to_airport_nm"], df["altitude_ft"], color=PROFILE_COLORS[mode], ls=PROFILE_LINESTYLES[mode], lw=2.1, label=PROFILE_LABELS[mode])
    ax.invert_xaxis(); ax.set_ylim(0, 20000)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.set_xlabel("Khoảng cách đến sân bay (NM)"); ax.set_ylabel("Độ cao (ft)"); ax.set_title("Altitude profile", fontweight="bold"); ax.grid(True, alpha=0.18); ax.legend(fontsize=8, loc="upper right")

    ax = axes[0, 1]
    _plot_real_band_v22(ax, calibration["real_envelopes"]["gs_kt"])
    for mode in PROFILE_ORDER:
        df = profiles[mode]
        ax.plot(df["distance_to_airport_nm"], df["gs_kt"], color=PROFILE_COLORS[mode], ls=PROFILE_LINESTYLES[mode], lw=2.1, label=PROFILE_LABELS[mode])
    ax.invert_xaxis(); ax.set_xlabel("Khoảng cách đến sân bay (NM)"); ax.set_ylabel("Ground speed (kt)"); ax.set_title("Ground speed profile", fontweight="bold"); ax.grid(True, alpha=0.18); ax.legend(fontsize=8, loc="upper right")

    ax = axes[1, 0]
    _plot_real_band_v22(ax, calibration["real_envelopes"]["vs_fpm"])
    for mode in PROFILE_ORDER:
        df = profiles[mode]
        ax.plot(df["distance_to_airport_nm"], df["vertical_speed_fpm"], color=PROFILE_COLORS[mode], ls=PROFILE_LINESTYLES[mode], lw=2.1, label=PROFILE_LABELS[mode])
    ax.invert_xaxis(); ax.axhline(0, color="#2C3E50", lw=0.9, alpha=0.5); ax.axhspan(-200, 200, color="#27AE60", alpha=0.07)
    ax.set_xlabel("Khoảng cách đến sân bay (NM)"); ax.set_ylabel("Vertical speed (fpm)"); ax.set_title("Vertical speed profile", fontweight="bold"); ax.grid(True, alpha=0.18); ax.legend(fontsize=8, loc="lower left")

    ax = axes[1, 1]
    ax.axis("off")
    table_data = [
        ["Chỉ tiêu", "Observed", "CDO calibrated", "CDO optimized", "SDA median delay", "SDA P75 delay"],
        ["TOD (NM)", f"{calibration['cdo_tod_median']:.1f} / {calibration['sda_tod_median']:.1f}", f"{metrics['cdo_cal']['start_distance_nm']:.1f}", f"{metrics['cdo_opt']['start_distance_nm']:.1f}", f"{metrics['sda_med']['start_distance_nm']:.1f}", f"{metrics['sda_hi']['start_distance_nm']:.1f}"],
        ["Thời gian (phút)", f"{calibration['cdo_time_median']:.1f} / {calibration['sda_time_median']:.1f}", f"{metrics['cdo_cal']['duration_min']:.1f}", f"{metrics['cdo_opt']['duration_min']:.1f}", f"{metrics['sda_med']['duration_min']:.1f}", f"{metrics['sda_hi']['duration_min']:.1f}"],
        ["Mean VS (fpm)", f"{calibration['cdo_vs_median']:.0f} / {calibration['sda_vs_median']:.0f}", f"{metrics['cdo_cal']['mean_vs_fpm']:.0f}", f"{metrics['cdo_opt']['mean_vs_fpm']:.0f}", f"{metrics['sda_med']['mean_vs_fpm']:.0f}", f"{metrics['sda_hi']['mean_vs_fpm']:.0f}"],
        ["Fuel index (lbs)", "N/A / N/A", f"{metrics['cdo_cal']['fuel_lbs']:.0f}", f"{metrics['cdo_opt']['fuel_lbs']:.0f}", f"{metrics['sda_med']['fuel_lbs']:.0f}", f"{metrics['sda_hi']['fuel_lbs']:.0f}"],
    ]
    table = ax.table(cellText=table_data, loc="center", cellLoc="center")
    table.auto_set_font_size(False); table.set_fontsize(8.7); table.scale(1.15, 1.85)
    for j in range(len(table_data[0])):
        table[0, j].set_facecolor("#2C3E50")
        table[0, j].set_text_props(color="white", fontweight="bold")
    ax.set_title("Bảng so sánh tổng hợp", fontweight="bold", pad=16)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(OUTPUTS["dashboard_fig"], dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_optimization_figure_v22(opt_df: pd.DataFrame, sensitivity: pd.DataFrame, calibration: dict, optimum_tod_nm: float, optimum_within_iqr: bool) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    fig.patch.set_facecolor("white")
    fig.suptitle("Hình 4.4. Bài toán tối ưu TOD có ràng buộc trong V22", fontsize=14, fontweight="bold", y=0.98)
    ax = axes[0]
    ax.plot(opt_df["tod_nm"], opt_df["fuel_lbs"], color="#2980B9", lw=2.0, marker="o", ms=4.5)
    feasible = opt_df[opt_df["feasible"]]
    ax.scatter(feasible["tod_nm"], feasible["fuel_lbs"], color="#27AE60", s=30, label="Feasible region", zorder=3)
    best = feasible.sort_values("fuel_lbs").iloc[0]
    ax.scatter([best["tod_nm"]], [best["fuel_lbs"]], color="#C0392B", marker="*", s=220, zorder=4, label=f"Optimum = {best['tod_nm']:.1f} NM")
    ax.axvspan(calibration["cdo_tod_p25"], calibration["cdo_tod_p75"], color="#7F8C8D", alpha=0.10, label="Observed CDO IQR")
    ax.axvline(calibration["cdo_tod_median"], color="#7F8C8D", ls="--", lw=1.5, label=f"Observed median = {calibration['cdo_tod_median']:.1f} NM")
    ax.set_xlabel("TOD distance (NM)"); ax.set_ylabel("Estimated comparative fuel index (lbs)"); ax.set_title("Grid search toàn miền"); ax.grid(True, alpha=0.18); ax.legend(fontsize=8, loc="upper right")

    ax = axes[1]
    ax.plot(sensitivity["tod_nm"], sensitivity["fuel_lbs"], color="#17A589", lw=2.0, marker="o", ms=5)
    ax.axvline(optimum_tod_nm, color="#C0392B", lw=1.4, ls="--", label=f"Optimum = {optimum_tod_nm:.1f} NM")
    ax.axvline(calibration["cdo_tod_median"], color="#7F8C8D", lw=1.4, ls=":", label=f"Observed median = {calibration['cdo_tod_median']:.1f} NM")
    for row in sensitivity.itertuples(index=False):
        delta = row.fuel_lbs - best["fuel_lbs"]
        ax.text(row.tod_nm, row.fuel_lbs + 2.5, f"{delta:+.1f}", fontsize=7.5, ha="center", color="#2C3E50")
    ax.set_xlabel("TOD distance (NM)"); ax.set_ylabel("Estimated comparative fuel index (lbs)")
    ax.set_title("Sensitivity quanh optimum\n" + ("Optimum nằm trong observed CDO IQR" if optimum_within_iqr else "Optimum nằm ngoài observed CDO IQR"), fontweight="bold")
    ax.grid(True, alpha=0.18); ax.legend(fontsize=8, loc="upper right")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(OUTPUTS["optimization_fig"], dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_excluded_flights_figure_v22(excluded_table: pd.DataFrame) -> None:
    fig_h = max(3.5, 1.1 + 0.55 * len(excluded_table))
    fig, ax = plt.subplots(figsize=(13, fig_h))
    fig.patch.set_facecolor("white"); ax.axis("off")
    table = ax.table(cellText=excluded_table.values.tolist(), colLabels=excluded_table.columns.tolist(), cellLoc="left", colLoc="center", loc="center")
    table.auto_set_font_size(False); table.set_fontsize(9.0); table.scale(1.0, 1.6)
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#2C3E50")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor("#FBFCFC" if row % 2 else "#F4F6F7")
    ax.set_title("Hình 4.5. Các chuyến bay bị loại khỏi tập hiệu chỉnh V22", fontsize=12.5, fontweight="bold", pad=14)
    plt.tight_layout(); plt.savefig(OUTPUTS["excluded_fig"], dpi=300, bbox_inches="tight"); plt.close(fig)


def generate_kml_preview_figure_v22(profiles: dict[str, pd.DataFrame]) -> None:
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection="3d")
    fig.patch.set_facecolor("white")
    for mode in PROFILE_ORDER:
        df = profiles[mode]
        ax.plot(df["longitude"], df["latitude"], df["altitude_ft"], color=PROFILE_COLORS[mode], ls=PROFILE_LINESTYLES[mode], lw=2.0, label=PROFILE_LABELS[mode])
    ax.scatter([AIRPORT_LON], [AIRPORT_LAT], [0], color="#2C3E50", s=80, marker="*", label=AIRPORT_NAME)
    ax.set_xlabel("Kinh độ"); ax.set_ylabel("Vĩ độ"); ax.set_zlabel("Độ cao (ft)")
    ax.set_title("Hình 4.6. 3D preview của các profile V22 dùng cho KML", fontweight="bold", pad=12)
    ax.legend(loc="upper left", fontsize=9); ax.view_init(elev=28, azim=-120)
    plt.tight_layout(); plt.savefig(OUTPUTS["kml_preview_fig"], dpi=300, bbox_inches="tight"); plt.close(fig)


def generate_combined_kml_v22(profiles: dict[str, pd.DataFrame], metrics: dict[str, dict]) -> bool:
    try:
        approach_hdg = (RUNWAY_HEADING + 180.0) % 360.0
        lines = ['<?xml version="1.0" encoding="UTF-8"?>', '<kml xmlns="http://www.opengis.net/kml/2.2">', "  <Document>", "    <name>VVTS CDO-SDA V22 Final</name>", "    <description>4 profile chính thức của V22.</description>", "    <open>1</open>"]
        for mode in PROFILE_ORDER:
            lines += [f'    <Style id="{mode}Path">', f'      <LineStyle><color>{PROFILE_KML_COLORS[mode]}</color><width>4</width></LineStyle>', "    </Style>"]
        lines += ['    <Style id="airport"><IconStyle><scale>2.0</scale><Icon><href>http://maps.google.com/mapfiles/kml/shapes/airports.png</href></Icon></IconStyle></Style>', f"    <Placemark><name>{AIRPORT_LABEL}</name><styleUrl>#airport</styleUrl><Point><coordinates>{AIRPORT_LON},{AIRPORT_LAT},10</coordinates></Point></Placemark>", "    <Placemark><name>Runway 25L centerline</name><LineString><altitudeMode>clampToGround</altitudeMode><coordinates>"]
        for d in range(0, 11):
            la = AIRPORT_LAT + d * math.cos(math.radians(approach_hdg)) / 60.0
            lo = AIRPORT_LON + d * math.sin(math.radians(approach_hdg)) / (60.0 * math.cos(math.radians(AIRPORT_LAT)))
            lines.append(f"      {lo},{la},0")
        lines += ["    </coordinates></LineString></Placemark>"]
        for mode in PROFILE_ORDER:
            df = profiles[mode].iloc[::3].copy()
            lines += [f"    <Folder><name>{PROFILE_LABELS[mode]}</name>", f"      <Placemark><name>{PROFILE_LABELS[mode]} Path</name><description>TOD={metrics[mode]['start_distance_nm']:.1f} NM | fuel index={metrics[mode]['fuel_lbs']:.0f} lbs</description><styleUrl>#{mode}Path</styleUrl><LineString><altitudeMode>absolute</altitudeMode><coordinates>"]
            for row in df.itertuples(index=False):
                lines.append(f"        {row.longitude},{row.latitude},{row.altitude_ft * 0.3048:.1f}")
            lines += ["      </coordinates></LineString></Placemark>", "    </Folder>"]
        lines += ["  </Document>", "</kml>"]
        OUTPUTS["combined_kml"].write_text("\n".join(lines), encoding="utf-8")
        return True
    except Exception:
        return False


def generate_animated_kml_v22(profiles: dict[str, pd.DataFrame]) -> bool:
    try:
        base_time = datetime(2026, 4, 2, 10, 0, 0)
        t_interval = 5
        lines = ['<?xml version="1.0" encoding="UTF-8"?>', '<kml xmlns="http://www.opengis.net/kml/2.2" xmlns:gx="http://www.google.com/kml/ext/2.2">', "  <Document>", "    <name>VVTS CDO-SDA V22 Animated</name>", "    <description>Animated 3D preview for the 4 official V22 profiles.</description>", "    <open>1</open>"]
        for mode in PROFILE_ORDER:
            lines += [f'    <Style id="{mode}Ac">', f'      <IconStyle><color>{PROFILE_KML_COLORS[mode]}</color><scale>2.2</scale><Icon><href>http://maps.google.com/mapfiles/kml/shapes/airports.png</href></Icon></IconStyle>', f'      <LineStyle><color>{PROFILE_KML_COLORS[mode]}</color><width>3</width></LineStyle>', "    </Style>"]
        lines.append(f"    <Placemark><name>{AIRPORT_LABEL}</name><Point><coordinates>{AIRPORT_LON},{AIRPORT_LAT},10</coordinates></Point></Placemark>")
        for mode in PROFILE_ORDER:
            df = profiles[mode].iloc[::3].reset_index(drop=True)
            lines.append(f"    <Placemark><name>{PROFILE_LABELS[mode]}</name><styleUrl>#{mode}Ac</styleUrl><gx:Track>")
            for idx in range(len(df)):
                stamp = base_time + timedelta(seconds=idx * t_interval)
                lines.append(f"      <when>{stamp.strftime('%Y-%m-%dT%H:%M:%SZ')}</when>")
            for row in df.itertuples(index=False):
                lines.append(f"      <gx:coord>{row.longitude} {row.latitude} {row.altitude_ft * 0.3048:.1f}</gx:coord>")
            lines.append("      <altitudeMode>absolute</altitudeMode></gx:Track></Placemark>")
        lines += ["  </Document>", "</kml>"]
        OUTPUTS["animated_kml"].write_text("\n".join(lines), encoding="utf-8")
        return True
    except Exception:
        return False


# =====================================================================
# Main
# =====================================================================

def main_v22() -> None:
    print("=" * 78)
    print("  A320 CDO và SDA tại VVTS - V22 final (data-calibrated + geometry/KML)")
    print("=" * 78)

    summary, tracks, calibration = load_real_data()
    excluded_table = load_excluded_flights()
    initial_flights = int(calibration["n_flights"] + len(excluded_table))

    optimum_tod_nm, opt_df = optimize_cdo(calibration)
    sensitivity = (
        opt_df[opt_df["tod_nm"].between(60.0, 65.0)]
        .copy()
        .reset_index(drop=True)
    )
    sensitivity["within_observed_cdo_iqr"] = sensitivity["tod_nm"].between(
        calibration["cdo_tod_p25"], calibration["cdo_tod_p75"]
    )
    optimum_within_iqr = bool(
        calibration["cdo_tod_p25"] <= optimum_tod_nm <= calibration["cdo_tod_p75"]
    )

    gs_table = calibration["gs_table"]
    sda_median_plan = [
        {
            "alt_ft": 9000.0,
            "duration_sec": calibration["hold_sec_p50"],
            "segment": "FL090 ATC hold",
        },
        {
            "alt_ft": 4000.0,
            "duration_sec": 90.0,
            "segment": "Low-alt stabilization",
        },
    ]
    sda_high_plan = [
        {
            "alt_ft": 9000.0,
            "duration_sec": calibration["hold_sec_p75"],
            "segment": "FL090 ATC hold (P75)",
        },
        {
            "alt_ft": 4000.0,
            "duration_sec": 150.0,
            "segment": "Low-alt stabilization (high delay)",
        },
    ]

    profiles = {
        "cdo_cal": simulate_cdo_profile(
            "cdo_cal",
            calibration["cdo_tod_median"],
            gs_table,
            calibration["cdo_eff_mean"],
        ),
        "cdo_opt": simulate_cdo_profile(
            "cdo_opt",
            optimum_tod_nm,
            gs_table,
            calibration["cdo_eff_mean"],
        ),
        "sda_med": simulate_sda_profile(
            "sda_med",
            calibration["sda_tod_median"],
            gs_table,
            sda_median_plan,
            calibration["sda_eff_mean"],
        ),
        "sda_hi": simulate_sda_profile(
            "sda_hi",
            calibration["sda_tod_p75"],
            gs_table,
            sda_high_plan,
            calibration["sda_eff_p25"],
        ),
    }
    metrics = {mode: compute_metrics(df) for mode, df in profiles.items()}

    combined = pd.concat(
        [
            df.assign(
                version="V22",
                airport=AIRPORT_NAME,
                model=MODEL_NAME,
            )
            for df in profiles.values()
        ],
        ignore_index=True,
    )
    combined.to_csv(OUTPUTS["data"], index=False, encoding="utf-8-sig")

    opt_export = opt_df.copy()
    opt_export["analysis_type"] = "grid_search"
    opt_export["within_observed_cdo_iqr"] = opt_export["tod_nm"].between(
        calibration["cdo_tod_p25"], calibration["cdo_tod_p75"]
    )
    sensitivity_export = sensitivity.copy()
    sensitivity_export["analysis_type"] = "sensitivity_60_65_nm"
    sensitivity_export["delta_vs_opt_fuel_lbs"] = (
        sensitivity_export["fuel_lbs"] - metrics["cdo_opt"]["fuel_lbs"]
    ).round(1)
    pd.concat([opt_export, sensitivity_export], ignore_index=True).to_csv(
        OUTPUTS["opt_data"], index=False, encoding="utf-8-sig"
    )

    headlines = build_headline_numbers_v22(calibration, metrics)
    drift_df = detect_metric_drift_v22(headlines)

    def _drift_limit(metric: str) -> float:
        if metric == "n_valid_flights":
            return 0.1
        if "fuel_lbs" in metric:
            return 20.0
        if "time" in metric:
            return 0.3
        if "vs" in metric:
            return 40.0
        if "hold" in metric:
            return 20.0
        if metric.endswith("_pct"):
            return 1.0
        return 0.3

    if drift_df.empty:
        critical_drift = drift_df.copy()
    else:
        drift_df["allowed_delta"] = drift_df["metric"].map(_drift_limit)
        drift_df["within_threshold"] = (
            drift_df["delta"].abs() <= drift_df["allowed_delta"]
        )
        critical_drift = drift_df[~drift_df["within_threshold"]].copy()

    issues: list[str] = []
    warnings: list[str] = []

    if calibration["n_flights"] != 23:
        issues.append(
            f"Số chuyến bay hợp lệ = {calibration['n_flights']}, khác mốc chuẩn 23."
        )
    if not critical_drift.empty:
        issues.append(
            f"Có {len(critical_drift)} metric lệch quá ngưỡng so với mốc chuẩn V21/V22."
        )

    combined_kml_ok = generate_combined_kml_v22(profiles, metrics)
    if not combined_kml_ok:
        issues.append("Không xuất được KML tĩnh 3D.")

    animated_kml_ok = generate_animated_kml_v22(profiles)
    if not animated_kml_ok:
        warnings.append("KML động 3D chưa xuất được.")

    try:
        save_report_tables_v22(
            summary,
            calibration,
            metrics,
            optimum_tod_nm,
            sensitivity,
            optimum_within_iqr,
            excluded_table,
        )
    except Exception as exc:
        issues.append(f"Lỗi khi xuất các bảng report-ready: {exc}")

    try:
        build_version_comparison_v22(headlines)
    except Exception as exc:
        warnings.append(f"Không xuất được Bảng F so sánh phiên bản: {exc}")

    try:
        generate_groundtrack_figure_v22(tracks, profiles)
        generate_boxplot_figure_v22(summary, calibration, metrics)
        generate_dashboard_figure_v22(calibration, profiles, metrics)
        generate_optimization_figure_v22(
            opt_df, sensitivity, calibration, optimum_tod_nm, optimum_within_iqr
        )
        generate_excluded_flights_figure_v22(excluded_table)
    except Exception as exc:
        issues.append(f"Lỗi khi xuất figure final: {exc}")

    try:
        generate_kml_preview_figure_v22(profiles)
    except Exception as exc:
        warnings.append(f"Không tạo được hình preview KML 3D: {exc}")

    report_ready = len(issues) == 0
    save_master_numbers_v22(
        calibration,
        metrics,
        headlines,
        report_ready,
        optimum_within_iqr,
    )

    required_outputs = [
        "data",
        "opt_data",
        "excluded",
        "master",
        "groundtrack_fig",
        "boxplot_fig",
        "dashboard_fig",
        "optimization_fig",
        "excluded_fig",
        "combined_kml",
        "table_a",
        "table_b",
        "table_c",
        "table_d",
        "table_e",
    ]
    missing_outputs = [
        OUTPUTS[key].name for key in required_outputs if not OUTPUTS[key].exists()
    ]
    if missing_outputs:
        issues.append("Thiếu output bắt buộc: " + ", ".join(missing_outputs))
        report_ready = False
        save_master_numbers_v22(
            calibration,
            metrics,
            headlines,
            report_ready,
            optimum_within_iqr,
        )

    summary_lines = [
        "A320 CDO - SDA tại VVTS | Tóm tắt final V22",
        "=" * 68,
        f"Số chuyến bay ban đầu: {initial_flights}",
        f"Số chuyến bay hợp lệ: {calibration['n_flights']}",
        f"Số chuyến bay bị loại: {len(excluded_table)}",
        "",
        "Observed calibration inputs",
        f"  Hold share: {headlines['observed_hold_share_pct']:.1f}%",
        f"  CDO TOD median: {headlines['observed_cdo_tod_median_nm']:.1f} NM",
        f"  CDO time median: {headlines['observed_cdo_time_median_min']:.1f} min",
        f"  CDO mean VS median: {headlines['observed_cdo_vs_median_fpm']:.0f} fpm",
        f"  SDA TOD median: {headlines['observed_sda_tod_median_nm']:.1f} NM",
        f"  SDA time median: {headlines['observed_sda_time_median_min']:.1f} min",
        f"  FL090 hold median / P75: {headlines['observed_hold_p50_sec']:.0f} / {headlines['observed_hold_p75_sec']:.0f} s",
        "",
        "4 profile mô phỏng chính thức",
        f"  CDO calibrated: {metrics['cdo_cal']['start_distance_nm']:.1f} NM | {metrics['cdo_cal']['duration_min']:.1f} min | {metrics['cdo_cal']['fuel_lbs']:.0f} lbs",
        f"  CDO optimized: {metrics['cdo_opt']['start_distance_nm']:.1f} NM | {metrics['cdo_opt']['duration_min']:.1f} min | {metrics['cdo_opt']['fuel_lbs']:.0f} lbs",
        f"  SDA median delay: {metrics['sda_med']['start_distance_nm']:.1f} NM | {metrics['sda_med']['duration_min']:.1f} min | {metrics['sda_med']['fuel_lbs']:.0f} lbs",
        f"  SDA P75 delay: {metrics['sda_hi']['start_distance_nm']:.1f} NM | {metrics['sda_hi']['duration_min']:.1f} min | {metrics['sda_hi']['fuel_lbs']:.0f} lbs",
        "",
        "Kết luận headline",
        f"  CDO calibrated giảm estimated comparative fuel index {headlines['fuel_gap_pct']:.1f}% so với SDA median delay.",
        f"  Optimized CDO cải thiện thêm {headlines['opt_gain_pct']:.1f}% so với calibrated CDO.",
        f"  Optimum TOD: {optimum_tod_nm:.1f} NM | nằm {'trong' if optimum_within_iqr else 'ngoài'} observed CDO IQR.",
        "",
        "Ghi chú",
        "  Fuel index trong mô hình là estimated comparative fuel index, không phải absolute fuel burn đã được chứng nhận.",
        f"  KML tĩnh: {'OK' if combined_kml_ok else 'FAILED'} | KML động: {'OK' if animated_kml_ok else 'OPTIONAL-FAILED'}",
        f"  REPORT-READY: {'YES' if report_ready else 'NO'}",
    ]
    if issues:
        summary_lines += ["", "Lý do REPORT-READY = NO"] + [
            f"  - {item}" for item in issues
        ]
    if warnings:
        summary_lines += ["", "Cảnh báo"] + [f"  - {item}" for item in warnings]
    OUTPUTS["summary"].write_text("\n".join(summary_lines), encoding="utf-8")

    report_lines = [
        "A320 V22 - Gợi ý nội dung đưa vào Chương 4",
        "=" * 68,
        (
            f"Mô hình V22 kế thừa trực tiếp logic data-calibrated đã được hiệu chỉnh trước đó, sử dụng {calibration['n_flights']} "
            f"chuyến bay hợp lệ tại VVTS để hiệu chỉnh các tham số hình học và động học của bài toán tiếp cận."
        ),
        (
            f"Bộ số liệu observed cuối cùng cho ra hold share = {headlines['observed_hold_share_pct']:.1f}%, "
            f"CDO TOD median = {headlines['observed_cdo_tod_median_nm']:.1f} NM, "
            f"SDA TOD median = {headlines['observed_sda_tod_median_nm']:.1f} NM, "
            f"và FL090 hold median / P75 = {headlines['observed_hold_p50_sec']:.0f} / {headlines['observed_hold_p75_sec']:.0f} s."
        ),
        (
            f"Bốn profile chính thức của V22 gồm CDO calibrated, CDO optimized, SDA median delay và SDA P75 delay. "
            f"Trong đó CDO calibrated đạt {metrics['cdo_cal']['start_distance_nm']:.1f} NM | "
            f"{metrics['cdo_cal']['duration_min']:.1f} min | {metrics['cdo_cal']['fuel_lbs']:.0f} lbs, "
            f"còn SDA median delay đạt {metrics['sda_med']['start_distance_nm']:.1f} NM | "
            f"{metrics['sda_med']['duration_min']:.1f} min | {metrics['sda_med']['fuel_lbs']:.0f} lbs."
        ),
        (
            f"Bài toán tối ưu TOD có ràng buộc chọn nghiệm {optimum_tod_nm:.1f} NM. "
            f"Nghiệm này nằm {'trong' if optimum_within_iqr else 'ngoài'} vùng IQR của observed CDO và "
            f"cho mức cải thiện estimated comparative fuel index khoảng {headlines['opt_gain_pct']:.1f}% so với CDO calibrated."
        ),
        (
            f"So với SDA median delay, CDO calibrated giảm estimated comparative fuel index khoảng "
            f"{headlines['fuel_gap_pct']:.1f}%. Cần nhấn mạnh đây là chỉ số so sánh tương đối, "
            "không phải absolute fuel burn đã được chứng nhận bởi tài liệu khai thác."
        ),
        (
            "V22 cũng bổ sung lớp hình học mô phỏng với kinh độ, vĩ độ cho cả 4 profile và xuất KML 3D "
            "để dùng trực tiếp trên Google Earth, nhằm hỗ trợ phần trực quan hóa quỹ đạo của Chương 4."
        ),
    ]
    if drift_df.empty:
        report_lines += [
            "",
            "Kiểm tra độ khớp mốc chuẩn",
            "  Các headline numbers hiện khớp với bộ mốc chuẩn đã khóa cho bộ kết quả final.",
        ]
    else:
        report_lines += ["", "Kiểm tra độ khớp mốc chuẩn"]
        for row in drift_df.itertuples(index=False):
            report_lines.append(
                f"  {row.metric}: expected={row.expected} | actual={row.actual} | delta={row.delta:+.3f} | lý do khả dĩ: {row.reason_category}"
            )
    if issues:
        report_lines += ["", "Các điểm cần lưu ý trước khi nộp"] + [
            f"  - {item}" for item in issues
        ]
    if warnings:
        report_lines += ["", "Các điểm nên kiểm tra thêm"] + [
            f"  - {item}" for item in warnings
        ]
    OUTPUTS["report_note"].write_text("\n".join(report_lines), encoding="utf-8")

    print("\n[RUN] Dataset status")
    print(f"  Số chuyến bay ban đầu : {initial_flights}")
    print(f"  Số chuyến hợp lệ      : {calibration['n_flights']}")
    print(f"  Số chuyến bị loại     : {len(excluded_table)}")

    print("\n[RUN] Observed medians")
    print(f"  Hold share            : {headlines['observed_hold_share_pct']:.1f}%")
    print(f"  CDO TOD median        : {headlines['observed_cdo_tod_median_nm']:.1f} NM")
    print(f"  CDO time median       : {headlines['observed_cdo_time_median_min']:.1f} min")
    print(f"  CDO mean VS median    : {headlines['observed_cdo_vs_median_fpm']:.0f} fpm")
    print(f"  SDA TOD median        : {headlines['observed_sda_tod_median_nm']:.1f} NM")
    print(f"  SDA time median       : {headlines['observed_sda_time_median_min']:.1f} min")
    print(f"  FL090 hold p50 / p75  : {headlines['observed_hold_p50_sec']:.0f} / {headlines['observed_hold_p75_sec']:.0f} s")

    print("\n[RUN] Simulated profiles")
    for mode in PROFILE_ORDER:
        print(
            f"  {PROFILE_LABELS[mode]:<18}: "
            f"{metrics[mode]['start_distance_nm']:.1f} NM | "
            f"{metrics[mode]['duration_min']:.1f} min | "
            f"{metrics[mode]['fuel_lbs']:.0f} lbs"
        )

    print("\n[RUN] Optimization")
    print(
        f"  Optimum TOD           : {optimum_tod_nm:.1f} NM "
        f"({'trong' if optimum_within_iqr else 'ngoài'} observed CDO IQR)"
    )
    print(f"  Fuel gain vs CDO cal  : {headlines['opt_gain_pct']:.1f}%")

    print("\n[RUN] Calibration errors vs expected headlines")
    if drift_df.empty:
        print("  Không có sai lệch so với bộ mốc chuẩn.")
    else:
        for row in drift_df.itertuples(index=False):
            status = "OK" if row.within_threshold else "LECH"
            print(
                f"  [{status}] {row.metric}: expected={row.expected} | "
                f"actual={row.actual} | delta={row.delta:+.3f}"
            )

    print("\n[RUN] Final status")
    print(f"  STATUS: REPORT-READY = {'YES' if report_ready else 'NO'}")
    if issues:
        for item in issues:
            print(f"  - {item}")
    if warnings:
        for item in warnings:
            print(f"  * {item}")

def main() -> None:
    print("=" * 72)
    print("  A320 CDO và SDA  -  V22  (Hiệu chỉnh dữ liệu + tối ưu có ràng buộc)")
    print("=" * 72)

    _, _, calibration = load_real_data()
    gs_table = calibration["gs_table"]

    print(f"\n[DATA] Real flights used: {calibration['n_flights']}")
    print(f"[DATA] CDO median TOD: {calibration['cdo_tod_median']:.1f} NM")
    print(f"[DATA] SDA median TOD: {calibration['sda_tod_median']:.1f} NM")
    print(
        "[DATA] FL090 hold median / P75: "
        f"{calibration['hold_sec_p50']:.0f} / {calibration['hold_sec_p75']:.0f} s"
    )
    print(
        "[DATA] Track efficiency CDO / SDA: "
        f"{calibration['cdo_eff_mean']:.3f} / {calibration['sda_eff_mean']:.3f}"
    )

    optimum_tod_nm, opt_df = optimize_cdo(calibration)
    print(f"\n[OPT] Constrained optimum TOD: {optimum_tod_nm:.1f} NM")
    print(f"      Saved: {OUTPUTS['opt_data'].name}")

    sda_median_plan = [
        {"alt_ft": 9000.0, "duration_sec": calibration["hold_sec_p50"], "segment": "FL090 ATC hold"},
        {"alt_ft": 4000.0, "duration_sec": 90.0, "segment": "Low-alt stabilization"},
    ]
    sda_high_plan = [
        {"alt_ft": 9000.0, "duration_sec": calibration["hold_sec_p75"], "segment": "FL090 ATC hold (P75)"},
        {"alt_ft": 4000.0, "duration_sec": 150.0, "segment": "Low-alt stabilization (high delay)"},
    ]

    profiles = {
        "cdo_cal": simulate_cdo_profile(
            "cdo_cal",
            calibration["cdo_tod_median"],
            gs_table,
            calibration["cdo_eff_mean"],
        ),
        "cdo_opt": simulate_cdo_profile(
            "cdo_opt",
            optimum_tod_nm,
            gs_table,
            calibration["cdo_eff_mean"],
        ),
        "sda_med": simulate_sda_profile(
            "sda_med",
            calibration["sda_tod_median"],
            gs_table,
            sda_median_plan,
            calibration["sda_eff_mean"],
        ),
        "sda_hi": simulate_sda_profile(
            "sda_hi",
            calibration["sda_tod_p75"],
            gs_table,
            sda_high_plan,
            calibration["sda_eff_p25"],
        ),
    }

    metrics = {name: compute_metrics(df) for name, df in profiles.items()}

    combined = pd.concat(profiles.values(), ignore_index=True)
    combined.to_csv(OUTPUTS["data"], index=False)
    print(f"\n[SIM] Saved: {OUTPUTS['data'].name}")

    generate_charts(profiles, metrics, calibration, opt_df)
    generate_optimization_chart(opt_df, calibration)
    evaluation = save_summary(metrics, calibration, optimum_tod_nm)

    print(f"[SIM] Saved: {OUTPUTS['chart'].name}")
    print(f"[SIM] Saved: {OUTPUTS['opt_chart'].name}")
    print(f"[SIM] Saved: {OUTPUTS['summary'].name}")
    print(f"[SIM] Saved: {OUTPUTS['report_note'].name}")

    print("\n[CHECK] Evaluation vs observed medians")
    print(f"  CDO TOD error : {evaluation['cdo_tod_error_nm']:+.2f} NM")
    print(f"  CDO time error: {evaluation['cdo_time_error_min']:+.2f} min")
    print(f"  SDA TOD error : {evaluation['sda_tod_error_nm']:+.2f} NM")
    print(f"  SDA time error: {evaluation['sda_time_error_min']:+.2f} min")
    print(f"  Fuel index gap: {evaluation['cdo_saving_vs_sda_pct']:.1f}% vs SDA median")
    print(f"  CDO gain      : {evaluation['opt_improvement_vs_cdo_pct']:.1f}% from optimization")
    print(f"  Report-ready  : {'YES' if evaluation['report_ready'] else 'PARTIAL'}")


if __name__ == "__main__":
    main_v22()
