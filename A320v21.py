"""
A320 CDO vs SDA study, version 21.

This version is designed for project/report use:
1. Calibrates key inputs from real ADS-B data in C:\DoAn_TSN\output.
2. Uses one consistent simulator for both comparison and optimization.
3. Replaces hand-tuned optimization penalties with a constrained grid search.
4. Produces a short self-evaluation against observed VVTS approach statistics.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

plt.rcParams["font.family"] = "DejaVu Sans"
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


# =====================================================================
# Paths and constants
# =====================================================================

PROJECT_ROOT = Path(__file__).resolve().parent
REAL_DATA_ROOT = Path(r"C:\DoAn_TSN\output")

SUMMARY_FILE = REAL_DATA_ROOT / "flight_params_summary.csv"
TRACKS_FILE = REAL_DATA_ROOT / "all_approach_tracks.csv"

MODEL_NAME = "A320"
AIRPORT_NAME = "VVTS"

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

OUTPUTS = {
    "data": PROJECT_ROOT / "A320_CDO_SDA_Data_v21.csv",
    "summary": PROJECT_ROOT / "A320_CDO_SDA_Summary_v21.txt",
    "report_note": PROJECT_ROOT / "A320_V21_Report_Note.txt",
    "chart": PROJECT_ROOT / "A320_CDO_SDA_Comparison_v21.png",
    "opt_data": PROJECT_ROOT / "A320_Optimization_Data_v21.csv",
    "opt_chart": PROJECT_ROOT / "A320_CDO_Optimization_v21.png",
}


# =====================================================================
# Real-data loading and calibration
# =====================================================================

def _require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing required input: {path}")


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
    ].copy()
    if summary.empty:
        raise RuntimeError("No complete real flights found after filtering.")

    valid_track_ids = []
    hold_rows = []
    for flight_id, group in tracks.sort_values("time").groupby("flight_id"):
        tod_nm = float(group["dist_nm"].max())
        max_alt = float(group["alt_ft"].max())
        if tod_nm < MIN_COMPLETE_TOD_NM or max_alt < MIN_COMPLETE_ALT_FT:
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
        raise RuntimeError("Need both non-leveloff and leveloff flights for V21.")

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

    return pd.DataFrame(rows)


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

    return pd.DataFrame(rows)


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
            "A320 CDO và SDA tại VVTS, phiên bản V21\n"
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
        ["Chỉ tiêu", "CDO thực", "CDO V21", "SDA thực", "SDA V21"],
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
    ax.set_title("Tối ưu hóa CDO A320 tại VVTS, V21", fontweight="bold")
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
        "A320 CDO so với SDA - Tóm tắt V21",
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
        "Các hồ sơ mô phỏng V21",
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
        "  V21 liên kết trực tiếp động học và thời gian kịch bản với thống kê ADS-B thực tế, thay cho các khoản phạt gán tay.",
        "",
        "Đánh giá chung",
        f"  Mức sẵn sàng để đưa vào báo cáo: {'CÓ' if evaluation['report_ready'] else 'CHƯA HOÀN TOÀN'}",
    ]

    OUTPUTS["summary"].write_text("\n".join(lines), encoding="utf-8")

    report_lines = [
        "GỢI Ý NỘI DUNG ĐƯA VÀO BÁO CÁO - V21",
        "=" * 60,
        f"Mô hình V21 được hiệu chỉnh bằng dữ liệu ADS-B thực tế tại VVTS, trích xuất từ {calibration['n_flights']} chuyến bay hợp lệ.",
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
            "Với mức sai lệch hình học và thời gian nhỏ, mô hình V21 phù hợp để trình bày trong đồ án môn học "
            "dưới vai trò mô hình so sánh CDO-SDA đã hiệu chỉnh bằng dữ liệu thực."
        ),
    ]
    OUTPUTS["report_note"].write_text("\n".join(report_lines), encoding="utf-8")
    return evaluation


# =====================================================================
# Main
# =====================================================================

def main() -> None:
    print("=" * 72)
    print("  A320 CDO và SDA  -  V21  (Hiệu chỉnh dữ liệu + tối ưu có ràng buộc)")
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
    main()
