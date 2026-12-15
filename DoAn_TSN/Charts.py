# Charts.py  --  Biểu đồ so sánh dữ liệu thực tế (ADS-B) vs mô phỏng JSBSim
# ============================================================================
# Nang cap:
#   1. Tu dong dung file mo phong JSBSim moi nhat trong C:\DoAn_CDO
#   2. Ho tro cac schema mo phong da dung trong do an
#   3. Ve duoc nhieu mode mo phong (CDO calibrated / optimized, SDA median / hi)
#   4. Không bị crash nếu CSV mô phỏng không có lat/lon
#   5. Dashboard bang thong ke tu dong mo rong theo so mode mo phong co san
# ============================================================================

import os
import sys
import warnings
from collections import Counter

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

warnings.filterwarnings('ignore')

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from config import *
from Parse import (
    SIM_MODE_LABELS,
    build_exclusion_record,
    get_calibration_completeness_reason,
    get_jsbsim_version,
    load_jsbsim_profiles,
    pick_jsbsim_profile,
    process_single_flight,
    _extract_flight_id,
)

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'axes.linewidth': 0.8,
    'grid.alpha': 0.15,
    'grid.linewidth': 0.5,
})


# ===================================================================
# TAI DU LIEU
# ===================================================================

flight_files = {}
for fname in sorted(os.listdir(DATA_FOLDER)):
    ext = os.path.splitext(fname)[1].lower()
    if ext not in ('.csv', '.kml'):
        continue

    fid = _extract_flight_id(fname)
    fpath = os.path.join(DATA_FOLDER, fname)

    if fid not in flight_files:
        flight_files[fid] = fpath
    else:
        existing_ext = os.path.splitext(flight_files[fid])[1].lower()
        if ext == '.csv' and existing_ext == '.kml':
            flight_files[fid] = fpath

if not flight_files:
    raise FileNotFoundError(f"Không tìm thấy file CSV/KML trong {DATA_FOLDER}")

flights = []
excluded = []

for fid, fpath in sorted(flight_files.items()):
    app, par = process_single_flight(fpath)

    reason = get_calibration_completeness_reason(par)
    if reason is None:
        cs = par['callsign']
        flights.append((app, par, cs))
        print(f"[OK] {cs:8s} | "
              f"TOD={par['tod_dist_nm']:5.1f} NM @ {par['tod_alt_ft']:.0f}ft | "
              f"VS={par['vs_mean_fpm']} fpm | "
              f"level-off={par['n_leveloff']}x | "
              f"t={par['t_descent_min']} min")
    else:
        cs = par['callsign'] if par and 'callsign' in par else fid
        excluded.append(build_exclusion_record(fid, fpath, par, reason))
        print(f"[EXCLUDED] {cs:8s} | {reason} | không đồng bộ bộ lọc hiệu chỉnh {REPORT_TAG}")

if not flights:
    raise RuntimeError("Không có chuyến bay nào hợp lệ!")

all_cs = [f[2] for f in flights]
cs_counts = Counter(all_cs)
cs_seen = {}
for i in range(len(flights)):
    app, par, cs = flights[i]
    if cs_counts[cs] > 1:
        cs_seen[cs] = cs_seen.get(cs, 0) + 1
        flights[i] = (app, par, f"{cs}({cs_seen[cs]})")

print(f"\nTổng: {len(flights)} chuyến bay thực tế hợp lệ")
if excluded:
    print(f"Đã loại: {len(excluded)} chuyến theo bộ lọc {REPORT_TAG} "
          f"(TOD >= {TOD_MIN_DIST_NM} NM và TOD alt >= {TOD_MIN_ALT_FT} ft)")

excluded_df = pd.DataFrame(excluded)
excluded_df.to_csv(EXCLUDED_FLIGHTS_OUTPUT, index=False)
if LEGACY_EXCLUDED_FLIGHTS_OUTPUT != EXCLUDED_FLIGHTS_OUTPUT:
    excluded_df.to_csv(LEGACY_EXCLUDED_FLIGHTS_OUTPUT, index=False)

sim_profiles, sim_meta = load_jsbsim_profiles()
sim_version = sim_meta.get('version') or get_jsbsim_version(JSBSIM_CSV) or 'N/A'
sim_modes = sim_meta.get('available_modes', [])

if not sim_modes:
    raise RuntimeError(f"Không đọc được profile mô phỏng từ {JSBSIM_CSV}")

primary_cdo, primary_cdo_mode = pick_jsbsim_profile(sim_profiles, 'CDO')
primary_sda, primary_sda_mode = pick_jsbsim_profile(sim_profiles, 'SDA')

print(f"\n[SIM] File: {os.path.basename(JSBSIM_CSV)} (v{sim_version})")
for mode in sim_modes:
    sim_df = sim_profiles[mode]
    dist_max = sim_df['dist_nm'].max() if 'dist_nm' in sim_df.columns else np.nan
    print(f"[SIM] {SIM_MODE_LABELS.get(mode, mode):16s} | "
          f"{len(sim_df):4d} diem | TOD={dist_max:.1f} NM")


# ===================================================================
# BANG MAU & HELPER
# ===================================================================
C_BG = '#FAFBFC'
C_NOISE = '#C0392B'
C_MEAN = '#2C3E50'

SIM_STYLE_MAP = {
    'cdo_cal': {'label': 'CDO calibrated',   'color': '#1F77B4', 'ls': '-',  'lw': 2.2},
    'cdo_opt': {'label': 'CDO optimized',    'color': '#17A589', 'ls': '-.', 'lw': 2.1},
    'cdo_nw':  {'label': 'CDO no-wind',      'color': '#5DADE2', 'ls': '--', 'lw': 2.0},
    'cdo':     {'label': 'CDO simulation',   'color': '#2980B9', 'ls': '-',  'lw': 2.2},
    'sda_med': {'label': 'SDA median delay', 'color': '#E67E22', 'ls': '-',  'lw': 2.2},
    'sda_hi':  {'label': 'SDA P75 delay',    'color': '#C0392B', 'ls': '-.', 'lw': 2.1},
    'sda':     {'label': 'SDA simulation',   'color': '#D35400', 'ls': '-',  'lw': 2.2},
}
SIM_SHORT_LABELS = {
    'cdo_cal': 'CDO cal',
    'cdo_opt': 'CDO opt',
    'cdo_nw':  'CDO NW',
    'cdo':     'CDO sim',
    'sda_med': 'SDA med',
    'sda_hi':  'SDA hi',
    'sda':     'SDA sim',
}

AIRLINE_INFO = {
    'VJC': {'name': 'VietJet Air',      'cmap': plt.cm.Reds,   'color': '#E74C3C'},
    'HVN': {'name': 'Vietnam Airlines', 'cmap': plt.cm.Blues,  'color': '#2E86C1'},
    'BAV': {'name': 'Bamboo Airways',   'cmap': plt.cm.Greens, 'color': '#27AE60'},
    'Other': {'name': 'Khac',           'cmap': plt.cm.Greys,  'color': '#7F8C8D'},
}


def _get_airline(callsign):
    for prefix in ['VJC', 'HVN', 'BAV']:
        if callsign.startswith(prefix):
            return prefix
    return 'Other'


def _assign_colors(flights_list):
    groups = {}
    for i, (_, _, cs) in enumerate(flights_list):
        airline = _get_airline(cs)
        groups.setdefault(airline, []).append(i)

    colors = [None] * len(flights_list)
    for airline, indices in groups.items():
        cmap = AIRLINE_INFO.get(airline, AIRLINE_INFO['Other'])['cmap']
        n = len(indices)
        for j, idx in enumerate(indices):
            t = 0.35 + 0.45 * (j / max(n - 1, 1))
            colors[idx] = cmap(t)
    return colors


flight_colors = _assign_colors(flights)


def _style_ax(ax, xlabel, ylabel, title):
    ax.set_xlabel(xlabel, fontsize=11, fontweight='medium')
    ax.set_ylabel(ylabel, fontsize=11, fontweight='medium')
    ax.set_title(title, fontsize=12.5, fontweight='bold', pad=12)
    ax.grid(True, alpha=0.2, linewidth=0.5)
    ax.set_facecolor(C_BG)
    ax.tick_params(labelsize=9.5)


def _profile_has_data(df, cols):
    return all(c in df.columns for c in cols) and not df[cols].dropna().empty


def _iter_sim_profiles(required_cols=None):
    required_cols = required_cols or []
    for mode in sim_modes:
        sim_df = sim_profiles[mode]
        if required_cols and not _profile_has_data(sim_df, required_cols):
            continue
        style = SIM_STYLE_MAP.get(
            mode,
            {'label': SIM_MODE_LABELS.get(mode, mode), 'color': '#7F8C8D', 'ls': '-', 'lw': 2.0}
        )
        yield mode, sim_df, style


def _dynamic_xlim():
    max_real = max(f[0]['dist_nm'].max() for f in flights)
    max_sim = max((df['dist_nm'].max() for _, df, _ in _iter_sim_profiles(['dist_nm'])),
                  default=0)
    max_dist = max(max_real, max_sim)
    return int(np.ceil(max_dist / 5) * 5) + 5, 0


XLIM = _dynamic_xlim()


def compute_envelope(flights_data, value_col, dist_col='dist_nm', min_flights=3):
    all_series = []
    for app, _, _ in flights_data:
        if value_col not in app.columns:
            continue
        valid = app[[dist_col, value_col]].dropna()
        if valid.empty:
            continue
        binned = np.round(valid[dist_col]).astype(int)
        series = valid.groupby(binned)[value_col].mean()
        all_series.append(series)

    if not all_series:
        return np.array([]), np.array([]), np.array([])

    df = pd.concat(all_series, axis=1)
    count = df.count(axis=1)
    mask = count >= min_flights
    if not mask.any():
        return np.array([]), np.array([]), np.array([])

    dist_vals = df.index[mask].values.astype(float)
    mean_vals = df.loc[mask].mean(axis=1).values
    std_vals = df.loc[mask].std(axis=1).fillna(0).values

    sort_idx = np.argsort(dist_vals)
    return dist_vals[sort_idx], mean_vals[sort_idx], std_vals[sort_idx]


def _legend_handles(include_mean=True, sim_modes_for_legend=None, include_ils=False):
    handles = []
    airline_counts = Counter(_get_airline(cs) for _, _, cs in flights)
    for airline in ['VJC', 'HVN', 'BAV', 'Other']:
        n = airline_counts.get(airline, 0)
        if n > 0:
            info = AIRLINE_INFO[airline]
            handles.append(Line2D([0], [0], color=info['color'], lw=1.8,
                                  label=f"{info['name']} (n={n})"))

    if include_mean:
        handles.append(Line2D([0], [0], color=C_MEAN, lw=2.5,
                              label='Trung bình thực tế'))
        handles.append(Patch(facecolor=C_MEAN, alpha=0.15,
                             edgecolor=C_MEAN, label=u'\u00b1 1 Std'))

    for mode in sim_modes_for_legend or sim_modes:
        style = SIM_STYLE_MAP.get(mode)
        if style:
            handles.append(Line2D([0], [0], color=style['color'], lw=style['lw'],
                                  linestyle=style['ls'], label=style['label']))

    if include_ils:
        handles.append(Line2D([0], [0], color='#7F8C8D', lw=1.5,
                              linestyle=':', alpha=0.6, label='ILS 3\u00b0'))
    return handles


def _count_level_segments(df):
    if 'is_level' not in df.columns:
        return 0
    mask = df['is_level'].fillna(False).astype(bool)
    if not mask.any():
        return 0
    grp = (mask != mask.shift(fill_value=False)).cumsum()
    return int(mask.groupby(grp).first().sum())


def _summarize_sim(df):
    if df.empty:
        return {}

    descending = df[df['vs_fpm'] < -100] if 'vs_fpm' in df.columns else pd.DataFrame()
    mean_vs = descending['vs_fpm'].mean() if not descending.empty else (
        df['vs_fpm'].mean() if 'vs_fpm' in df.columns else np.nan
    )

    return {
        'start_dist_nm': df['dist_nm'].max() if 'dist_nm' in df.columns else np.nan,
        'start_alt_ft': df['alt_ft'].iloc[0] if 'alt_ft' in df.columns and len(df) else np.nan,
        'vs_mean_fpm': mean_vs,
        'n_leveloff': _count_level_segments(df),
        't_descent_min': df['time_sec'].max() / 60 if 'time_sec' in df.columns else np.nan,
        'fuel_lbs': df['fuel_burned_lbs'].iloc[-1] if 'fuel_burned_lbs' in df.columns and len(df) else np.nan,
    }


def _format_scalar(value, fmt):
    if value is None or pd.isna(value):
        return 'N/A'
    return format(float(value), fmt)


def _format_stat(vals, fmt='.0f'):
    vals = [v for v in vals if v is not None and not pd.isna(v)]
    if not vals:
        return 'N/A'
    arr = np.array(vals, dtype=float)
    return f"{format(np.mean(arr), fmt)} ({format(np.min(arr), fmt)}~{format(np.max(arr), fmt)})"


def _lighten(color, factor=0.85):
    r, g, b = to_rgb(color)
    return (1 - (1 - r) * (1 - factor),
            1 - (1 - g) * (1 - factor),
            1 - (1 - b) * (1 - factor))


sim_summaries = {mode: _summarize_sim(sim_profiles[mode]) for mode in sim_modes}


# ===================================================================
# HINH 1 -- ALTITUDE PROFILE
# ===================================================================
fig, ax = plt.subplots(figsize=(14, 7))
fig.patch.set_facecolor('white')

ax.axhspan(0, 3000, alpha=0.05, color=C_NOISE, zorder=0)
ax.text(XLIM[0] - 4, 1600,
        'Vùng nhạy cảm tiếng ồn (< 3,000 ft)',
        fontsize=8.5, color=C_NOISE, style='italic', alpha=0.8)

for _, sim_df, style in _iter_sim_profiles(['dist_nm', 'alt_ft']):
    ax.plot(sim_df['dist_nm'], sim_df['alt_ft'],
            color=style['color'], linewidth=style['lw'],
            alpha=0.9, linestyle=style['ls'], zorder=2)

gs3_x = np.linspace(0, 12, 50)
gs3_y = gs3_x * 318.0
ax.plot(gs3_x, gs3_y, color='#7F8C8D', linewidth=1.5,
        linestyle=':', alpha=0.6, zorder=1)

for i, (app, _, _) in enumerate(flights):
    color = flight_colors[i]
    ax.plot(app['dist_nm'], app['alt_ft'],
            color=color, linewidth=1.3, alpha=0.55,
            path_effects=[pe.Stroke(linewidth=2.0, foreground='white'),
                          pe.Normal()],
            zorder=4)

dist_e, mean_e, std_e = compute_envelope(flights, 'alt_ft')
if len(dist_e):
    ax.fill_between(dist_e, mean_e - std_e, mean_e + std_e,
                    color=C_MEAN, alpha=0.12, zorder=5)
    ax.plot(dist_e, mean_e, color=C_MEAN, linewidth=2.5, alpha=0.9, zorder=6)

for fl, fl_name in [(18000, 'FL180'), (14000, 'FL140'),
                    (10000, 'FL100'), (7000, 'FL070'), (4000, 'FL040')]:
    ax.axhline(y=fl, color='#BDC3C7', linewidth=0.5, linestyle='-', alpha=0.4)
    ax.text(XLIM[0] - 1, fl + 200, fl_name, fontsize=7, color='#95A5A6', alpha=0.7)

ax.invert_xaxis()
ax.set_xlim(*XLIM)
ax.set_ylim(0, 20000)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
ax.legend(handles=_legend_handles(include_ils=True),
          fontsize=9, loc='upper left', framealpha=0.95,
          edgecolor='#D5D8DC', fancybox=True, shadow=True)
_style_ax(ax,
          'Khoảng cách đến ngưỡng đường băng (NM)',
          'Độ cao (ft)',
          f'So sánh profile độ cao -- {len(flights)} chuyến bay thực tế vs JSBSim v{sim_version}')

plt.tight_layout()
plt.savefig(f"{OUTPUT_FOLDER}Fig1_Altitude_Profile.png", dpi=300, bbox_inches='tight')
plt.close()
print("\n[OK] Saved Fig1_Altitude_Profile.png")


# ===================================================================
# HINH 2 -- SPEED PROFILE
# ===================================================================
fig, ax = plt.subplots(figsize=(14, 5.5))
fig.patch.set_facecolor('white')

for i, (app, _, _) in enumerate(flights):
    if 'spd_kts' in app.columns:
        color = flight_colors[i]
        ax.plot(app['dist_nm'], app['spd_kts'],
                color=color, linewidth=1.3, alpha=0.55,
                path_effects=[pe.Stroke(linewidth=2.0, foreground='white'),
                              pe.Normal()],
                zorder=3)

for _, sim_df, style in _iter_sim_profiles(['dist_nm', 'spd_kts']):
    ax.plot(sim_df['dist_nm'], sim_df['spd_kts'],
            color=style['color'], linewidth=1.8, alpha=0.85,
            linestyle=style['ls'], zorder=4)

dist_s, mean_s, std_s = compute_envelope(flights, 'spd_kts')
if len(dist_s):
    ax.fill_between(dist_s, mean_s - std_s, mean_s + std_s,
                    color=C_MEAN, alpha=0.12, zorder=5)
    ax.plot(dist_s, mean_s, color=C_MEAN, linewidth=2.5, alpha=0.9, zorder=6)

speed_refs = [
    (250, 'IAS 250 kt (Below FL100)', '#E67E22'),
    (220, 'IAS ~220 kt (Flaps 1)',    '#27AE60'),
    (180, 'IAS ~180 kt (Flaps 2)',    '#27AE60'),
    (140, 'IAS ~140 kt (Vapp final)', '#8E44AD'),
]
for spd, label, color in speed_refs:
    ax.axhline(y=spd, color=color, linewidth=0.8, linestyle='--', alpha=0.4)
    ax.text(2, spd + 3, label, fontsize=7.5, color=color, alpha=0.7)

ax.text(0.02, 0.02,
        'ADS-B hiển thị Ground Speed. Nếu mô phỏng có cột GS thì sẽ được vẽ chồng lên.\n'
        'Khác biệt GS và IAS phản ánh ảnh hưởng gió và mức độ đơn giản hóa của mô hình.',
        transform=ax.transAxes, fontsize=7.5, color='#7F8C8D', style='italic',
        va='bottom',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='#FDFEFE',
                  edgecolor='#D5D8DC', alpha=0.9))

ax.invert_xaxis()
ax.set_xlim(*XLIM)
ax.set_ylim(80, 500)
ax.legend(handles=_legend_handles(include_mean=True),
          fontsize=9, loc='upper right', framealpha=0.95)
_style_ax(ax,
          'Khoảng cách đến ngưỡng đường băng (NM)',
          'Ground Speed (kts)',
          f'Profile tốc độ -- ADS-B vs JSBSim v{sim_version}')

plt.tight_layout()
plt.savefig(f"{OUTPUT_FOLDER}Fig2_Speed_Profile.png", dpi=300, bbox_inches='tight')
plt.close()
print("[OK] Saved Fig2_Speed_Profile.png")


# ===================================================================
# HINH 3 -- VERTICAL SPEED PROFILE
# ===================================================================
fig, ax = plt.subplots(figsize=(14, 5.5))
fig.patch.set_facecolor('white')

for i, (app, _, _) in enumerate(flights):
    color = flight_colors[i]
    ax.plot(app['dist_nm'], app['vs_fpm'],
            color=color, linewidth=1.0, alpha=0.4, zorder=3)

dist_v, mean_v, std_v = compute_envelope(flights, 'vs_fpm')
if len(dist_v):
    ax.fill_between(dist_v, mean_v - std_v, mean_v + std_v,
                    color=C_MEAN, alpha=0.15, zorder=4)
    ax.plot(dist_v, mean_v, color=C_MEAN, linewidth=2.5, alpha=0.9, zorder=5)

for _, sim_df, style in _iter_sim_profiles(['dist_nm', 'vs_fpm']):
    ax.plot(sim_df['dist_nm'], sim_df['vs_fpm'],
            color=style['color'], linewidth=1.8, alpha=0.85,
            linestyle=style['ls'], zorder=6)

ax.axhline(y=0, color='#2C3E50', linewidth=1.2, alpha=0.4)
ax.axhspan(-LEVELOFF_VS_THRESHOLD, LEVELOFF_VS_THRESHOLD,
           alpha=0.08, color='#27AE60', zorder=0)
ax.text(XLIM[0] - 2, 50,
        f'Vùng level-off (|VS| < {LEVELOFF_VS_THRESHOLD} fpm)',
        fontsize=8, color='#27AE60', alpha=0.8)

ax.invert_xaxis()
ax.set_xlim(*XLIM)
ax.set_ylim(-3500, 1500)
ax.legend(handles=_legend_handles(include_mean=True),
          fontsize=9, loc='lower left', framealpha=0.95)
_style_ax(ax,
          'Khoảng cách đến ngưỡng đường băng (NM)',
          'Vertical Speed (fpm)',
          f'So sánh vertical speed -- thực tế vs JSBSim v{sim_version}')

plt.tight_layout()
plt.savefig(f"{OUTPUT_FOLDER}Fig3_VS_Profile.png", dpi=300, bbox_inches='tight')
plt.close()
print("[OK] Saved Fig3_VS_Profile.png")


# ===================================================================
# HINH 4 -- GROUND TRACK MAP
# ===================================================================
fig, ax = plt.subplots(figsize=(10, 10))
fig.patch.set_facecolor('white')

for app, _, _ in flights:
    sc = ax.scatter(app['lon'], app['lat'],
                    c=app['alt_ft'], cmap='RdYlGn_r', s=10,
                    alpha=0.7, zorder=3, edgecolors='none',
                    vmin=0, vmax=18000)

cbar = plt.colorbar(sc, ax=ax, shrink=0.7, pad=0.02)
cbar.set_label('Độ cao (ft)', fontsize=10)

sim_track_plotted = False
for _, sim_df, style in _iter_sim_profiles(['lon', 'lat']):
    ax.plot(sim_df['lon'], sim_df['lat'], color=style['color'],
            linewidth=1.8, alpha=0.75, linestyle=style['ls'],
            label=style['label'], zorder=2)
    sim_track_plotted = True

ax.scatter([RWY_LON], [RWY_LAT], color='#2C3E50', s=200, marker='*',
           zorder=5, edgecolors='white', linewidths=1.5)
ax.annotate('VVTS\n(Tan Son Nhat)', xy=(RWY_LON, RWY_LAT),
            xytext=(RWY_LON + 0.15, RWY_LAT + 0.05),
            fontsize=10, fontweight='bold', color='#2C3E50',
            arrowprops=dict(arrowstyle='->', color='#2C3E50'),
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                      edgecolor='#2C3E50', alpha=0.9))

if not sim_track_plotted:
    ax.text(0.02, 0.02,
            f'JSBSim v{sim_version} không xuất lat/lon trong CSV,\n'
            'nên bản đồ này chỉ hiển thị track ADS-B thực tế.',
            transform=ax.transAxes, fontsize=8, color='#7F8C8D', style='italic',
            va='bottom',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                      edgecolor='#D5D8DC', alpha=0.9))

ax.set_aspect('equal')
if sim_track_plotted:
    ax.legend(fontsize=10, loc='upper left', framealpha=0.95)
_style_ax(ax, 'Kinh độ (°E)', 'Vĩ độ (°N)',
          f'Ground track -- {len(flights)} chuyến bay approach VVTS')

plt.tight_layout()
plt.savefig(f"{OUTPUT_FOLDER}Fig4_Ground_Track.png", dpi=300, bbox_inches='tight')
plt.close()
print("[OK] Saved Fig4_Ground_Track.png")


# ===================================================================
# HINH 5 -- DASHBOARD TONG HOP (2x2)
# ===================================================================
fig, axes = plt.subplots(2, 2, figsize=(17, 12))
fig.patch.set_facecolor('white')

fig.suptitle(f'Dashboard so sánh -- {len(flights)} chuyến bay thực tế vs JSBSim v{sim_version}\n'
             f'Nguồn mô phỏng: {os.path.basename(JSBSIM_CSV)}',
             fontsize=14, fontweight='bold', y=0.98)

ax1 = axes[0, 0]
for _, sim_df, style in _iter_sim_profiles(['dist_nm', 'alt_ft']):
    ax1.plot(sim_df['dist_nm'], sim_df['alt_ft'], color=style['color'],
             lw=1.7, alpha=0.85, linestyle=style['ls'], label=style['label'])
for i, (app, _, _) in enumerate(flights):
    ax1.plot(app['dist_nm'], app['alt_ft'], color=flight_colors[i], lw=1.0, alpha=0.5)
d1, m1, s1 = compute_envelope(flights, 'alt_ft')
if len(d1):
    ax1.fill_between(d1, m1 - s1, m1 + s1, color=C_MEAN, alpha=0.1)
    ax1.plot(d1, m1, color=C_MEAN, lw=2.0, alpha=0.9, label='TB thực tế')
ax1.axhspan(0, 3000, alpha=0.04, color=C_NOISE)
ax1.invert_xaxis()
ax1.set_xlim(*XLIM)
ax1.set_ylim(0, 20000)
ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
ax1.legend(fontsize=7.2, loc='upper left', ncol=1)
_style_ax(ax1, 'Khoảng cách (NM)', 'Độ cao (ft)', 'Profile độ cao')

ax2 = axes[0, 1]
for i, (app, _, _) in enumerate(flights):
    if 'spd_kts' in app.columns:
        ax2.plot(app['dist_nm'], app['spd_kts'], color=flight_colors[i], lw=1.0, alpha=0.5)
for _, sim_df, style in _iter_sim_profiles(['dist_nm', 'spd_kts']):
    ax2.plot(sim_df['dist_nm'], sim_df['spd_kts'], color=style['color'],
             lw=1.5, alpha=0.8, linestyle=style['ls'], label=style['label'])
d2, m2, s2 = compute_envelope(flights, 'spd_kts')
if len(d2):
    ax2.fill_between(d2, m2 - s2, m2 + s2, color=C_MEAN, alpha=0.1)
    ax2.plot(d2, m2, color=C_MEAN, lw=2.0, alpha=0.9, label='TB thực tế')
ax2.axhline(y=250, color='#E67E22', lw=0.8, ls='--', alpha=0.5)
ax2.text(2, 253, 'GS/IAS 250 kt', fontsize=7, color='#E67E22', alpha=0.7)
ax2.invert_xaxis()
ax2.set_xlim(*XLIM)
ax2.set_ylim(80, 500)
ax2.legend(fontsize=7.2, loc='upper right', ncol=1)
_style_ax(ax2, 'Khoảng cách (NM)', 'Ground Speed (kts)', 'Profile tốc độ')

ax3 = axes[1, 0]
for i, (app, _, _) in enumerate(flights):
    ax3.plot(app['dist_nm'], app['vs_fpm'], color=flight_colors[i], lw=0.8, alpha=0.35)
for _, sim_df, style in _iter_sim_profiles(['dist_nm', 'vs_fpm']):
    ax3.plot(sim_df['dist_nm'], sim_df['vs_fpm'], color=style['color'],
             lw=1.5, alpha=0.8, linestyle=style['ls'], label=style['label'])
d3, m3, s3 = compute_envelope(flights, 'vs_fpm')
if len(d3):
    ax3.fill_between(d3, m3 - s3, m3 + s3, color=C_MEAN, alpha=0.12)
    ax3.plot(d3, m3, color=C_MEAN, lw=2.0, alpha=0.9, label='TB thực tế')
ax3.axhline(y=0, color='#2C3E50', lw=0.8, alpha=0.4)
ax3.axhspan(-LEVELOFF_VS_THRESHOLD, LEVELOFF_VS_THRESHOLD,
            alpha=0.06, color='#27AE60')
ax3.invert_xaxis()
ax3.set_xlim(*XLIM)
ax3.set_ylim(-3500, 1500)
ax3.legend(fontsize=7.2, loc='lower left', ncol=1)
_style_ax(ax3, 'Khoảng cách (NM)', 'VS (fpm)', 'Profile vertical speed')

ax4 = axes[1, 1]
ax4.axis('off')

all_pars = [f[1] for f in flights]
tods = [p['tod_dist_nm'] for p in all_pars if p['tod_dist_nm'] is not None]
alts = [p['tod_alt_ft'] for p in all_pars if p['tod_alt_ft'] is not None]
vss = [p['vs_mean_fpm'] for p in all_pars if p['vs_mean_fpm'] is not None]
tms = [p['t_descent_min'] for p in all_pars if p['t_descent_min'] is not None]
nlo = [p['n_leveloff'] for p in all_pars]

table_modes = sim_modes[:4]
headers = [f'Thông số (n={len(flights)})', 'Thực tế'] + [
    SIM_SHORT_LABELS.get(mode, mode) for mode in table_modes
]

table_data = [headers]
rows = [
    ('Khoảng cách bắt đầu (NM)', _format_stat(tods, '.1f'), 'start_dist_nm', '.1f'),
    ('Độ cao bắt đầu (ft)', _format_stat(alts, '.0f'), 'start_alt_ft', '.0f'),
    ('VS trung bình (fpm)', _format_stat(vss, '.0f'), 'vs_mean_fpm', '.0f'),
    ('Số lần level-off', _format_stat(nlo, '.0f'), 'n_leveloff', '.0f'),
    ('Thời gian descent (ph)', _format_stat(tms, '.1f'), 't_descent_min', '.1f'),
    ('Nhiên liệu (lbs)', 'N/A (ADS-B)', 'fuel_lbs', '.0f'),
]

for label, actual_value, metric_key, fmt in rows:
    row = [label, actual_value]
    for mode in table_modes:
        row.append(_format_scalar(sim_summaries.get(mode, {}).get(metric_key), fmt))
    table_data.append(row)

header_colors = ['#2C3E50'] * len(headers)
body_palette = ['#F8F9F9', '#FCFCFD']
sim_column_colors = ['#FDEDEC'] + [
    _lighten(SIM_STYLE_MAP.get(mode, {}).get('color', '#D5D8DC')) for mode in table_modes
]

cell_colors = [header_colors]
for i in range(1, len(table_data)):
    row_colors = [body_palette[(i - 1) % 2]]
    row_colors.extend(sim_column_colors)
    cell_colors.append(row_colors)

table = ax4.table(cellText=table_data, cellColours=cell_colors,
                  loc='center', cellLoc='center')
table.auto_set_font_size(False)
table.set_fontsize(8.7 if len(headers) > 5 else 9.3)
table.scale(1.15, 1.75)

for j in range(len(headers)):
    cell = table[0, j]
    cell.set_text_props(color='white', fontweight='bold',
                        fontsize=9.5 if len(headers) > 5 else 10)

if excluded:
    note = (f"* Đã loại {len(excluded)} chuyến theo bộ lọc {REPORT_TAG} "
            f"(TOD >= {TOD_MIN_DIST_NM} NM, TOD alt >= {TOD_MIN_ALT_FT} ft)")
    ax4.text(0.5, -0.05, note, transform=ax4.transAxes,
             fontsize=8, color='#7F8C8D', ha='center', style='italic')

ax4.set_title('Bảng so sánh thông số', fontsize=12, fontweight='bold', pad=15)

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(f"{OUTPUT_FOLDER}Fig5_Dashboard.png", dpi=300, bbox_inches='tight')
plt.close()
print("[OK] Saved Fig5_Dashboard.png")


# ===================================================================
# HINH 6 -- THONG KE BOX PLOT THEO HANG
# ===================================================================
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.patch.set_facecolor('white')
fig.suptitle(f'Thống kê thông số approach -- {len(flights)} chuyến bay\n'
             f'Phân bố theo hãng hàng không và đối chiếu JSBSim v{sim_version}',
             fontsize=14, fontweight='bold', y=0.98)

stats_df = pd.DataFrame(all_pars)
stats_df['airline'] = [_get_airline(f[2]) for f in flights]
stats_df['callsign_full'] = [f[2] for f in flights]

airline_order = [a for a in ['VJC', 'HVN', 'BAV', 'Other'] if a in stats_df['airline'].values]
airline_names = [AIRLINE_INFO[a]['name'] for a in airline_order]
airline_colors_box = [AIRLINE_INFO[a]['color'] for a in airline_order]


def _boxplot(ax, col, ylabel, title, ref_lines=None):
    data_groups = [stats_df[stats_df['airline'] == a][col].dropna().values
                   for a in airline_order]
    if not any(len(group) for group in data_groups):
        ax.axis('off')
        return

    bp = ax.boxplot(data_groups, labels=airline_names, patch_artist=True,
                    widths=0.5, showmeans=True,
                    meanprops=dict(marker='D', markerfacecolor='white',
                                   markeredgecolor='black', markersize=6),
                    medianprops=dict(color='white', linewidth=2))

    for patch, color in zip(bp['boxes'], airline_colors_box):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    for i, (data, color) in enumerate(zip(data_groups, airline_colors_box)):
        x_jitter = np.random.normal(i + 1, 0.05, len(data))
        ax.scatter(x_jitter, data, color=color, alpha=0.5, s=30,
                   edgecolors='white', linewidths=0.5, zorder=5)

    if ref_lines:
        x_text = len(airline_order) + 0.28
        for val, label, color, ls in ref_lines:
            if val is None or pd.isna(val):
                continue
            ax.axhline(y=val, color=color, linewidth=1.3, linestyle=ls, alpha=0.7)
            ax.text(x_text, val, label, fontsize=7.5, color=color, va='center')

    ax.set_ylabel(ylabel, fontsize=10, fontweight='medium')
    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.grid(True, axis='y', alpha=0.2)
    ax.set_facecolor(C_BG)
    ax.tick_params(labelsize=9)


tod_refs = []
vs_refs = []
time_refs = []
for mode in table_modes:
    style = SIM_STYLE_MAP.get(mode, {'color': '#7F8C8D', 'ls': '-'})
    short = SIM_SHORT_LABELS.get(mode, mode)
    summary = sim_summaries.get(mode, {})
    tod_refs.append((summary.get('start_dist_nm'), short, style['color'], style['ls']))
    vs_refs.append((summary.get('vs_mean_fpm'), short, style['color'], style['ls']))
    time_refs.append((summary.get('t_descent_min'), short, style['color'], style['ls']))

_boxplot(axes[0, 0], 'tod_dist_nm', 'NM', 'Khoảng cách bắt đầu giảm độ cao (TOD)',
         ref_lines=tod_refs)
_boxplot(axes[0, 1], 'vs_mean_fpm', 'fpm', 'VS trung bình trong descent',
         ref_lines=vs_refs)
_boxplot(axes[1, 0], 't_descent_min', 'phút', 'Thời gian descent',
         ref_lines=time_refs)
_boxplot(axes[1, 1], 'gradient_ft_nm', 'ft/NM', 'Gradient trung bình (ft/NM)',
         ref_lines=[(318, 'ILS 3\u00b0', '#7F8C8D', ':')])

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(f"{OUTPUT_FOLDER}Fig6_Statistical_BoxPlot.png", dpi=300, bbox_inches='tight')
plt.close()
print("[OK] Saved Fig6_Statistical_BoxPlot.png")


# ===================================================================
# HINH 7 -- DANH SACH CHUYEN BI LOAI
# ===================================================================
if not excluded_df.empty:
    fig_h = max(3.8, 1.05 + 0.55 * len(excluded_df))
    fig, ax = plt.subplots(figsize=(13, fig_h))
    fig.patch.set_facecolor('white')
    ax.axis('off')

    report_cols = ['callsign', 'source_type', 'tod_dist_nm', 'tod_alt_ft', 'reason']
    report_df = excluded_df[report_cols].copy()
    report_df['tod_dist_nm'] = report_df['tod_dist_nm'].map(
        lambda v: 'N/A' if pd.isna(v) else f"{float(v):.1f}"
    )
    report_df['tod_alt_ft'] = report_df['tod_alt_ft'].map(
        lambda v: 'N/A' if pd.isna(v) else f"{float(v):.0f}"
    )
    report_df = report_df.rename(columns={
        'callsign': 'Callsign',
        'source_type': 'Nguồn',
        'tod_dist_nm': 'TOD (NM)',
        'tod_alt_ft': 'TOD alt (ft)',
        'reason': 'Lý do loại',
    })

    table = ax.table(
        cellText=report_df.values.tolist(),
        colLabels=report_df.columns.tolist(),
        cellLoc='left',
        colLoc='center',
        loc='center',
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.8)
    table.scale(1, 1.55)

    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor('#2C3E50')
            cell.set_text_props(color='white', fontweight='bold')
        else:
            cell.set_facecolor('#FBFCFC' if row % 2 == 1 else '#F4F6F7')
            if col == len(report_df.columns) - 1:
                cell.set_text_props(ha='left')

    ax.set_title(
        f'Chuyến bay bị loại khỏi tập hiệu chỉnh {REPORT_TAG} (n={len(excluded_df)})\n'
        f'Tiêu chí: TOD >= {TOD_MIN_DIST_NM} NM, TOD alt >= {TOD_MIN_ALT_FT} ft, '
        'đủ timestamp để tính VS/thời gian',
        fontsize=12.5,
        fontweight='bold',
        pad=14,
    )

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_FOLDER}Fig7_Excluded_Flights.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("[OK] Saved Fig7_Excluded_Flights.png")


print(f"\n{'=' * 60}")
saved_count = 7 if not excluded_df.empty else 6
print(f"Done! {saved_count} charts/reports saved to {OUTPUT_FOLDER}")
if excluded:
    print(f"(Đã loại {len(excluded)} chuyến: "
          + ", ".join(excluded_df['callsign'].astype(str).tolist()) + ")")
print(f"JSBSim source: {JSBSIM_CSV}")
print(f"{'=' * 60}")
