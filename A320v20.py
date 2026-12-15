"""
A320 Continuous Descent Operations (CDO) vs Step Descent Approach (SDA)
Version 18 — Wind Model + ATC Events + Realistic Speed Schedule

Improvements over V17:
  1. Wind layer model: altitude-dependent headwind/crosswind
  2. Speed schedule: IAS varies by altitude (280→250→220→180→160 kt)
  3. IAS→TAS→GS conversion using ISA atmosphere
  4. ATC events: speed restriction (FL100), altitude hold (FL090), vectoring
  5. 4 comparison profiles:
       CDO No-Wind   : V17 baseline (no wind, constant 280 kt)
       CDO Realistic : Wind + speed schedule
       SDA Realistic : Wind + speed schedule + ATC hold at FL090
       SDA Worst     : Wind + speed + ATC hold + vectoring
  6. Enhanced charts and KML with all 4 profiles

Calibrated from 17 real ADS-B flights approaching VVTS (Tan Son Nhat)

Author: Flight Simulation Project
Date: 2025
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import math
from datetime import datetime, timedelta

# =====================================================================
#                          CONFIGURATION
# =====================================================================

MODEL_NAME = 'A320'

# Airport: Tan Son Nhat (VVTS)
AIRPORT_LAT = 10.818
AIRPORT_LON = 106.652
RUNWAY_HEADING = 250.0

# Flight Parameters
START_ALTITUDE_FT = 18000.0
END_ALTITUDE_FT   = 2000.0
INITIAL_FUEL_LBS  = 60000.0
END_DISTANCE_NM   = 8.0

# =====================================================================
#  WIND MODEL — calibrated for VVTS approach (SE Asian upper winds)
#  Positive headwind_kt = headwind (slows aircraft over ground)
# =====================================================================
WIND_LAYERS = [
    {'alt_min': 15000, 'alt_max': 18001, 'headwind_kt': 30, 'xwind_kt': 15},
    {'alt_min': 10000, 'alt_max': 15000, 'headwind_kt': 20, 'xwind_kt': 10},
    {'alt_min':  7000, 'alt_max': 10000, 'headwind_kt': 12, 'xwind_kt':  8},
    {'alt_min':  4000, 'alt_max':  7000, 'headwind_kt':  8, 'xwind_kt':  5},
    {'alt_min':     0, 'alt_max':  4000, 'headwind_kt':  5, 'xwind_kt':  3},
]

# =====================================================================
#  SPEED SCHEDULE — A320 FCOM + calibrated from ADS-B GS data
# =====================================================================
SPEED_SCHEDULE = [
    {'alt_min': 10000, 'alt_max': 18001, 'ias_kt': 280},
    {'alt_min':  6000, 'alt_max': 10000, 'ias_kt': 250},   # ICAO FL100
    {'alt_min':  4000, 'alt_max':  6000, 'ias_kt': 220},
    {'alt_min':  3000, 'alt_max':  4000, 'ias_kt': 180},
    {'alt_min':     0, 'alt_max':  3000, 'ias_kt': 160},
]

# =====================================================================
#  ATC EVENTS — calibrated from 17 real VVTS flights
#   4/17 had level-offs, primary hold FL090, vectoring ~6 NM extra
# =====================================================================
ATC_HOLD_ALT       = 9000
ATC_HOLD_DUR_SEC   = 75
ATC_VECTOR_EXTRA_NM = 6.0
ATC_VECTOR_HDG_OFF  = 30

# =====================================================================
#  DESCENT PARAMETERS
# =====================================================================
# CDO baseline (V17 compatible)
CDO_NW_VS   = -1500.0
CDO_NW_GS   = 280.0
CDO_NW_THR  = 0.20

# CDO realistic
CDO_VS      = -1200.0
CDO_THR_D   = 0.18

# SDA
SDA_LEVELS_BASE = [
    {'name': 'FL180', 'alt': 18000, 'dur': 90},
    {'name': 'FL140', 'alt': 14000, 'dur': 75},
    {'name': 'FL100', 'alt': 10000, 'dur': 60},
    {'name': 'FL070', 'alt':  7000, 'dur': 50},
    {'name': 'FL040', 'alt':  4000, 'dur': 40},
]
SDA_LEVELS_ATC = [
    {'name': 'FL180', 'alt': 18000, 'dur': 90,  'atc': False},
    {'name': 'FL140', 'alt': 14000, 'dur': 75,  'atc': False},
    {'name': 'FL100', 'alt': 10000, 'dur': 60,  'atc': False},
    {'name': 'FL090', 'alt':  9000, 'dur': 75,  'atc': True},
    {'name': 'FL070', 'alt':  7000, 'dur': 50,  'atc': False},
    {'name': 'FL040', 'alt':  4000, 'dur': 40,  'atc': False},
]

SDA_VS       = -1800.0
SDA_THR_LVL  = 0.50
SDA_THR_D    = 0.25

# =====================================================================
#  PROFILE COLOURS (for charts)
# =====================================================================
CLR = {
    'cdo_nw':  '#3498DB',   # blue
    'cdo_re':  '#1ABC9C',   # teal
    'sda_re':  '#E67E22',   # orange
    'sda_wc':  '#E74C3C',   # red
}


# =====================================================================
#  HELPER FUNCTIONS
# =====================================================================

def calc_pos(lat0, lon0, hdg_deg, dist_nm):
    R = 3440.065
    h = math.radians(hdg_deg)
    la = math.radians(lat0)
    lo = math.radians(lon0)
    d = dist_nm / R
    la2 = math.asin(math.sin(la)*math.cos(d) +
                    math.cos(la)*math.sin(d)*math.cos(h))
    lo2 = lo + math.atan2(math.sin(h)*math.sin(d)*math.cos(la),
                          math.cos(d) - math.sin(la)*math.sin(la2))
    return math.degrees(la2), math.degrees(lo2)


def ias_to_tas(ias, alt_ft):
    """IAS→TAS using ISA atmosphere."""
    alt_m = alt_ft * 0.3048
    T = max(216.65, 288.15 - 0.0065 * alt_m)
    sigma = (T / 288.15) ** 4.2561
    return ias / math.sqrt(sigma)


def get_ias(alt_ft):
    for s in SPEED_SCHEDULE:
        if s['alt_min'] <= alt_ft < s['alt_max']:
            return s['ias_kt']
    return 160


def get_wind(alt_ft):
    """Return (headwind, crosswind) in kt."""
    for w in WIND_LAYERS:
        if w['alt_min'] <= alt_ft < w['alt_max']:
            return w['headwind_kt'], w['xwind_kt']
    return 5, 3


def get_gs(alt_ft, use_wind=True, use_sched=True):
    """Ground speed from speed schedule, TAS conversion, and wind."""
    ias = get_ias(alt_ft) if use_sched else 280.0
    tas = ias_to_tas(ias, alt_ft) if use_sched else 280.0
    if not use_wind:
        return tas
    hw, xw = get_wind(alt_ft)
    gs = math.sqrt(max(0, tas**2 - xw**2)) - hw
    return max(100, gs)


def fuel_flow(alt_ft, throttle, ias):
    """Fuel flow (lbs/min) for two CFM56-5B engines."""
    base = 105.0
    thr_f = 0.30 + 0.70 * throttle
    alt_f = max(0.55, 1.0 - (alt_ft / 45000.0) * 0.35)
    spd_f = max(0.80, min(1.20, 0.85 + 0.003 * (ias - 200)))
    return base * thr_f * alt_f * spd_f


# =====================================================================
#  GENERIC PROFILE GENERATOR
# =====================================================================

def _estimate_start_dist(descent_rate, levels, use_wind, use_sched,
                         has_vectoring=False):
    """Estimate start distance by quick time integration."""
    alt = START_ALTITUDE_FT
    total_t = 0.0
    dt = 1.0

    if levels is not None:
        for lv in levels:
            total_t += lv['dur']
        cur = START_ALTITUDE_FT
        for i, lv in enumerate(levels):
            nxt = levels[i+1]['alt'] if i+1 < len(levels) else END_ALTITUDE_FT
            total_t += (cur - nxt) / abs(descent_rate) * 60
            cur = nxt
        if cur > END_ALTITUDE_FT:
            total_t += (cur - END_ALTITUDE_FT) / abs(descent_rate) * 60
    else:
        total_t = (START_ALTITUDE_FT - END_ALTITUDE_FT) / abs(descent_rate) * 60

    if has_vectoring:
        gs_v = get_gs(ATC_HOLD_ALT, use_wind, use_sched)
        total_t += ATC_VECTOR_EXTRA_NM / gs_v * 3600

    avg_gs = np.mean([get_gs(a, use_wind, use_sched)
                       for a in np.linspace(END_ALTITUDE_FT,
                                            START_ALTITUDE_FT, 30)])
    dist = avg_gs * (total_t / 3600.0)
    if has_vectoring:
        dist += ATC_VECTOR_EXTRA_NM * 0.15
    return END_DISTANCE_NM + dist


def generate_profile(label, descent_rate, levels, use_wind, use_sched,
                     throttle_d, throttle_l, has_vectoring=False):
    """
    Generate a descent profile.

    Parameters
    ----------
    label        : str   — profile name
    descent_rate : float — fpm (negative)
    levels       : list or None — SDA level-off definitions
    use_wind     : bool
    use_sched    : bool  — use speed schedule (else constant 280 kt)
    throttle_d   : float — throttle during descent
    throttle_l   : float — throttle during level flight
    has_vectoring: bool  — add vectoring segment at FL090
    """
    start_d = _estimate_start_dist(descent_rate, levels, use_wind, use_sched,
                                   has_vectoring)
    data = []
    alt = START_ALTITUDE_FT
    d2a = start_d
    t = 0.0
    dt = 1.0

    if levels is None:
        # ----- CDO: continuous descent -----
        while alt > END_ALTITUDE_FT and d2a > END_DISTANCE_NM:
            ias = get_ias(alt) if use_sched else 280.0
            tas = ias_to_tas(ias, alt) if use_sched else 280.0
            gs  = get_gs(alt, use_wind, use_sched)
            hw  = get_wind(alt)[0] if use_wind else 0.0

            alt += descent_rate * (dt / 60.0)
            alt = max(alt, END_ALTITUDE_FT)
            d2a -= gs * (dt / 3600.0)

            data.append({
                'time_sec': t, 'altitude_ft': alt,
                'distance_to_airport_nm': d2a,
                'throttle': throttle_d,
                'ias_kt': ias, 'tas_kt': tas, 'gs_kt': gs,
                'headwind_kt': hw,
                'segment': 'Descent',
                'is_level': False, 'is_atc': False,
                'atc_label': '',
                'vertical_speed_fpm': descent_rate,
            })
            t += dt
    else:
        # ----- SDA: stepped descent -----
        lvl_idx = 0
        phase = 'LEVEL'
        lvl_t = 0.0
        vec_on = False
        vec_rem = 0.0
        vec_done = False

        while alt > END_ALTITUDE_FT and d2a > END_DISTANCE_NM:
            ias = get_ias(alt) if use_sched else 280.0
            tas = ias_to_tas(ias, alt) if use_sched else 280.0
            gs  = get_gs(alt, use_wind, use_sched)
            hw  = get_wind(alt)[0] if use_wind else 0.0
            is_atc = False
            atc_lbl = ''

            if lvl_idx < len(levels):
                lv = levels[lvl_idx]
                seg = lv['name']
                lvl_dur = lv['dur']
                lv_atc = lv.get('atc', False)
            else:
                seg = 'Final'
                lvl_dur = 0
                lv_atc = False
                phase = 'DESCENT'

            # === vectoring state machine ===
            if vec_on:
                thr = throttle_l
                is_lv = True
                vs = 0.0
                is_atc = True
                atc_lbl = 'Vectoring'
                seg = 'FL090 Vec'
                dd = gs * (dt / 3600.0)
                vec_rem -= dd
                d2a -= dd * math.cos(math.radians(ATC_VECTOR_HDG_OFF))
                if vec_rem <= 0:
                    vec_on = False
                    phase = 'DESCENT'
                    lvl_t = 0.0
                    lvl_idx += 1
            elif phase == 'LEVEL':
                thr = throttle_l
                is_lv = True
                vs = 0.0
                lvl_t += dt
                if lv_atc:
                    is_atc = True
                    atc_lbl = 'ATC Hold'
                if lvl_t >= lvl_dur:
                    if lv_atc and has_vectoring and not vec_done:
                        vec_on = True
                        vec_rem = ATC_VECTOR_EXTRA_NM
                        vec_done = True
                    else:
                        phase = 'DESCENT'
                        lvl_t = 0.0
                d2a -= gs * (dt / 3600.0)
            else:
                alt += descent_rate * (dt / 60.0)
                vs = descent_rate
                thr = throttle_d
                is_lv = False

                nxt_i = lvl_idx + 1
                if nxt_i < len(levels):
                    nxt_a = levels[nxt_i]['alt']
                    if alt <= nxt_a:
                        alt = nxt_a
                        lvl_idx = nxt_i
                        phase = 'LEVEL'
                        lvl_t = 0.0
                else:
                    alt = max(alt, END_ALTITUDE_FT)
                d2a -= gs * (dt / 3600.0)

            data.append({
                'time_sec': t, 'altitude_ft': alt,
                'distance_to_airport_nm': d2a,
                'throttle': thr,
                'ias_kt': ias, 'tas_kt': tas, 'gs_kt': gs,
                'headwind_kt': hw,
                'segment': seg + (' Lvl' if is_lv else ' Des'),
                'is_level': is_lv, 'is_atc': is_atc,
                'atc_label': atc_lbl,
                'vertical_speed_fpm': vs if not vec_on and not is_lv else (0.0 if is_lv else vs),
            })
            t += dt

    return data, start_d


# =====================================================================
#  FUEL CALCULATION
# =====================================================================

def calc_fuel(profile):
    burned = 0.0
    prev_t = 0.0
    for p in profile:
        dt_s = p['time_sec'] - prev_t if prev_t > 0 else 0
        prev_t = p['time_sec']
        ff = fuel_flow(p['altitude_ft'], p['throttle'], p['ias_kt'])
        burned += ff * (dt_s / 60.0)
        p['fuel_burned_lbs'] = burned
        p['fuel_flow_lbsmin'] = ff
        p['remaining_fuel_lbs'] = INITIAL_FUEL_LBS - burned
    return profile


# =====================================================================
#  POSITION CALCULATION
# =====================================================================

def calc_positions(profile):
    approach_hdg = (RUNWAY_HEADING + 180) % 360
    for p in profile:
        lat, lon = calc_pos(AIRPORT_LAT, AIRPORT_LON, approach_hdg,
                            p['distance_to_airport_nm'])
        p['latitude'] = lat
        p['longitude'] = lon
    return profile


# =====================================================================
#  RUN ALL 4 PROFILES
# =====================================================================

def run_simulation():
    print("=" * 72)
    print("  A320 CDO vs SDA  —  V20  (Wind + ATC Events + Speed Schedule)")
    print("=" * 72)

    profiles = {}

    # 1. CDO No-Wind (V17 baseline)
    print("\n[1/4] CDO No-Wind (V17 baseline)...")
    p, sd = generate_profile('CDO No-Wind', CDO_NW_VS, None,
                             False, False, CDO_NW_THR, CDO_NW_THR)
    p = calc_fuel(p); p = calc_positions(p)
    profiles['cdo_nw'] = {'data': p, 'start_d': sd, 'label': 'CDO (V17 baseline)'}
    print(f"    Start {sd:.1f} NM | {p[-1]['time_sec']/60:.1f} min | "
          f"{p[-1]['fuel_burned_lbs']:.0f} lbs fuel")

    # 2. CDO Realistic (wind + speed schedule)
    print("[2/4] CDO Realistic (wind + speed schedule)...")
    p, sd = generate_profile('CDO Realistic', CDO_VS, None,
                             True, True, CDO_THR_D, CDO_THR_D)
    p = calc_fuel(p); p = calc_positions(p)
    profiles['cdo_re'] = {'data': p, 'start_d': sd, 'label': 'CDO (gió + tốc độ thực)'}
    print(f"    Start {sd:.1f} NM | {p[-1]['time_sec']/60:.1f} min | "
          f"{p[-1]['fuel_burned_lbs']:.0f} lbs fuel")

    # 3. SDA Realistic (wind + speed + ATC hold FL090)
    print("[3/4] SDA Realistic (wind + ATC hold FL090)...")
    p, sd = generate_profile('SDA Realistic', SDA_VS, SDA_LEVELS_ATC,
                             True, True, SDA_THR_D, SDA_THR_LVL)
    p = calc_fuel(p); p = calc_positions(p)
    profiles['sda_re'] = {'data': p, 'start_d': sd, 'label': 'SDA (gió + ATC hold)'}
    print(f"    Start {sd:.1f} NM | {p[-1]['time_sec']/60:.1f} min | "
          f"{p[-1]['fuel_burned_lbs']:.0f} lbs fuel")

    # 4. SDA Worst Case (wind + speed + ATC hold + vectoring)
    print("[4/4] SDA Worst Case (+ vectoring)...")
    p, sd = generate_profile('SDA Worst', SDA_VS, SDA_LEVELS_ATC,
                             True, True, SDA_THR_D, SDA_THR_LVL,
                             has_vectoring=True)
    p = calc_fuel(p); p = calc_positions(p)
    profiles['sda_wc'] = {'data': p, 'start_d': sd,
                          'label': 'SDA (gió + ATC + vectoring)'}
    print(f"    Start {sd:.1f} NM | {p[-1]['time_sec']/60:.1f} min | "
          f"{p[-1]['fuel_burned_lbs']:.0f} lbs fuel")

    # DataFrames
    dfs = {}
    for k, v in profiles.items():
        df = pd.DataFrame(v['data'])
        df['mode'] = k
        dfs[k] = df

    # Save CSV
    combined = pd.concat([df[df['time_sec'] % 3 == 0] for df in dfs.values()],
                         ignore_index=True)
    combined.to_csv('A320_CDO_SDA_Data_v20.csv', index=False)
    print("\n    Saved: A320_CDO_SDA_Data_v20.csv")

    return profiles, dfs


# =====================================================================
#  METRICS
# =====================================================================

def compute_metrics(profiles, dfs):
    m = {}
    for k in ['cdo_nw', 'cdo_re', 'sda_re', 'sda_wc']:
        df = dfs[k]
        m[f'{k}_time'] = df['time_sec'].max() / 60.0
        m[f'{k}_fuel'] = df['fuel_burned_lbs'].iloc[-1]
        m[f'{k}_dist'] = profiles[k]['start_d']
        m[f'{k}_avg_ff'] = df['fuel_flow_lbsmin'].mean()

    # Savings: CDO realistic vs SDA realistic
    m['save_re'] = (m['sda_re_fuel'] - m['cdo_re_fuel']) / m['sda_re_fuel'] * 100
    # Savings: CDO realistic vs SDA worst
    m['save_wc'] = (m['sda_wc_fuel'] - m['cdo_re_fuel']) / m['sda_wc_fuel'] * 100
    # Wind effect on CDO
    m['wind_fuel_delta'] = m['cdo_re_fuel'] - m['cdo_nw_fuel']
    return m


# =====================================================================
#  VISUALIZATION — 6-panel overview
# =====================================================================

def generate_charts(profiles, dfs, metrics):
    print("\n[CHARTS] Generating enhanced charts...")

    keys = ['cdo_nw', 'cdo_re', 'sda_re', 'sda_wc']
    labels = {k: profiles[k]['label'] for k in keys}
    colors = CLR
    lws = {'cdo_nw': 1.8, 'cdo_re': 2.5, 'sda_re': 2.5, 'sda_wc': 2.0}
    lsty = {'cdo_nw': '--', 'cdo_re': '-', 'sda_re': '-', 'sda_wc': ':'}

    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.patch.set_facecolor('white')
    fig.suptitle(
        'A320 CDO vs SDA — V20 (Wind + ATC Events + Speed Schedule)\n'
        f'CDO saves {metrics["save_re"]:.1f}% fuel (realistic) / '
        f'{metrics["save_wc"]:.1f}% (vs worst SDA)  |  '
        f'Wind adds {metrics["wind_fuel_delta"]:.0f} lbs to CDO',
        fontsize=13, fontweight='bold', y=0.99)

    # ---------- 1. Altitude vs Distance ----------
    ax = axes[0, 0]
    for k in keys:
        df = dfs[k]
        ax.plot(df['distance_to_airport_nm'], df['altitude_ft'],
                color=colors[k], lw=lws[k], ls=lsty[k],
                label=labels[k], alpha=0.9)
    for fl in [18000, 14000, 10000, 9000, 7000, 4000]:
        ax.axhline(y=fl, color='gray', ls='--', lw=0.4, alpha=0.4)
    ax.axvline(x=END_DISTANCE_NM, color='green', lw=1.5, alpha=0.4)
    ax.invert_xaxis(); ax.set_ylim(0, 20000)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(
        lambda x, _: f'{int(x):,}'))
    ax.set_xlabel('Khoảng cách đến sân bay (NM)')
    ax.set_ylabel('Độ cao (ft)')
    ax.set_title('1. Altitude Profile', fontweight='bold')
    ax.legend(fontsize=7, loc='upper right')
    ax.grid(True, alpha=0.15)

    # ---------- 2. Ground Speed ----------
    ax = axes[0, 1]
    for k in keys:
        df = dfs[k]
        ax.plot(df['distance_to_airport_nm'], df['gs_kt'],
                color=colors[k], lw=lws[k], ls=lsty[k],
                label=labels[k], alpha=0.85)
    ax.axhline(y=250, color='#E67E22', ls='--', lw=0.8, alpha=0.5)
    ax.text(10, 253, 'IAS 250 kt (FL100)', fontsize=7, color='#E67E22')
    ax.invert_xaxis()
    ax.set_xlabel('Khoảng cách đến sân bay (NM)')
    ax.set_ylabel('Ground Speed (kt)')
    ax.set_title('2. Ground Speed Profile', fontweight='bold')
    ax.legend(fontsize=7, loc='upper right')
    ax.grid(True, alpha=0.15)

    # ---------- 3. Vertical Speed ----------
    ax = axes[0, 2]
    for k in keys:
        df = dfs[k]
        ax.plot(df['time_sec']/60, df['vertical_speed_fpm'],
                color=colors[k], lw=lws[k], ls=lsty[k],
                label=labels[k], alpha=0.85)
    ax.axhline(y=0, color='#2C3E50', lw=0.8, alpha=0.4)
    ax.axhspan(-200, 200, alpha=0.06, color='#27AE60')
    ax.set_xlabel('Thời gian (phút)')
    ax.set_ylabel('Vertical Speed (fpm)')
    ax.set_title('3. Vertical Speed', fontweight='bold')
    ax.legend(fontsize=7, loc='lower left')
    ax.grid(True, alpha=0.15)

    # ---------- 4. Wind & TAS/GS ----------
    ax = axes[1, 0]
    alt_range = np.linspace(END_ALTITUDE_FT, START_ALTITUDE_FT, 200)
    hw_arr  = [get_wind(a)[0] for a in alt_range]
    tas_arr = [ias_to_tas(get_ias(a), a) for a in alt_range]
    gs_arr  = [get_gs(a, True, True) for a in alt_range]
    ias_arr = [get_ias(a) for a in alt_range]

    ax.plot(tas_arr, alt_range, color='#8E44AD', lw=2, label='TAS')
    ax.plot(gs_arr,  alt_range, color='#2980B9', lw=2, label='GS (TAS−wind)')
    ax.plot(ias_arr, alt_range, color='#27AE60', lw=1.5, ls='--', label='IAS schedule')
    ax2 = ax.twiny()
    ax2.plot(hw_arr, alt_range, color='#E74C3C', lw=1.8, ls=':', label='Headwind')
    ax2.set_xlabel('Headwind (kt)', color='#E74C3C', fontsize=9)
    ax2.tick_params(axis='x', labelcolor='#E74C3C', labelsize=8)
    ax.set_xlabel('Speed (kt)')
    ax.set_ylabel('Altitude (ft)')
    ax.set_title('4. Wind Model & Speed Profile', fontweight='bold')
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(
        lambda x, _: f'{int(x):,}'))
    lines1, lab1 = ax.get_legend_handles_labels()
    lines2, lab2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, lab1 + lab2, fontsize=7, loc='lower right')
    ax.grid(True, alpha=0.15)

    # ---------- 5. Cumulative Fuel ----------
    ax = axes[1, 1]
    for k in keys:
        df = dfs[k]
        ax.plot(df['time_sec']/60, df['fuel_burned_lbs'],
                color=colors[k], lw=lws[k], ls=lsty[k],
                label=f"{labels[k]} ({df['fuel_burned_lbs'].iloc[-1]:.0f} lbs)",
                alpha=0.9)
    ax.set_xlabel('Thời gian (phút)')
    ax.set_ylabel('Nhiên liệu đã tiêu thụ (lbs)')
    ax.set_title(f'5. Fuel — CDO saves {metrics["save_re"]:.1f}%',
                 fontweight='bold')
    ax.legend(fontsize=7, loc='upper left')
    ax.grid(True, alpha=0.15)

    # ---------- 6. Summary table ----------
    ax = axes[1, 2]
    ax.axis('off')
    tbl = [
        ['Thông số', 'CDO\n(V17)', 'CDO\n(thực tế)', 'SDA\n(thực tế)',
         'SDA\n(worst)'],
        ['Kh.cách (NM)',
         f"{metrics['cdo_nw_dist']:.1f}", f"{metrics['cdo_re_dist']:.1f}",
         f"{metrics['sda_re_dist']:.1f}", f"{metrics['sda_wc_dist']:.1f}"],
        ['T.gian (phút)',
         f"{metrics['cdo_nw_time']:.1f}", f"{metrics['cdo_re_time']:.1f}",
         f"{metrics['sda_re_time']:.1f}", f"{metrics['sda_wc_time']:.1f}"],
        ['Nhiên liệu (lbs)',
         f"{metrics['cdo_nw_fuel']:.0f}", f"{metrics['cdo_re_fuel']:.0f}",
         f"{metrics['sda_re_fuel']:.0f}", f"{metrics['sda_wc_fuel']:.0f}"],
        ['TB fuel flow',
         f"{metrics['cdo_nw_avg_ff']:.1f}", f"{metrics['cdo_re_avg_ff']:.1f}",
         f"{metrics['sda_re_avg_ff']:.1f}", f"{metrics['sda_wc_avg_ff']:.1f}"],
        ['Tiết kiệm vs SDA',
         '—', f"{metrics['save_re']:.1f}%",
         '(cơ sở)', f"(cơ sở worst)"],
    ]
    cc = []
    for i in range(len(tbl)):
        if i == 0:
            cc.append(['#2C3E50'] * 5)
        elif i % 2 == 1:
            cc.append(['#EBF5FB','#D6EAF8','#D1F2EB','#FDEBD0','#FADBD8'])
        else:
            cc.append(['#F8F9F9','#EBF5FB','#E8F8F5','#FEF9E7','#F9EBEA'])
    table = ax.table(cellText=tbl, cellColours=cc, loc='center',
                     cellLoc='center')
    table.auto_set_font_size(False); table.set_fontsize(8.5)
    table.scale(1, 1.7)
    for j in range(5):
        table[0, j].set_text_props(color='white', fontweight='bold')
    ax.set_title('6. Bảng so sánh V20', fontweight='bold', pad=15)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig('A320_CDO_SDA_Comparison_v20.png', dpi=300, bbox_inches='tight')
    print("    Saved: A320_CDO_SDA_Comparison_v20.png")
    plt.close()


# =====================================================================
#  KML — COMBINED STATIC
# =====================================================================

def generate_combined_kml(profiles, dfs, metrics):
    print("[KML] Generating combined KML...")
    approach_hdg = (RUNWAY_HEADING + 180) % 360

    kml_colors = {
        'cdo_nw': 'ffDB9834',  # blue (AABBGGRR)
        'cdo_re': 'ff9CBC1A',  # teal
        'sda_re': 'ff227EE6',  # orange
        'sda_wc': 'ff3C4CE7',  # red
    }
    kml_names = {
        'cdo_nw': 'CDO V17 baseline',
        'cdo_re': 'CDO Realistic (Wind)',
        'sda_re': 'SDA Realistic (Wind+ATC)',
        'sda_wc': 'SDA Worst (Wind+ATC+Vec)',
    }

    kml = f'''<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2">
  <Document>
    <name>A320 CDO vs SDA — V20 (4 profiles)</name>
    <description>Wind + ATC Events | CDO saves {metrics["save_re"]:.1f}% fuel</description>
    <open>1</open>
'''
    # Styles
    for k, c in kml_colors.items():
        kml += f'''    <Style id="{k}Path">
      <LineStyle><color>{c}</color><width>4</width></LineStyle>
    </Style>
'''
    # Airport style
    kml += '''    <Style id="airport">
      <IconStyle><scale>2.0</scale>
        <Icon><href>http://maps.google.com/mapfiles/kml/shapes/airports.png</href></Icon>
      </IconStyle>
      <LabelStyle><scale>1.3</scale></LabelStyle>
    </Style>
    <Style id="startPt">
      <IconStyle><color>ff00ff00</color><scale>1.2</scale>
        <Icon><href>http://maps.google.com/mapfiles/kml/paddle/go.png</href></Icon>
      </IconStyle>
    </Style>
    <Style id="atcPt">
      <IconStyle><color>ff0000ff</color><scale>1.0</scale>
        <Icon><href>http://maps.google.com/mapfiles/kml/shapes/caution.png</href></Icon>
      </IconStyle>
      <LabelStyle><scale>0.9</scale></LabelStyle>
    </Style>
'''
    # Airport placemark
    kml += f'''    <Placemark>
      <name>VVTS — Tan Son Nhat Airport</name>
      <styleUrl>#airport</styleUrl>
      <Point><coordinates>{AIRPORT_LON},{AIRPORT_LAT},10</coordinates></Point>
    </Placemark>
'''
    # Runway centerline
    kml += '    <Placemark><name>Runway 25L Centerline</name>\n'
    kml += '      <LineString><altitudeMode>clampToGround</altitudeMode>\n'
    kml += '        <coordinates>\n'
    for d in range(0, 11):
        la = AIRPORT_LAT + d * math.cos(math.radians(approach_hdg)) / 60.0
        lo = AIRPORT_LON + d * math.sin(math.radians(approach_hdg)) / (
            60.0 * math.cos(math.radians(AIRPORT_LAT)))
        kml += f'          {lo},{la},0\n'
    kml += '        </coordinates>\n      </LineString>\n    </Placemark>\n'

    # Each profile as a folder
    for k in ['cdo_nw', 'cdo_re', 'sda_re', 'sda_wc']:
        df = dfs[k]
        sampled = df[df['time_sec'] % 3 == 0]
        sd = profiles[k]['start_d']
        fuel = df['fuel_burned_lbs'].iloc[-1]

        kml += f'    <Folder>\n      <name>{kml_names[k]}</name>\n'
        kml += f'      <Placemark>\n        <name>{kml_names[k]} Path</name>\n'
        kml += f'        <description>{kml_names[k]}: {sd:.0f} NM, '
        kml += f'{fuel:.0f} lbs fuel</description>\n'
        kml += f'        <styleUrl>#{k}Path</styleUrl>\n'
        kml += '        <LineString>\n'
        kml += '          <altitudeMode>absolute</altitudeMode>\n'
        kml += '          <coordinates>\n'
        for _, r in sampled.iterrows():
            am = r['altitude_ft'] * 0.3048
            kml += f'            {r["longitude"]},{r["latitude"]},{am:.1f}\n'
        kml += '          </coordinates>\n        </LineString>\n'
        kml += '      </Placemark>\n'

        # Start point
        r0 = sampled.iloc[0]
        kml += f'      <Placemark>\n        <name>{kml_names[k]} Start</name>\n'
        kml += '        <styleUrl>#startPt</styleUrl>\n'
        kml += '        <Point><altitudeMode>absolute</altitudeMode>\n'
        kml += f'          <coordinates>{r0["longitude"]},{r0["latitude"]},'
        kml += f'{r0["altitude_ft"]*0.3048:.1f}</coordinates>\n'
        kml += '        </Point>\n      </Placemark>\n'

        # ATC event markers
        atc_pts = sampled[sampled['is_atc']]
        if len(atc_pts) > 0:
            first_atc = atc_pts.iloc[0]
            kml += f'      <Placemark>\n'
            kml += f'        <name>ATC: {first_atc["atc_label"]}</name>\n'
            kml += '        <styleUrl>#atcPt</styleUrl>\n'
            kml += '        <Point><altitudeMode>absolute</altitudeMode>\n'
            kml += f'          <coordinates>{first_atc["longitude"]},'
            kml += f'{first_atc["latitude"]},'
            kml += f'{first_atc["altitude_ft"]*0.3048:.1f}</coordinates>\n'
            kml += '        </Point>\n      </Placemark>\n'

        kml += '    </Folder>\n'

    kml += '  </Document>\n</kml>'

    fname = 'VVTS_CDO_SDA_Combined_v20.kml'
    with open(fname, 'w', encoding='utf-8') as f:
        f.write(kml)
    print(f"    Saved: {fname}")


# =====================================================================
#  KML — ANIMATED (gx:Track)
# =====================================================================

def generate_animated_kml(profiles, dfs, metrics):
    print("[KML] Generating animated KML...")
    base_time = datetime(2026, 3, 31, 10, 0, 0)
    t_int = 5  # seconds between keyframes

    kml_colors_icon = {
        'cdo_re': ('ffCC9B1A', 'CDO Aircraft'),
        'sda_re': ('ff227EE6', 'SDA Aircraft'),
        'sda_wc': ('ff3C4CE7', 'SDA Worst Aircraft'),
    }
    kml_colors_trail = {
        'cdo_re': 'aa9CBC1A',
        'sda_re': 'aa227EE6',
        'sda_wc': 'aa3C4CE7',
    }

    kml = f'''<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2"
     xmlns:gx="http://www.google.com/kml/ext/2.2">
  <Document>
    <name>A320 V20 — Animated Flight (CDO vs SDA)</name>
    <description>CDO saves {metrics["save_re"]:.1f}% fuel | Wind + ATC</description>
    <open>1</open>
'''
    # Styles
    for k, (c, nm) in kml_colors_icon.items():
        kml += f'''    <Style id="{k}Ac">
      <IconStyle><color>{c}</color><scale>2.5</scale>
        <Icon><href>http://maps.google.com/mapfiles/kml/shapes/airports.png</href></Icon>
      </IconStyle>
      <LineStyle><color>{kml_colors_trail[k]}</color><width>3</width></LineStyle>
      <LabelStyle><scale>1.1</scale></LabelStyle>
    </Style>
'''
    # Airport
    kml += f'''    <Style id="apt">
      <IconStyle><color>ff00ffff</color><scale>3</scale>
        <Icon><href>http://maps.google.com/mapfiles/kml/shapes/target.png</href></Icon>
      </IconStyle>
    </Style>
    <Placemark><name>VVTS</name><styleUrl>#apt</styleUrl>
      <Point><coordinates>{AIRPORT_LON},{AIRPORT_LAT},10</coordinates></Point>
    </Placemark>
'''
    # Static reference paths
    kml += '    <Folder><name>Reference Paths</name>\n'
    for k in ['cdo_re', 'sda_re', 'sda_wc']:
        df = dfs[k][dfs[k]['time_sec'] % 3 == 0]
        kml += f'      <Placemark><name>{profiles[k]["label"]}</name>\n'
        kml += f'        <Style><LineStyle><color>{kml_colors_trail[k]}</color>'
        kml += '<width>2</width></LineStyle></Style>\n'
        kml += '        <LineString><altitudeMode>absolute</altitudeMode>\n'
        kml += '          <coordinates>\n'
        for _, r in df.iterrows():
            kml += f'            {r["longitude"]},{r["latitude"]},'
            kml += f'{r["altitude_ft"]*0.3048:.1f}\n'
        kml += '          </coordinates>\n        </LineString>\n'
        kml += '      </Placemark>\n'
    kml += '    </Folder>\n'

    # Animated tracks
    kml += '    <Folder><name>Animated Aircraft</name>\n'
    for k in ['cdo_re', 'sda_re', 'sda_wc']:
        df = dfs[k][dfs[k]['time_sec'] % 3 == 0].reset_index(drop=True)
        nm = profiles[k]['label']
        kml += f'      <Placemark>\n        <name>{nm}</name>\n'
        kml += f'        <styleUrl>#{k}Ac</styleUrl>\n'
        kml += '        <gx:Track>\n'
        for i in range(len(df)):
            tp = base_time + timedelta(seconds=i * t_int)
            kml += f'          <when>{tp.strftime("%Y-%m-%dT%H:%M:%SZ")}</when>\n'
        for _, r in df.iterrows():
            am = r['altitude_ft'] * 0.3048
            kml += f'          <gx:coord>{r["longitude"]} {r["latitude"]} '
            kml += f'{am:.1f}</gx:coord>\n'
        kml += '          <altitudeMode>absolute</altitudeMode>\n'
        kml += '        </gx:Track>\n      </Placemark>\n'
    kml += '    </Folder>\n'

    kml += '  </Document>\n</kml>'

    fname = 'VVTS_CDO_SDA_Animated_v20.kml'
    with open(fname, 'w', encoding='utf-8') as f:
        f.write(kml)
    print(f"    Saved: {fname}")


# =====================================================================
#  PRINT SUMMARY
# =====================================================================

def print_summary(profiles, metrics):
    print("\n" + "=" * 72)
    print("  KET QUA SO SANH V20 -- Wind + ATC Events")
    print("=" * 72)

    hdr = f"\n{'Metric':<28} {'CDO(V17)':<13} {'CDO(real)':<13} " \
          f"{'SDA(real)':<13} {'SDA(worst)':<13}"
    print(hdr)
    print("-" * 72)

    rows = [
        ('Start Distance (NM)',
         f"{metrics['cdo_nw_dist']:.1f}", f"{metrics['cdo_re_dist']:.1f}",
         f"{metrics['sda_re_dist']:.1f}", f"{metrics['sda_wc_dist']:.1f}"),
        ('Flight Time (min)',
         f"{metrics['cdo_nw_time']:.1f}", f"{metrics['cdo_re_time']:.1f}",
         f"{metrics['sda_re_time']:.1f}", f"{metrics['sda_wc_time']:.1f}"),
        ('Fuel Burned (lbs)',
         f"{metrics['cdo_nw_fuel']:.0f}", f"{metrics['cdo_re_fuel']:.0f}",
         f"{metrics['sda_re_fuel']:.0f}", f"{metrics['sda_wc_fuel']:.0f}"),
        ('Avg Fuel Flow (lbs/min)',
         f"{metrics['cdo_nw_avg_ff']:.1f}", f"{metrics['cdo_re_avg_ff']:.1f}",
         f"{metrics['sda_re_avg_ff']:.1f}", f"{metrics['sda_wc_avg_ff']:.1f}"),
    ]
    for name, *vals in rows:
        print(f"{name:<28} {vals[0]:<13} {vals[1]:<13} "
              f"{vals[2]:<13} {vals[3]:<13}")

    print(f"\n{'Fuel Savings':<28} {'—':<13} "
          f"{metrics['save_re']:.1f}% vs SDA  {metrics['save_wc']:.1f}% vs worst")
    print(f"{'Wind adds to CDO':<28} {metrics['wind_fuel_delta']:.0f} lbs "
          f"({metrics['wind_fuel_delta']/metrics['cdo_nw_fuel']*100:.1f}%)")

    print("\n" + "=" * 72)
    print("KEY INSIGHTS (V20):")
    print(f"  [*] Wind increases CDO fuel by "
          f"{metrics['wind_fuel_delta']:.0f} lbs "
          f"({metrics['wind_fuel_delta']/metrics['cdo_nw_fuel']*100:.1f}%)")
    print(f"  [*] CDO realistic still saves {metrics['save_re']:.1f}% "
          f"fuel vs SDA realistic")
    print(f"  [*] ATC vectoring makes SDA {metrics['sda_wc_fuel']-metrics['sda_re_fuel']:.0f} "
          f"lbs worse")
    print(f"  [*] CDO saves {metrics['save_wc']:.1f}% vs worst-case SDA")
    print("=" * 72)

    # Save summary
    with open('A320_CDO_SDA_Summary_v20.txt', 'w', encoding='utf-8') as f:
        f.write("A320 CDO vs SDA Simulation Summary (V20)\n")
        f.write("Wind + ATC Events + Speed Schedule\n")
        f.write("=" * 50 + "\n\n")
        for name, *vals in rows:
            f.write(f"{name}: CDO(V17)={vals[0]}, CDO(real)={vals[1]}, "
                    f"SDA(real)={vals[2]}, SDA(worst)={vals[3]}\n")
        f.write(f"\nFuel Savings CDO vs SDA: {metrics['save_re']:.1f}%\n")
        f.write(f"Fuel Savings CDO vs Worst SDA: {metrics['save_wc']:.1f}%\n")
        f.write(f"Wind effect on CDO: +{metrics['wind_fuel_delta']:.0f} lbs\n")
    print("    Saved: A320_CDO_SDA_Summary_v20.txt")


# =====================================================================
#  SENSITIVITY ANALYSIS — CDO Parameter Optimization
# =====================================================================

def _run_cdo_sim(tod_nm, vs_fpm, headwind_override=None):
    """
    Run a single CDO simulation with given TOD distance, vertical speed,
    and optional headwind override.
    Returns total fuel burned (lbs) and the full profile list.
    """
    dt = 1.0
    alt = START_ALTITUDE_FT
    d2a = tod_nm
    t = 0.0
    burned = 0.0

    while d2a > END_DISTANCE_NM:
        if alt <= END_ALTITUDE_FT:
            alt = END_ALTITUDE_FT
            vs_eff = 0.0
            thr = SDA_THR_LVL  # level flight thrust needed at 2000 ft
        else:
            vs_eff = vs_fpm
            thr = CDO_THR_D

        ias = get_ias(alt)
        tas = ias_to_tas(ias, alt)

        if headwind_override is not None:
            # uniform headwind, no crosswind
            gs = max(100, tas - headwind_override)
        else:
            gs = get_gs(alt, True, True)

        alt += vs_eff * (dt / 60.0)
        d2a -= gs * (dt / 3600.0)

        ff = fuel_flow(alt, thr, ias)
        burned += ff * (dt / 60.0)
        t += dt

    # Physical penalty: if aircraft arrives over airport significantly higher than END_ALTITUDE_FT
    # it must perform additional orbits/descent
    if alt > END_ALTITUDE_FT + 100:
        extra_time = (alt - END_ALTITUDE_FT) / 1000.0  # assume -1000fpm orbit descent
        burned += fuel_flow(END_ALTITUDE_FT, SDA_THR_LVL, 160) * extra_time

    return burned, []


def run_sensitivity_analysis():
    """Sensitivity analysis for TOD distance, VS rate, and headwind."""
    print("\n" + "=" * 72)
    print("  CDO PARAMETER OPTIMIZATION — Sensitivity Analysis")
    print("=" * 72)

    csv_rows = []  # for combined CSV output

    # ------------------------------------------------------------------
    # 1. TOD Distance sweep
    # ------------------------------------------------------------------
    print("\n[OPT 1/3] Sweeping TOD distance (57–85 NM)...")
    tod_range = np.arange(57, 86, 2)
    tod_fuel = []
    tod_alt = START_ALTITUDE_FT
    penalty_grad_factor = 10.0
    
    for tod in tod_range:
        fb, _ = _run_cdo_sim(tod_nm=tod, vs_fpm=CDO_VS)
        
        # User defined constraint
        gradient = tod_alt / tod
        if gradient > 318:
            fb += penalty_grad_factor * (gradient - 318)
            
        tod_fuel.append(fb)
        csv_rows.append({
            'tod_nm': tod, 'vs_fpm': CDO_VS,
            'headwind_kt': 'default', 'fuel_lbs': round(fb, 1)
        })
    tod_fuel = np.array(tod_fuel)
    opt_tod_idx = np.argmin(tod_fuel)
    opt_tod = tod_range[opt_tod_idx]
    opt_tod_fuel = tod_fuel[opt_tod_idx]

    # ------------------------------------------------------------------
    # 2. Vertical Speed sweep
    # ------------------------------------------------------------------
    print("[OPT 2/3] Sweeping VS rate (-700 to -1500 fpm)...")
    vs_range = np.arange(-700, -1501, -50)
    vs_fuel = []
    penalty_vs_factor = 2.0
    
    for vs in vs_range:
        fb, _ = _run_cdo_sim(tod_nm=opt_tod, vs_fpm=vs)
        
        # User defined constraint
        if vs < -1400:
            fb += penalty_vs_factor * abs(vs + 1400)
            
        vs_fuel.append(fb)
        csv_rows.append({
            'tod_nm': opt_tod, 'vs_fpm': vs,
            'headwind_kt': 'default', 'fuel_lbs': round(fb, 1)
        })
    vs_fuel = np.array(vs_fuel)
    opt_vs_idx = np.argmin(vs_fuel)
    opt_vs = vs_range[opt_vs_idx]
    opt_vs_fuel = vs_fuel[opt_vs_idx]

    # ------------------------------------------------------------------
    # 3. Headwind sweep
    # ------------------------------------------------------------------
    print("[OPT 3/3] Sweeping headwind (0–40 kt, step 5)...")
    hw_range = np.arange(0, 41, 5)
    # baseline: no wind
    baseline_fuel, _ = _run_cdo_sim(tod_nm=opt_tod, vs_fpm=opt_vs,
                                     headwind_override=0)
    hw_penalty = []
    for hw in hw_range:
        fb, _ = _run_cdo_sim(tod_nm=opt_tod, vs_fpm=opt_vs,
                              headwind_override=hw)
        hw_penalty.append(fb - baseline_fuel)
        csv_rows.append({
            'tod_nm': opt_tod, 'vs_fpm': opt_vs,
            'headwind_kt': hw, 'fuel_lbs': round(fb, 1)
        })
    hw_penalty = np.array(hw_penalty)

    # Fuel penalty per 10 kt headwind (linear regression slope)
    from numpy.polynomial.polynomial import polyfit
    coefs = polyfit(hw_range, hw_penalty, 1)
    penalty_per_10kt = coefs[1] * 10

    # ------------------------------------------------------------------
    # 4. 2D Heatmap Sweep (TOD x VS)
    # ------------------------------------------------------------------
    print("[OPT 4/4] Sweeping 2D Heatmap (TOD x VS)...")
    hm_tod = np.arange(57, 86, 2)
    hm_vs  = np.arange(-700, -1501, -100)
    Z = np.zeros((len(hm_vs), len(hm_tod)))
    
    for i, vs in enumerate(hm_vs):
        for j, tod in enumerate(hm_tod):
            fb, _ = _run_cdo_sim(tod_nm=tod, vs_fpm=vs)
            
            # User defined constraints matching 1D sweeps
            gradient = START_ALTITUDE_FT / tod
            if gradient > 318:
                fb += 10.0 * (gradient - 318)
            if vs < -1400:
                fb += 2.0 * abs(vs + 1400)
            
            Z[i, j] = fb

    min_idx = np.unravel_index(np.argmin(Z), Z.shape)
    opt_hm_vs = hm_vs[min_idx[0]]
    opt_hm_tod = hm_tod[min_idx[1]]
    opt_hm_fuel = Z[min_idx]

    # ------------------------------------------------------------------
    # Save CSV
    # ------------------------------------------------------------------
    csv_df = pd.DataFrame(csv_rows)
    csv_df.to_csv('A320_Optimization_Data_v20.csv', index=False)
    print("\n    Saved: A320_Optimization_Data_v20.csv")

    # ------------------------------------------------------------------
    # Console output
    # ------------------------------------------------------------------
    print(f"\n{'-'*50}")
    print(f"  Optimal TOD distance : {opt_tod} NM  (fuel = {opt_tod_fuel:.0f} lbs)")
    print(f"  Optimal VS rate      : {opt_vs} fpm  (fuel = {opt_vs_fuel:.0f} lbs)")
    print(f"  Fuel penalty / 10 kt : +{penalty_per_10kt:.0f} lbs per 10 kt headwind")
    print(f"{'-'*50}")

    # ------------------------------------------------------------------
    # FIGURE — 2 row × 2 cols
    # ------------------------------------------------------------------
    print("\n[CHART] Generating optimization figure...")
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    fig.patch.set_facecolor('white')
    fig.suptitle('CDO Parameter Optimization — A320 Approach VVTS',
                 fontsize=14, fontweight='bold', y=0.98)

    ax1 = axes[0, 0]
    ax2 = axes[0, 1]
    ax3 = axes[1, 0]
    ax4 = axes[1, 1]

    # ---- Panel 1: TOD Distance ----
    ax1.plot(tod_range, tod_fuel, 'o-', color='#2980B9', lw=2,
             markersize=7, markerfacecolor='#3498DB', markeredgecolor='white',
             markeredgewidth=1.5, label='CDO fuel burned')
    ax1.plot(opt_tod, opt_tod_fuel, '*', color='#E74C3C', markersize=18,
             zorder=5, label=f'Optimal: {opt_tod} NM ({opt_tod_fuel:.0f} lbs)')
    # ADS-B actual mean line & percentile region
    ax1.axvspan(60, 70, color='#27AE60', alpha=0.15, label='Vùng vận hành thực tế VVTS (P25–P75)')
    ax1.axvline(x=64.3, color='#27AE60', lw=2, ls='--', alpha=0.8)
    ax1.annotate('Thực tế TB: 64.3 NM', xy=(64.3, ax1.get_ylim()[0]),
                 xytext=(64.3 + 1.5, opt_tod_fuel + (tod_fuel.max()-tod_fuel.min())*0.15),
                 fontsize=9, fontweight='bold', color='#27AE60',
                 arrowprops=dict(arrowstyle='->', color='#27AE60', lw=1.5))
    ax1.set_xlabel('TOD Distance (NM)', fontsize=11)
    ax1.set_ylabel('Fuel Burned (lbs)', fontsize=11)
    ax1.set_title('(a) TOD Distance Sensitivity', fontweight='bold')
    ax1.legend(fontsize=8, loc='upper right')
    ax1.grid(True, alpha=0.2)
    ax1.fill_between(tod_range, tod_fuel, tod_fuel.max(),
                     alpha=0.06, color='#2980B9')

    # ---- Panel 2: VS Rate ----
    ax2.plot(vs_range, vs_fuel, 's-', color='#8E44AD', lw=2,
             markersize=7, markerfacecolor='#9B59B6', markeredgecolor='white',
             markeredgewidth=1.5, label='CDO fuel burned')
    ax2.plot(opt_vs, opt_vs_fuel, '*', color='#E74C3C', markersize=18,
             zorder=5, label=f'Optimal: {opt_vs} fpm ({opt_vs_fuel:.0f} lbs)')
    # ADS-B actual mean line
    ax2.axvline(x=-931, color='#27AE60', lw=2, ls='--', alpha=0.8)
    ax2.annotate('Thực tế TB: -931 fpm', xy=(-931, ax2.get_ylim()[0]),
                 xytext=(-931 - 120, opt_vs_fuel + (vs_fuel.max()-vs_fuel.min())*0.15),
                 fontsize=9, fontweight='bold', color='#27AE60',
                 arrowprops=dict(arrowstyle='->', color='#27AE60', lw=1.5))
    ax2.set_xlabel('Vertical Speed (fpm)', fontsize=11)
    ax2.set_ylabel('Fuel Burned (lbs)', fontsize=11)
    ax2.set_title('(b) Vertical Speed Sensitivity', fontweight='bold')
    ax2.legend(fontsize=8, loc='upper right')
    ax2.grid(True, alpha=0.2)
    ax2.fill_between(vs_range, vs_fuel, vs_fuel.max(),
                     alpha=0.06, color='#8E44AD')

    # ---- Panel 3: Headwind ----
    ax3.plot(hw_range, hw_penalty, 'D-', color='#E67E22', lw=2,
             markersize=7, markerfacecolor='#F39C12', markeredgecolor='white',
             markeredgewidth=1.5, label='Fuel penalty vs no wind')
    # Mark hw = 20 kt (V20 default)
    idx20 = np.where(hw_range == 20)[0]
    if len(idx20) > 0:
        ax3.plot(20, hw_penalty[idx20[0]], '*', color='#E74C3C',
                 markersize=18, zorder=5,
                 label=f'V20 mặc định: 20 kt (+{hw_penalty[idx20[0]]:.0f} lbs)')
    # Linear trend line
    hw_fit = np.polyval(np.polyfit(hw_range, hw_penalty, 1), hw_range)
    ax3.plot(hw_range, hw_fit, '--', color='#C0392B', lw=1.2, alpha=0.6,
             label=f'Trend: +{penalty_per_10kt:.0f} lbs / 10 kt')
    ax3.set_xlabel('Headwind (kt)', fontsize=11)
    ax3.set_ylabel('Fuel Penalty (lbs vs. no-wind)', fontsize=11)
    ax3.set_title('(c) Headwind Sensitivity', fontweight='bold')
    ax3.legend(fontsize=8, loc='upper left')
    ax3.grid(True, alpha=0.2)
    ax3.fill_between(hw_range, 0, hw_penalty, alpha=0.08, color='#E67E22')

    # ---- Panel 4: 2D Heatmap Optimization ----
    X, Y = np.meshgrid(hm_tod, hm_vs)
    cf = ax4.contourf(X, Y, Z, levels=50, cmap='RdYlGn_r')
    
    # contour lines every 20 lbs
    z_min = np.floor(Z.min() / 20) * 20
    z_max = np.ceil(Z.max() / 20) * 20
    levels_line = np.arange(z_min, z_max + 1, 20)
    cs = ax4.contour(X, Y, Z, levels=levels_line, colors='black', linewidths=0.5, alpha=0.5)
    ax4.clabel(cs, inline=True, fontsize=8, fmt='%.0f', colors='black')
    
    # Mark optimal point
    ax4.plot(opt_hm_tod, opt_hm_vs, '*', color='white', markersize=20, 
             markeredgecolor='black', markeredgewidth=1, label=f'Optimal sim ({opt_hm_fuel:.0f} lbs)')
    
    # Mark ADS-B actual mean
    ax4.plot(64.3, -931, '*', color='red', markersize=20,
             markeredgecolor='white', markeredgewidth=1.5, label='Thực tế TB (ADS-B)')
             
    plt.colorbar(cf, ax=ax4, label='Fuel Burned (lbs)')
    ax4.set_xlabel('TOD Distance (NM)', fontsize=11)
    ax4.set_ylabel('Vertical Speed (fpm)', fontsize=11)
    ax4.set_title('(d) 2D Optimization Space', fontweight='bold')
    ax4.legend(fontsize=8, loc='upper right')
    ax4.grid(True, alpha=0.2, color='white')

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig('A320_CDO_Optimization_v20.png', dpi=300, bbox_inches='tight')
    print("    Saved: A320_CDO_Optimization_v20.png")
    plt.close()

    print("\n  Sensitivity Analysis COMPLETE!")
    return {
        'opt_tod': opt_tod, 'opt_tod_fuel': opt_tod_fuel,
        'opt_vs': opt_vs, 'opt_vs_fuel': opt_vs_fuel,
        'penalty_per_10kt': penalty_per_10kt,
    }


# =====================================================================
#  MAIN
# =====================================================================

if __name__ == "__main__":
    profiles, dfs = run_simulation()
    metrics = compute_metrics(profiles, dfs)
    generate_charts(profiles, dfs, metrics)
    generate_combined_kml(profiles, dfs, metrics)
    generate_animated_kml(profiles, dfs, metrics)
    print_summary(profiles, metrics)

    # --- V19: Sensitivity Analysis (optimization) ---
    opt_results = run_sensitivity_analysis()

    print("\n" + "=" * 72)
    print("  V20 SIMULATION + OPTIMIZATION COMPLETE!")
    print("=" * 72)
    print("\nOutput Files:")
    print("  - A320_CDO_SDA_Data_v20.csv")
    print("  - A320_CDO_SDA_Comparison_v20.png")
    print("  - VVTS_CDO_SDA_Combined_v20.kml")
    print("  - VVTS_CDO_SDA_Animated_v20.kml")
    print("  - A320_CDO_SDA_Summary_v20.txt")
    print("  - A320_CDO_Optimization_v20.png   [NEW — Optimization]")
    print("  - A320_Optimization_Data_v20.csv   [NEW — Optimization]")

    plt.show()
