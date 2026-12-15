# Parse.py  --  Đọc và xử lý dữ liệu thực tế (FR24 CSV/KML) + mô phỏng JSBSim
# ===========================================================================
# Fixes applied (v2):
#   1. Ground-data filter (alt_ft > ALT_MIN_FT, spd > SPD_MIN_KTS)
#   2. Time-based VS smoothing thay vi point-based
#   3. CSV/KML deduplication trong batch mode (uu tien CSV)
#   4. extract_approach() giu time ordering, xu ly holding/vectoring
#   5. Thoi gian descent tinh chinh xac (chi airborne points)
# ===========================================================================

import pandas as pd
import numpy as np
import os
import re
import sys
from xml.etree import ElementTree as ET
from config import *

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SIM_MODE_ORDER = ['cdo_cal', 'cdo_opt', 'cdo_nw', 'cdo',
                  'sda_med', 'sda_hi', 'sda']
SIM_MODE_LABELS = {
    'cdo_cal': 'CDO calibrated',
    'cdo_opt': 'CDO optimized',
    'cdo_nw':  'CDO no-wind',
    'cdo':     'CDO simulation',
    'sda_med': 'SDA median delay',
    'sda_hi':  'SDA high delay',
    'sda':     'SDA simulation',
}


# ===================================================================
# PHAN 1: DOC DU LIEU THUC TE TU FLIGHTRADAR24
# ===================================================================

def _compute_vs_time_based(df, window_sec=VS_SMOOTH_WINDOW_SEC):
    """Tinh Vertical Speed tu altitude diff, smooth theo thoi gian (khong phu
    thuoc sampling rate).

    FR24 co sampling rate khong deu (2-40 giay), nen rolling theo so diem
    gay smooth qua manh hoac qua yeu. Time-based rolling dam bao cua so
    luon la <window_sec> giay bat ke density.
    """
    df = df.copy()
    if 'time' in df.columns:
        df['time'] = pd.to_datetime(df['time'], utc=True, errors='coerce')

        # KML doi khi thieu mot doan timestamp; noi suy lai theo thu tu diem
        # de van giu duoc profile va tranh crash rolling theo time.
        if df['time'].isna().any():
            valid_mask = df['time'].notna()
            if valid_mask.any():
                time_ns = pd.Series(np.nan, index=df.index, dtype='float64')
                time_ns.loc[valid_mask] = df.loc[valid_mask, 'time'].astype('int64').astype(float)

                if valid_mask.sum() >= 2:
                    time_ns = time_ns.interpolate(method='linear', limit_direction='both')
                else:
                    valid_idx = np.flatnonzero(valid_mask.to_numpy())[0]
                    base_ns = float(time_ns.loc[valid_mask].iloc[0])
                    step_ns = 5.0 * 1e9
                    offsets = (np.arange(len(df)) - valid_idx) * step_ns
                    time_ns = pd.Series(base_ns + offsets, index=df.index, dtype='float64')

                df['time'] = pd.to_datetime(time_ns.round().astype('int64'), utc=True)
            else:
                synthetic = pd.Timestamp('1970-01-01', tz='UTC') + pd.to_timedelta(df.index * 5, unit='s')
                df['time'] = synthetic

    df = df.sort_values('time', kind='stable').reset_index(drop=True)

    # Tinh VS tho (raw)
    dt_sec = df['time'].diff().dt.total_seconds().fillna(0)
    dalt   = df['alt_ft'].diff().fillna(0)
    df['vs_fpm'] = np.where(dt_sec > 0, dalt / (dt_sec / 60.0), 0.0)

    # Time-based rolling mean (cua so = window_sec giay)
    if ('time' in df.columns
            and pd.api.types.is_datetime64_any_dtype(df['time'])
            and df['time'].notna().sum() >= 2):
        df = df.set_index('time')
        df['vs_fpm'] = (df['vs_fpm']
                        .rolling(f'{window_sec}s', center=True, min_periods=1)
                        .mean())
        df = df.reset_index()
    else:
        # Fallback: point-based 5 diem neu khong co time
        df['vs_fpm'] = df['vs_fpm'].rolling(5, center=True, min_periods=1).mean()

    return df


def load_fr24_csv(filepath):
    """Doc CSV tu Flightradar24 Gold, chuan hoa cot, tinh VS neu thieu."""
    df = pd.read_csv(filepath)

    # Tach cot Position "lat,lon" thanh 2 cot
    if 'Position' in df.columns:
        df[['lat', 'lon']] = (
            df['Position'].str.split(',', expand=True).astype(float)
        )
    elif 'Latitude' in df.columns:
        df = df.rename(columns={'Latitude': 'lat', 'Longitude': 'lon'})

    # Chuan hoa ten cot
    rename_map = {
        'Altitude':  'alt_ft',
        'Speed':     'spd_kts',
        'Direction': 'heading',
        'Rate':      'vs_fpm',
        'Callsign':  'callsign',
        'UTC':       'utc',
    }
    df = df.rename(columns={k: v for k, v in rename_map.items()
                            if k in df.columns})

    # Parse thoi gian
    if 'utc' in df.columns:
        df['time'] = pd.to_datetime(df['utc'])
    elif 'Timestamp' in df.columns:
        df['time'] = pd.to_datetime(df['Timestamp'], unit='s', utc=True)

    # Loai bo dong thieu toa do/altitude
    df = df.dropna(subset=['lat', 'lon', 'alt_ft'])

    # -- Tinh VS tu altitude diff neu CSV khong co cot Rate --
    if 'vs_fpm' not in df.columns:
        df = _compute_vs_time_based(df)

    # Lay callsign
    if 'callsign' not in df.columns:
        df['callsign'] = os.path.basename(filepath).split('_')[0]

    needed = ['time', 'callsign', 'lat', 'lon', 'alt_ft',
              'spd_kts', 'heading', 'vs_fpm']
    return df[[c for c in needed if c in df.columns]].copy()


def load_kml(filepath):
    """Doc KML tu Flightradar24, trich xuat du lieu tu moi Placemark."""
    tree = ET.parse(filepath)
    root = tree.getroot()
    ns = {'kml': 'http://www.opengis.net/kml/2.2'}

    records = []
    for pm in root.iter('{http://www.opengis.net/kml/2.2}Placemark'):
        # Coordinates
        coords_el = pm.find('.//kml:coordinates', ns)
        if coords_el is None:
            continue
        coords_text = ' '.join(coords_el.text.strip().split())
        parts = coords_text.split(',')
        if len(parts) < 3:
            continue
        try:
            lon = float(parts[0].strip())
            lat = float(parts[1].strip())
            alt_m = float(parts[2].strip().split()[0])
        except (ValueError, IndexError):
            continue
        alt_ft = alt_m * 3.28084

        # Timestamp
        when_el = pm.find('.//kml:when', ns)
        time_str = when_el.text.strip() if when_el is not None else None

        # Speed & heading tu description
        desc_el = pm.find('kml:description', ns)
        speed, heading = np.nan, np.nan
        if desc_el is not None and desc_el.text:
            spd_match = re.search(r'Speed:.*?(\d+)\s*kt', desc_el.text)
            hdg_match = re.search(r'Heading:.*?(\d+)', desc_el.text)
            if spd_match:
                speed = float(spd_match.group(1))
            if hdg_match:
                heading = float(hdg_match.group(1))

        records.append({
            'time': pd.to_datetime(time_str) if time_str else pd.NaT,
            'lat': lat, 'lon': lon,
            'alt_ft': alt_ft, 'spd_kts': speed, 'heading': heading,
        })

    df = pd.DataFrame(records).dropna(subset=['lat', 'lon']).sort_values('time')
    df = df.reset_index(drop=True)

    # Tinh VS time-based
    df = _compute_vs_time_based(df)

    # Callsign tu filename
    df['callsign'] = os.path.basename(filepath).split('-')[0].split('_')[0]

    return df


# ===================================================================
# PHAN 2: DOC DU LIEU MO PHONG JSBSIM
# ===================================================================

def get_jsbsim_version(filepath=JSBSIM_CSV):
    """Lay version JSBSim tu ten file: ..._v22.csv -> 22."""
    match = re.search(r'_v(\d+)\.csv$', os.path.basename(filepath), re.IGNORECASE)
    return int(match.group(1)) if match else None


def _normalize_jsbsim_mode(mode_value):
    mode = str(mode_value).strip().lower()
    if not mode or mode == 'nan':
        return 'sim'

    if mode.startswith('cdo'):
        if 'opt' in mode:
            return 'cdo_opt'
        if 'cal' in mode:
            return 'cdo_cal'
        if 'nw' in mode or 'nowind' in mode:
            return 'cdo_nw'
        return 'cdo'

    if mode.startswith('sda'):
        if 'hi' in mode or 'p75' in mode or 'high' in mode:
            return 'sda_hi'
        if 'med' in mode or 'mid' in mode or 'p50' in mode:
            return 'sda_med'
        return 'sda'

    return mode


def _mode_family(mode_norm):
    if str(mode_norm).startswith('cdo'):
        return 'CDO'
    if str(mode_norm).startswith('sda'):
        return 'SDA'
    return 'SIM'


def load_jsbsim_profiles(filepath=JSBSIM_CSV):
    """Doc CSV mo phong JSBSim va chuan hoa schema cho cac ban da dung."""
    df = pd.read_csv(filepath)

    rename_map = {
        'altitude_ft':             'alt_ft',
        'distance_to_airport_nm':  'dist_nm',
        'vertical_speed_fpm':      'vs_fpm',
        'time_sec':                'time_sec',
        'latitude':                'lat',
        'longitude':               'lon',
        'gs_kt':                   'gs_kts',
        'ias_kt':                  'ias_kts',
        'tas_kt':                  'tas_kts',
    }
    df = df.rename(columns={k: v for k, v in rename_map.items()
                            if k in df.columns})

    if 'mode' not in df.columns:
        df['mode'] = 'sim'

    if 'spd_kts' not in df.columns:
        if 'gs_kts' in df.columns:
            df['spd_kts'] = df['gs_kts']
        elif 'ias_kts' in df.columns:
            df['spd_kts'] = df['ias_kts']

    for col in ['lat', 'lon', 'time_sec', 'dist_nm', 'alt_ft', 'vs_fpm']:
        if col not in df.columns:
            df[col] = np.nan

    df['mode_raw'] = df['mode'].astype(str)
    df['mode_norm'] = df['mode_raw'].map(_normalize_jsbsim_mode)
    df['mode_family'] = df['mode_norm'].map(_mode_family)

    profiles = {}
    seen_modes = []
    for mode, grp in df.groupby('mode_norm', sort=False):
        grp = grp.sort_values('time_sec', kind='stable').reset_index(drop=True)
        profiles[mode] = grp
        seen_modes.append(mode)

    ordered_modes = [m for m in SIM_MODE_ORDER if m in profiles]
    ordered_modes += [m for m in seen_modes if m not in ordered_modes]

    meta = {
        'source_file': filepath,
        'version': get_jsbsim_version(filepath),
        'available_modes': ordered_modes,
    }

    return profiles, meta


def pick_jsbsim_profile(profiles, family):
    """Chon profile dai dien theo ho CDO/SDA, uu tien mode moi nhat."""
    family = family.upper()
    if family == 'CDO':
        preferred = ['cdo_cal', 'cdo_opt', 'cdo_nw', 'cdo']
    elif family == 'SDA':
        preferred = ['sda_med', 'sda_hi', 'sda']
    else:
        preferred = []

    for mode in preferred:
        if mode in profiles:
            return profiles[mode].copy(), mode

    for mode, df in profiles.items():
        if _mode_family(mode) == family:
            return df.copy(), mode

    return pd.DataFrame(), None


def load_jsbsim_csv(filepath=JSBSIM_CSV):
    """Doc CSV mo phong JSBSim va tra ve 2 profile dai dien CDO / SDA."""
    profiles, _ = load_jsbsim_profiles(filepath)
    cdo, _ = pick_jsbsim_profile(profiles, 'CDO')
    sda, _ = pick_jsbsim_profile(profiles, 'SDA')

    return cdo, sda


# ===================================================================
# PHAN 3: HAVERSINE & LOC APPROACH
# ===================================================================

def haversine_nm(lat1, lon1, lat2=RWY_LAT, lon2=RWY_LON):
    """Tinh khoang cach (NM) giua 2 diem bang haversine."""
    R = 3440.065  # ban kinh Trai Dat tinh bang NM
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * R * np.arcsin(np.sqrt(a))


def extract_approach(df):
    """Loc doan approach: chi giu diem dang bay (airborne), trong vung
    alt/dist hop le, va loai bo diem ground (taxi, parking).

    Xu ly holding/vectoring: sort theo time, chi lay phan descent
    (tu TOD den touchdown) thay vi sort theo dist_nm.
    """
    df = df.copy()
    df['dist_nm'] = df.apply(
        lambda r: haversine_nm(r['lat'], r['lon']), axis=1
    )

    # --- Bo loc 5 lop ---
    mask = (
        (df['alt_ft'] <= ALT_MAX_FT) &           # 1. Duoi FL180
        (df['alt_ft'] >= ALT_MIN_FT) &            # 2. Tren mat dat (>100ft)
        (df['dist_nm'] <= DIST_MAX_NM) &          # 3. Trong ban kinh 70NM
        (df['dist_nm'] >= DIST_MIN_NM)             # 4. Ngoai touchdown zone
    )
    # 5. Loc speed > SPD_MIN_KTS (neu co cot speed)
    if 'spd_kts' in df.columns:
        mask = mask & (df['spd_kts'] >= SPD_MIN_KTS)

    approach = df[mask].copy()

    if approach.empty:
        return approach

    # --- Giu time ordering ---
    # Sort theo thoi gian (tu som -> muon).
    # Dieu nay dam bao du lieu lien tuc ngay ca khi may bay bi vector
    # (dist tang roi giam do ATC).
    approach = approach.sort_values('time').reset_index(drop=True)

    # --- Chi lay phan descent (tu TOD den diem cuoi) ---
    # Tim diem co dist_nm lon nhat (TOD candidate) va chi lay tu do tro di.
    # Dieu nay loai bo truong hop may bay bay qua vung LOC luc CLIMB.
    tod_idx = approach['dist_nm'].idxmax()
    approach = approach.loc[tod_idx:].reset_index(drop=True)

    return approach


# ===================================================================
# PHAN 4: TRICH THAM SO CHUYEN BAY
# ===================================================================

def extract_params(approach_df):
    """Trich xuat thong so tiep can (TOD, VS trung binh, level-off, ...)."""
    df = approach_df.copy()
    if len(df) < 5:
        return None

    # TOD: diem xa nhat trong segment
    tod_idx  = df['dist_nm'].idxmax()
    tod_dist = df.loc[tod_idx, 'dist_nm']
    tod_alt  = df.loc[tod_idx, 'alt_ft']

    # VS trung binh -- chi doan descent thuc su
    descending = df[df['vs_fpm'] < -100]
    vs_mean = descending['vs_fpm'].mean() if len(descending) > 0 else np.nan

    # -- Phat hien level-off (chi tren 1000ft) --
    df['is_level'] = (df['vs_fpm'].abs() < LEVELOFF_VS_THRESHOLD) & (df['alt_ft'] > 1000)
    df['grp'] = (df['is_level'] != df['is_level'].shift()).cumsum()
    level_groups = df[df['is_level']].groupby('grp').size()
    n_leveloff = int((level_groups >= LEVELOFF_MIN_POINTS).sum())

    # Level-off altitudes
    leveloff_alts = []
    for grp_id, grp_df in df[df['is_level']].groupby('grp'):
        if len(grp_df) >= LEVELOFF_MIN_POINTS:
            leveloff_alts.append(round(grp_df['alt_ft'].mean()))

    # Thoi gian descent (chi tinh airborne, khong bao gom taxi)
    if 'time' in df.columns and pd.api.types.is_datetime64_any_dtype(df['time']):
        t_min = (df['time'].max() - df['time'].min()).total_seconds() / 60
    else:
        t_min = np.nan

    # Gradient trung binh (ft/NM)
    alt_range = df['alt_ft'].max() - df['alt_ft'].min()
    dist_range = df['dist_nm'].max() - df['dist_nm'].min()
    gradient = alt_range / dist_range if dist_range > 0.1 else np.nan

    callsign = df['callsign'].iloc[0] if 'callsign' in df.columns else 'N/A'

    return {
        'callsign':        callsign,
        'tod_dist_nm':     round(tod_dist, 1),
        'tod_alt_ft':      round(tod_alt, 0),
        'vs_mean_fpm':     round(vs_mean, 0) if not np.isnan(vs_mean) else None,
        'n_leveloff':      n_leveloff,
        'leveloff_alts':   leveloff_alts,
        't_descent_min':   round(t_min, 1) if not np.isnan(t_min) else None,
        'gradient_ft_nm':  round(gradient, 0) if not np.isnan(gradient) else None,
        'n_points':        len(df),
    }


def get_calibration_completeness_reason(params):
    """Trả về lý do loại nếu chuyến bay không đạt bộ lọc dữ liệu đầy đủ cho bản hiện hành."""
    if not params:
        return 'không trích xuất được thông số'
    if params.get('n_points', 0) < 10:
        return f"quá ít điểm ({params.get('n_points', 0)})"
    if params.get('vs_mean_fpm') is None:
        return 'không đủ timestamp tin cậy để tính VS trung bình'
    if params.get('t_descent_min') is None or params['t_descent_min'] <= 1.0:
        return f'thời gian descent không hợp lệ cho hiệu chỉnh {REPORT_TAG}'
    if params.get('tod_dist_nm') is None or params['tod_dist_nm'] < TOD_MIN_DIST_NM:
        return f"TOD={params.get('tod_dist_nm', np.nan):.1f} NM < {TOD_MIN_DIST_NM} NM"
    if params.get('tod_alt_ft') is None or params['tod_alt_ft'] < TOD_MIN_ALT_FT:
        return f"TOD alt={params.get('tod_alt_ft', np.nan):.0f} ft < {TOD_MIN_ALT_FT:.0f} ft"
    return None


# Backward-compatible alias for any older imports that still use the v21 name.
get_v21_completeness_reason = get_calibration_completeness_reason


def build_exclusion_record(flight_id, filepath, params, reason):
    """Dong bo format bao cao chuyen bi loai giua Parse.py va Charts.py."""
    callsign = params['callsign'] if params and 'callsign' in params else flight_id
    return {
        'flight_id': flight_id,
        'callsign': callsign,
        'source_file': os.path.basename(filepath),
        'source_type': os.path.splitext(filepath)[1].lower().lstrip('.'),
        'tod_dist_nm': params.get('tod_dist_nm') if params else None,
        'tod_alt_ft': params.get('tod_alt_ft') if params else None,
        'vs_mean_fpm': params.get('vs_mean_fpm') if params else None,
        't_descent_min': params.get('t_descent_min') if params else None,
        'n_points': params.get('n_points') if params else None,
        'reason': reason,
    }


# ===================================================================
# PHAN 5: XU LY VA LUU KET QUA
# ===================================================================

def _extract_flight_id(filename):
    """Trich flight ID tu ten file, giu nguyen callsign + hash.
    VJ155_3ef7e90b.csv  -> VJ155_3ef7e90b
    VJ155-3ef7e90b.kml  -> VJ155_3ef7e90b  (normalize separator)
    VJ854_3eef5b55.csv  -> VJ854_3eef5b55  (giu rieng)
    VJ854_3ef7296d.csv  -> VJ854_3ef7296d  (giu rieng)

    Dieu nay dam bao:
      - CSV va KML cung chuyen bay van dedup dung (cung hash)
      - 2 chuyen bay khac nhau cung so hieu (VJ854) duoc giu ca 2
    """
    base = os.path.splitext(filename)[0]       # bo extension
    return base.replace('-', '_')              # normalize separator


def process_single_flight(filepath):
    """Xu ly 1 file CSV hoac KML, tra ve (approach_df, params_dict)."""
    ext = os.path.splitext(filepath)[1].lower()
    if ext == '.csv':
        raw = load_fr24_csv(filepath)
    elif ext == '.kml':
        raw = load_kml(filepath)
    else:
        raise ValueError(f"Không hỗ trợ định dạng: {ext}")

    approach = extract_approach(raw)
    params   = extract_params(approach)
    return approach, params


def run_batch():
    """Quet tat ca CSV/KML trong DATA_FOLDER, xu ly va luu ket qua.

    Deduplication: neu cung 1 chuyen bay co ca CSV va KML, uu tien CSV
    (CSV co day du cot speed/heading hon).
    """
    # --- Thu thap file va dedup ---
    flight_files = {}  # {flight_id: filepath}  -- uu tien CSV

    for fname in sorted(os.listdir(DATA_FOLDER)):
        ext = os.path.splitext(fname)[1].lower()
        if ext not in ('.csv', '.kml'):
            continue

        fid = _extract_flight_id(fname)
        fpath = os.path.join(DATA_FOLDER, fname)

        if fid not in flight_files:
            flight_files[fid] = fpath
        else:
            # Uu tien CSV truoc KML
            existing_ext = os.path.splitext(flight_files[fid])[1].lower()
            if ext == '.csv' and existing_ext == '.kml':
                flight_files[fid] = fpath
            # Neu ca 2 la CSV (khac nhau), giu file dau tien

    print(f"Tìm thấy {len(flight_files)} chuyến bay (sau dedup):")
    for fid, fp in sorted(flight_files.items()):
        print(f"  {fid:12s} <- {os.path.basename(fp)}")
    print()

    # --- Xu ly tung chuyen ---
    all_approaches = []
    all_params     = []
    excluded       = []

    for fid, fpath in sorted(flight_files.items()):
        try:
            approach, params = process_single_flight(fpath)

            reason = get_calibration_completeness_reason(params)
            if reason is None:
                approach['flight_id'] = fid
                all_approaches.append(approach)
                all_params.append(params)
                print(f"[OK] {params['callsign']:8s} | "
                      f"TOD={params['tod_dist_nm']:5.1f} NM @ {params['tod_alt_ft']:.0f}ft | "
                      f"VS={str(params['vs_mean_fpm']):>7} fpm | "
                      f"level-off={params['n_leveloff']}x "
                      f"{params.get('leveloff_alts', [])} | "
                      f"t={params['t_descent_min']} min")
            else:
                rec = build_exclusion_record(fid, fpath, params, reason)
                excluded.append(rec)
                print(f"[EXCLUDED] {rec['callsign']:8s} | {reason} | không đồng bộ bộ lọc hiệu chỉnh {REPORT_TAG}")
        except Exception as e:
            print(f"[ERR] {fid}: {e}")

    # Gop tat ca approach
    tracks_df = (pd.concat(all_approaches, ignore_index=True)
                 if all_approaches else pd.DataFrame())
    stats_df  = pd.DataFrame(all_params)
    excluded_df = pd.DataFrame(excluded)

    # Luu ket qua
    tracks_df.to_csv(f"{OUTPUT_FOLDER}all_approach_tracks.csv", index=False)
    stats_df.to_csv(f"{OUTPUT_FOLDER}flight_params_summary.csv", index=False)
    excluded_df.to_csv(EXCLUDED_FLIGHTS_OUTPUT, index=False)
    if LEGACY_EXCLUDED_FLIGHTS_OUTPUT != EXCLUDED_FLIGHTS_OUTPUT:
        excluded_df.to_csv(LEGACY_EXCLUDED_FLIGHTS_OUTPUT, index=False)

    print(f"\n{'-' * 60}")
    print(f"Tổng chuyến hợp lệ: {len(stats_df)}")
    if excluded:
        print(f"Đã loại: {len(excluded)} chuyến theo bộ lọc {REPORT_TAG} "
              f"(TOD >= {TOD_MIN_DIST_NM} NM và TOD alt >= {TOD_MIN_ALT_FT} ft)")

    if not stats_df.empty:
        print("\n-- THONG KE TONG HOP -------------------------")
        cols_stat = ['tod_dist_nm', 'tod_alt_ft', 'vs_mean_fpm',
                     'n_leveloff', 't_descent_min', 'gradient_ft_nm']
        available = [c for c in cols_stat if c in stats_df.columns]
        print(stats_df[available].describe().round(1).to_string())

    return tracks_df, stats_df


if __name__ == '__main__':
    tracks, stats = run_batch()
