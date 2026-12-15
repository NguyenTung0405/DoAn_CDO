# config.py
import glob
import os
import re

# -- Duong dan --
DATA_FOLDER   = "./Data/"              # thu muc chua CSV/KML (FR24)
OUTPUT_FOLDER = "./output/"            # thu muc luu ket qua

# -- Duong dan den du lieu mo phong JSBSim --
JSBSIM_ROOT = r"C:\DoAn_CDO"
JSBSIM_PATTERN = "A320_CDO_SDA_Data_v*.csv"


def _extract_version(path):
    match = re.search(r'_v(\d+)\.csv$', os.path.basename(path), re.IGNORECASE)
    return int(match.group(1)) if match else -1


def _find_latest_jsbsim_csv():
    pattern = os.path.join(JSBSIM_ROOT, JSBSIM_PATTERN)
    candidates = glob.glob(pattern)
    if not candidates:
        return os.path.join(JSBSIM_ROOT, "A320_CDO_SDA_Data_v17.csv")
    return max(candidates, key=_extract_version)


JSBSIM_CSV = _find_latest_jsbsim_csv()
JSBSIM_VERSION = _extract_version(JSBSIM_CSV)
REPORT_VERSION = JSBSIM_VERSION if JSBSIM_VERSION > 0 else 22
REPORT_TAG = f"v{REPORT_VERSION}"
REPORT_TITLE = REPORT_TAG.upper()
EXCLUDED_FLIGHTS_OUTPUT = os.path.join(OUTPUT_FOLDER, f"excluded_flights_{REPORT_TAG}.csv")
LEGACY_EXCLUDED_FLIGHTS_OUTPUT = (
    EXCLUDED_FLIGHTS_OUTPUT
    if REPORT_TAG == "v21"
    else os.path.join(OUTPUT_FOLDER, "excluded_flights_v21.csv")
)

# -- Toa do nguong runway VVTS (25L) --
RWY_LAT = 10.8188
RWY_LON = 106.6520

# -- Nguong loc approach --
ALT_MAX_FT    = 18000   # FL180 - bat dau descent tu day
ALT_MIN_FT    = 100     # loai bo diem tren mat dat (taxi/parking)
DIST_MAX_NM   = 70      # ban kinh tinh tu runway
DIST_MIN_NM   = 1.0     # loai bo diem da touchdown+rollout
SPD_MIN_KTS   = 60      # loai bo diem taxi (speed < 60 kt)
TOD_MIN_DIST_NM = 40    # chuyen bay co TOD < 40 NM coi la thieu du lieu (ADS-B coverage khong day du)
TOD_MIN_ALT_FT  = 15000 # can bat duoc TOD o do cao du lon de dong bo voi bo loc hieu chinh bao cao

# -- Nguong phat hien level-off --
LEVELOFF_VS_THRESHOLD = 200   # |vs| < 200 fpm -> coi la level-off
LEVELOFF_MIN_POINTS   = 4     # phai keo dai it nhat 4 diem lien tiep

# -- VS smoothing --
VS_SMOOTH_WINDOW_SEC  = 30    # cua so smooth VS tinh theo giay (time-based)

os.makedirs(OUTPUT_FOLDER, exist_ok=True)
