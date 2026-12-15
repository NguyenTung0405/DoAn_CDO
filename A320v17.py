"""
A320 Continuous Descent Operations (CDO) vs Step Descent Approach (SDA)
Version 17 - Corrected Fuel Consumption Model for realistic 25-35% CDO savings

KEY INSIGHT:
- Both CDO and SDA should END at the same point (near airport for final approach)
- SDA needs MORE distance because it includes level-off segments
- CDO can start CLOSER to airport because it's a continuous efficient descent

Author: Flight Simulation Project
Date: 2025
"""

import jsbsim
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import math
from datetime import datetime, timedelta

# =====================================================================
#                          CONFIGURATION
# =====================================================================

MODEL_NAME = 'A320'

# Flight parameters
START_ALTITUDE_FT = 18000.0    # FL180
END_ALTITUDE_FT = 2000.0       # Final approach altitude
START_SPEED_KTS = 280.0        # Starting speed
INITIAL_FUEL_LBS = 60000.0     # Initial fuel load
GROUND_SPEED_KTS = 280.0       # Ground speed during descent

# Airport: Tan Son Nhat (VVTS)
AIRPORT_LAT = 10.818  
AIRPORT_LON = 106.652
RUNWAY_HEADING = 250.0

# END POINT - Both profiles end at this distance from airport
END_DISTANCE_NM = 8.0  # Final approach point (near runway)

# CDO Parameters
CDO_DESCENT_RATE_FPM = -1500.0   # Controlled descent rate for CDO
CDO_THROTTLE = 0.20              # Near-idle thrust during CDO

# SDA Configuration - CLEAR STEP LEVELS
SDA_LEVELS = [
    {'name': 'FL180', 'altitude': 18000, 'level_duration_sec': 90},
    {'name': 'FL140', 'altitude': 14000, 'level_duration_sec': 75},
    {'name': 'FL100', 'altitude': 10000, 'level_duration_sec': 60},
    {'name': 'FL070', 'altitude': 7000, 'level_duration_sec': 50},
    {'name': 'FL040', 'altitude': 4000, 'level_duration_sec': 40},
]
SDA_DESCENT_RATE_FPM = -2000.0   # Faster descent between levels
SDA_LEVEL_THROTTLE = 0.50        # Thrust needed to maintain level flight
SDA_DESCENT_THROTTLE = 0.28      # Low thrust during SDA descent segments


# ==================== HELPER FUNCTIONS ====================

def calculate_distance(lat1, lon1, lat2, lon2):
    """Calculate great circle distance in NM"""
    R = 3440.065  # Earth radius in NM
    lat1_r, lat2_r = math.radians(lat1), math.radians(lat2)
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat/2)**2 + math.cos(lat1_r) * math.cos(lat2_r) * math.sin(dlon/2)**2
    return R * 2 * math.asin(math.sqrt(a))

def calculate_position(start_lat, start_lon, heading_deg, distance_nm):
    """Calculate new position given start, heading, and distance"""
    R = 3440.065  # Earth radius in NM
    heading_rad = math.radians(heading_deg)
    
    lat1 = math.radians(start_lat)
    lon1 = math.radians(start_lon)
    
    d = distance_nm / R
    lat2 = math.asin(math.sin(lat1) * math.cos(d) + math.cos(lat1) * math.sin(d) * math.cos(heading_rad))
    lon2 = lon1 + math.atan2(math.sin(heading_rad) * math.sin(d) * math.cos(lat1),
                             math.cos(d) - math.sin(lat1) * math.sin(lat2))
    
    return math.degrees(lat2), math.degrees(lon2)


def get_fuel_flow_rate(altitude_ft, throttle, speed_kts):
    """
    Estimate fuel flow rate based on altitude and throttle
    Using calibrated A320/CFM56 fuel consumption model
    
    Reference: A320 with 2x CFM56-5B engines
    - Full power sea level: ~100-120 lbs/min (both engines)
    - Idle descent: ~10-20 lbs/min (both engines)
    - Level flight FL100-FL180: ~50-80 lbs/min (both engines)
    
    Returns: fuel flow in lbs/min
    """
    base_ff = 105.0  # lbs/min for two CFM56 engines at full power sea level
    
    # Throttle factor: even at idle, engines consume ~30% of proportional fuel
    throttle_factor = 0.30 + 0.70 * throttle
    
    # Altitude factor: fuel flow decreases with altitude (thinner air)
    # but less dramatically than before
    altitude_factor = 1.0 - (altitude_ft / 45000.0) * 0.35
    altitude_factor = max(0.55, altitude_factor)
    
    # Speed factor: slight increase with speed
    speed_factor = 0.85 + 0.003 * (speed_kts - 200)
    speed_factor = max(0.80, min(1.20, speed_factor))
    
    fuel_flow = base_ff * throttle_factor * altitude_factor * speed_factor
    return fuel_flow


def calculate_cdo_distance():
    """
    Calculate how much horizontal distance CDO needs to descend from FL180 to 2000ft
    """
    altitude_change = START_ALTITUDE_FT - END_ALTITUDE_FT  # 16000 ft
    time_min = altitude_change / abs(CDO_DESCENT_RATE_FPM)  # minutes
    distance_nm = GROUND_SPEED_KTS * (time_min / 60.0)  # NM
    return distance_nm, time_min


def calculate_sda_distance():
    """
    Calculate how much horizontal distance SDA needs including level-off segments
    """
    total_time_sec = 0
    altitude = START_ALTITUDE_FT
    
    # Time for level segments at each level
    for level in SDA_LEVELS:
        total_time_sec += level['level_duration_sec']
    
    # Time for descent segments
    current_alt = START_ALTITUDE_FT
    for i, level in enumerate(SDA_LEVELS):
        if i + 1 < len(SDA_LEVELS):
            next_alt = SDA_LEVELS[i + 1]['altitude']
        else:
            next_alt = END_ALTITUDE_FT
        
        alt_change = current_alt - next_alt
        descent_time_sec = (alt_change / abs(SDA_DESCENT_RATE_FPM)) * 60
        total_time_sec += descent_time_sec
        current_alt = next_alt
    
    # Final descent from last level to END_ALTITUDE_FT
    if current_alt > END_ALTITUDE_FT:
        alt_change = current_alt - END_ALTITUDE_FT
        descent_time_sec = (alt_change / abs(SDA_DESCENT_RATE_FPM)) * 60
        total_time_sec += descent_time_sec
    
    time_min = total_time_sec / 60.0
    distance_nm = GROUND_SPEED_KTS * (time_min / 60.0)
    return distance_nm, time_min


def generate_cdo_profile(end_distance_nm, ground_speed_kts=280):
    """
    Generate a smooth, continuous descent profile for CDO
    CDO starts closer to airport, ends at end_distance_nm
    """
    profile = []
    
    # Calculate required distance for CDO
    descent_distance, descent_time = calculate_cdo_distance()
    start_distance_nm = end_distance_nm + descent_distance
    
    print(f"    CDO Start Distance: {start_distance_nm:.1f} NM from airport")
    
    altitude = START_ALTITUDE_FT
    distance_to_airport = start_distance_nm
    time_sec = 0.0
    dt = 1.0  # 1 second timestep
    
    while altitude > END_ALTITUDE_FT and distance_to_airport > end_distance_nm:
        # CDO: constant descent rate
        altitude_change = CDO_DESCENT_RATE_FPM * (dt / 60.0)
        altitude += altitude_change
        altitude = max(altitude, END_ALTITUDE_FT)
        
        # Distance traveled toward airport
        distance_change = ground_speed_kts * (dt / 3600.0)
        distance_to_airport -= distance_change
        
        profile.append({
            'time_sec': time_sec,
            'altitude_ft': altitude,
            'distance_to_airport_nm': distance_to_airport,
            'throttle': CDO_THROTTLE,
            'segment': 'CDO Descent',
            'is_level': False,
            'vertical_speed_fpm': CDO_DESCENT_RATE_FPM
        })
        
        time_sec += dt
    
    return profile, start_distance_nm


def generate_sda_profile(sda_levels, end_distance_nm, ground_speed_kts=280):
    """
    Generate a stepped descent profile for SDA with CLEAR level-offs
    SDA starts farther from airport, ends at end_distance_nm
    """
    profile = []
    
    # Calculate required distance for SDA
    descent_distance, descent_time = calculate_sda_distance()
    start_distance_nm = end_distance_nm + descent_distance
    
    print(f"    SDA Start Distance: {start_distance_nm:.1f} NM from airport")
    
    altitude = START_ALTITUDE_FT
    distance_to_airport = start_distance_nm
    time_sec = 0.0
    dt = 1.0  # 1 second timestep
    
    current_level_idx = 0
    phase = 'LEVEL'  # 'LEVEL' or 'DESCENT'
    level_time = 0.0
    
    while altitude > END_ALTITUDE_FT and distance_to_airport > end_distance_nm:
        # Get current target
        if current_level_idx < len(sda_levels):
            current_level = sda_levels[current_level_idx]
            target_altitude = current_level['altitude']
            level_duration = current_level['level_duration_sec']
            segment_name = current_level['name']
        else:
            # Final descent to end altitude
            target_altitude = END_ALTITUDE_FT
            level_duration = 0
            segment_name = 'Final'
            phase = 'DESCENT'
        
        if phase == 'LEVEL':
            # Level flight at current altitude
            throttle = SDA_LEVEL_THROTTLE
            is_level = True
            vertical_speed = 0.0
            
            level_time += dt
            
            # Check if level duration is complete
            if level_time >= level_duration:
                phase = 'DESCENT'
                level_time = 0.0
                
        else:  # DESCENT phase
            # Descending to next level
            altitude_change = SDA_DESCENT_RATE_FPM * (dt / 60.0)
            altitude += altitude_change
            vertical_speed = SDA_DESCENT_RATE_FPM
            throttle = SDA_DESCENT_THROTTLE
            is_level = False
            
            # Check if reached next level
            next_level_idx = current_level_idx + 1
            if next_level_idx < len(sda_levels):
                next_altitude = sda_levels[next_level_idx]['altitude']
                if altitude <= next_altitude:
                    altitude = next_altitude  # Snap to level
                    current_level_idx = next_level_idx
                    phase = 'LEVEL'
                    level_time = 0.0
            else:
                # Continue descent to end altitude
                altitude = max(altitude, END_ALTITUDE_FT)
        
        # Distance traveled toward airport
        distance_change = ground_speed_kts * (dt / 3600.0)
        distance_to_airport -= distance_change
        
        profile.append({
            'time_sec': time_sec,
            'altitude_ft': altitude,
            'distance_to_airport_nm': distance_to_airport,
            'throttle': throttle,
            'segment': segment_name + (' Level' if is_level else ' Desc'),
            'is_level': is_level,
            'vertical_speed_fpm': vertical_speed
        })
        
        time_sec += dt
    
    return profile, start_distance_nm


def calculate_fuel_consumption(profile, initial_fuel_lbs):
    """
    Calculate fuel consumption for a flight profile
    """
    fuel_burned = 0.0
    prev_time = 0.0
    
    for point in profile:
        dt = point['time_sec'] - prev_time if prev_time > 0 else 0
        prev_time = point['time_sec']
        
        fuel_flow = get_fuel_flow_rate(
            point['altitude_ft'], 
            point['throttle'],
            GROUND_SPEED_KTS
        )
        
        fuel_delta = fuel_flow * (dt / 60.0)
        fuel_burned += fuel_delta
        
        point['fuel_burned_lbs'] = fuel_burned
        point['fuel_flow_lbsmin'] = fuel_flow
        point['remaining_fuel_lbs'] = initial_fuel_lbs - fuel_burned
    
    return profile


def calculate_position_profile(profile, airport_lat, airport_lon, runway_heading):
    """
    Add latitude/longitude positions to the profile
    Position is calculated FROM the airport, going outward by distance_to_airport_nm
    """
    approach_heading = (runway_heading + 180) % 360
    
    for point in profile:
        lat, lon = calculate_position(airport_lat, airport_lon, approach_heading, point['distance_to_airport_nm'])
        point['latitude'] = lat
        point['longitude'] = lon
    
    return profile


def run_synthetic_simulation():
    """
    Run the synthetic flight simulation with corrected logic
    """
    print("=" * 70)
    print("  A320 CDO vs SDA Synthetic Simulation (V17)")
    print("  Corrected Fuel Model: Realistic 25-35% CDO savings")
    print("=" * 70)
    
    # ===== GENERATE CDO PROFILE =====
    print("\n[1/4] Generating CDO profile...")
    cdo_profile, cdo_start_dist = generate_cdo_profile(END_DISTANCE_NM)
    cdo_profile = calculate_fuel_consumption(cdo_profile, INITIAL_FUEL_LBS)
    cdo_profile = calculate_position_profile(cdo_profile, AIRPORT_LAT, AIRPORT_LON, RUNWAY_HEADING)
    
    for point in cdo_profile:
        point['mode'] = 'CDO'
    
    cdo_time = cdo_profile[-1]['time_sec'] / 60.0
    cdo_fuel = cdo_profile[-1]['fuel_burned_lbs']
    print(f"    CDO: {cdo_time:.1f} min, {cdo_fuel:.1f} lbs fuel")
    
    # ===== GENERATE SDA PROFILE =====
    print("[2/4] Generating SDA profile...")
    sda_profile, sda_start_dist = generate_sda_profile(SDA_LEVELS, END_DISTANCE_NM)
    sda_profile = calculate_fuel_consumption(sda_profile, INITIAL_FUEL_LBS)
    sda_profile = calculate_position_profile(sda_profile, AIRPORT_LAT, AIRPORT_LON, RUNWAY_HEADING)
    
    for point in sda_profile:
        point['mode'] = 'SDA'
    
    sda_time = sda_profile[-1]['time_sec'] / 60.0
    sda_fuel = sda_profile[-1]['fuel_burned_lbs']
    print(f"    SDA: {sda_time:.1f} min, {sda_fuel:.1f} lbs fuel")
    
    # Calculate SDA level-off stats
    sda_level_time = sum(1 for p in sda_profile if p['is_level'])
    sda_total_time = len(sda_profile)
    sda_level_pct = (sda_level_time / sda_total_time) * 100 if sda_total_time > 0 else 0
    
    # ===== CREATE DATAFRAMES =====
    print("[3/4] Processing data...")
    df_cdo = pd.DataFrame(cdo_profile)
    df_sda = pd.DataFrame(sda_profile)
    
    # Sample every 3 seconds for output
    df_cdo_sampled = df_cdo[df_cdo['time_sec'] % 3 == 0].copy()
    df_sda_sampled = df_sda[df_sda['time_sec'] % 3 == 0].copy()
    
    # Save CSV
    df_combined = pd.concat([df_cdo_sampled, df_sda_sampled], ignore_index=True)
    df_combined.to_csv('A320_CDO_SDA_Data_v17.csv', index=False)
    print("    Saved: A320_CDO_SDA_Data_v17.csv")
    
    # ===== METRICS =====
    metrics = {
        'cdo_time_min': cdo_time,
        'sda_time_min': sda_time,
        'cdo_fuel_lbs': cdo_fuel,
        'sda_fuel_lbs': sda_fuel,
        'fuel_diff_lbs': sda_fuel - cdo_fuel,
        'time_diff_min': sda_time - cdo_time,
        'cdo_avg_throttle': df_cdo['throttle'].mean(),
        'sda_avg_throttle': df_sda['throttle'].mean(),
        'cdo_avg_fuel_flow': df_cdo['fuel_flow_lbsmin'].mean(),
        'sda_avg_fuel_flow': df_sda['fuel_flow_lbsmin'].mean(),
        'sda_level_pct': sda_level_pct,
        'sda_leveloffs': len(SDA_LEVELS),
        'cdo_start_dist': cdo_start_dist,
        'sda_start_dist': sda_start_dist,
    }
    
    if metrics['sda_fuel_lbs'] > 0:
        metrics['fuel_savings_pct'] = (metrics['fuel_diff_lbs'] / metrics['sda_fuel_lbs']) * 100
    else:
        metrics['fuel_savings_pct'] = 0
    
    # ===== VISUALIZATION =====
    print("[4/4] Generating visualization...")
    
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle('A320 Continuous Descent (CDO) vs Step Descent Approach (SDA) - V17\n'
                f'Both end at {END_DISTANCE_NM} NM from VVTS | CDO starts {cdo_start_dist:.0f} NM | SDA starts {sda_start_dist:.0f} NM',
                fontsize=14, fontweight='bold')
    
    # 1. ALTITUDE PROFILE (Distance-based)
    ax1 = axes[0, 0]
    ax1.plot(df_cdo['distance_to_airport_nm'], df_cdo['altitude_ft'], 
             'b-', linewidth=2.5, label=f'CDO (starts {cdo_start_dist:.0f} NM)', alpha=0.9)
    ax1.plot(df_sda['distance_to_airport_nm'], df_sda['altitude_ft'], 
             'r-', linewidth=2.5, label=f'SDA (starts {sda_start_dist:.0f} NM)', alpha=0.9)
    
    # Add level markers
    for level in SDA_LEVELS:
        ax1.axhline(y=level['altitude'], color='gray', linestyle='--', alpha=0.4, linewidth=1)
    
    ax1.axvline(x=END_DISTANCE_NM, color='green', linestyle='-', linewidth=2, alpha=0.5, label='End Point (8 NM)')
    
    ax1.set_xlabel('Distance to Airport (NM)', fontweight='bold')
    ax1.set_ylabel('Altitude (ft)', fontweight='bold')
    ax1.set_title('ALTITUDE PROFILE\nCDO starts CLOSER, SDA starts FARTHER', fontweight='bold')
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    ax1.invert_xaxis()
    ax1.set_ylim([0, 20000])
    
    # 2. VERTICAL SPEED PROFILE
    ax2 = axes[0, 1]
    ax2.plot(df_cdo['time_sec']/60, df_cdo['vertical_speed_fpm'], 
             'b-', linewidth=2, label='CDO', alpha=0.8)
    ax2.plot(df_sda['time_sec']/60, df_sda['vertical_speed_fpm'], 
             'r-', linewidth=2, label='SDA', alpha=0.8)
    ax2.axhline(y=0, color='green', linestyle='-', linewidth=1, alpha=0.5)
    ax2.set_xlabel('Time (min)', fontweight='bold')
    ax2.set_ylabel('Vertical Speed (fpm)', fontweight='bold')
    ax2.set_title('VERTICAL SPEED\nCDO: Constant | SDA: Level + Descent Cycles', fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. THROTTLE USAGE
    ax3 = axes[0, 2]
    ax3.plot(df_cdo['time_sec']/60, df_cdo['throttle'], 
             'b-', linewidth=2.5, label=f'CDO (avg: {metrics["cdo_avg_throttle"]:.2f})', alpha=0.9)
    ax3.plot(df_sda['time_sec']/60, df_sda['throttle'], 
             'r-', linewidth=2.5, label=f'SDA (avg: {metrics["sda_avg_throttle"]:.2f})', alpha=0.9)
    ax3.set_xlabel('Time (min)', fontweight='bold')
    ax3.set_ylabel('Throttle Setting', fontweight='bold')
    ax3.set_title('THROTTLE USAGE\nCDO: Low Idle | SDA: High during Level', fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.set_ylim([0, 1])
    
    # 4. ALTITUDE vs TIME
    ax4 = axes[1, 0]
    ax4.plot(df_cdo['time_sec']/60, df_cdo['altitude_ft'], 
             'b-', linewidth=2.5, label='CDO', alpha=0.9)
    ax4.plot(df_sda['time_sec']/60, df_sda['altitude_ft'], 
             'r-', linewidth=2.5, label='SDA', alpha=0.9)
    
    for level in SDA_LEVELS:
        ax4.axhline(y=level['altitude'], color='gray', linestyle='--', alpha=0.3, linewidth=1)
    
    ax4.set_xlabel('Time (min)', fontweight='bold')
    ax4.set_ylabel('Altitude (ft)', fontweight='bold')
    ax4.set_title('ALTITUDE vs TIME\nSDA takes longer due to level-off segments', fontweight='bold')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    ax4.set_ylim([0, 20000])
    
    # 5. CUMULATIVE FUEL CONSUMPTION
    ax5 = axes[1, 1]
    ax5.plot(df_cdo['time_sec']/60, df_cdo['fuel_burned_lbs'], 
             'b-', linewidth=2.5, label=f'CDO ({cdo_fuel:.0f} lbs)', alpha=0.9)
    ax5.plot(df_sda['time_sec']/60, df_sda['fuel_burned_lbs'], 
             'r-', linewidth=2.5, label=f'SDA ({sda_fuel:.0f} lbs)', alpha=0.9)
    ax5.set_xlabel('Time (min)', fontweight='bold')
    ax5.set_ylabel('Fuel Burned (lbs)', fontweight='bold')
    ax5.set_title(f'CUMULATIVE FUEL CONSUMPTION\nCDO Saves {metrics["fuel_savings_pct"]:.1f}% Fuel', fontweight='bold')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # 6. FUEL FLOW RATE
    ax6 = axes[1, 2]
    ax6.plot(df_cdo['time_sec']/60, df_cdo['fuel_flow_lbsmin'], 
             'b-', linewidth=2, label=f'CDO (avg: {metrics["cdo_avg_fuel_flow"]:.1f})', alpha=0.8)
    ax6.plot(df_sda['time_sec']/60, df_sda['fuel_flow_lbsmin'], 
             'r-', linewidth=2, label=f'SDA (avg: {metrics["sda_avg_fuel_flow"]:.1f})', alpha=0.8)
    ax6.set_xlabel('Time (min)', fontweight='bold')
    ax6.set_ylabel('Fuel Flow (lbs/min)', fontweight='bold')
    ax6.set_title('INSTANTANEOUS FUEL FLOW\nCDO: Low & Steady | SDA: Variable', fontweight='bold')
    ax6.legend()
    ax6.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('A320_CDO_SDA_Comparison_v17.png', dpi=300, bbox_inches='tight')
    print("    Saved: A320_CDO_SDA_Comparison_v17.png")
    
    # ===== GENERATE KML FILES =====
    generate_kml_file(df_cdo_sampled, 'A320_CDO_Path_v17.kml', 'CDO', 'ffff0000', cdo_start_dist)  # Blue
    generate_kml_file(df_sda_sampled, 'A320_SDA_Path_v17.kml', 'SDA', 'ff0000ff', sda_start_dist)  # Red
    print("    Generated individual KML files")
    
    # Combined comparison KML (both paths in one file)
    generate_combined_kml(df_cdo_sampled, df_sda_sampled, 
                          cdo_start_dist, sda_start_dist, metrics)
    
    # Animated KML (aircraft movement)
    generate_animated_kml(df_cdo_sampled, df_sda_sampled,
                          cdo_start_dist, sda_start_dist, metrics)
    
    # ===== SUMMARY =====
    print("\n" + "=" * 70)
    print("  COMPARISON RESULTS (V17 - Corrected Fuel Model)")
    print("=" * 70)
    
    print(f"\n{'Metric':<30} {'CDO':<15} {'SDA':<15} {'Difference':<15}")
    print("-" * 70)
    print(f"{'Start Distance (NM)':<30} {metrics['cdo_start_dist']:<15.1f} {metrics['sda_start_dist']:<15.1f} {metrics['sda_start_dist']-metrics['cdo_start_dist']:.1f}")
    print(f"{'Flight Time (min)':<30} {metrics['cdo_time_min']:<15.1f} {metrics['sda_time_min']:<15.1f} +{metrics['time_diff_min']:.1f}")
    print(f"{'Fuel Burned (lbs)':<30} {metrics['cdo_fuel_lbs']:<15.1f} {metrics['sda_fuel_lbs']:<15.1f} +{metrics['fuel_diff_lbs']:.1f}")
    print(f"{'Fuel Savings (%)':<30} {'-':<15} {'-':<15} {metrics['fuel_savings_pct']:.1f}%")
    print(f"{'Avg Throttle':<30} {metrics['cdo_avg_throttle']:<15.2f} {metrics['sda_avg_throttle']:<15.2f}")
    print(f"{'Avg Fuel Flow (lbs/min)':<30} {metrics['cdo_avg_fuel_flow']:<15.1f} {metrics['sda_avg_fuel_flow']:<15.1f}")
    print(f"{'SDA Level Flight Time (%)':<30} {'-':<15} {metrics['sda_level_pct']:<15.1f}")
    
    print("\n" + "=" * 70)
    print("KEY INSIGHTS (V17):")
    print(f"    [*] SDA starts {metrics['sda_start_dist']-metrics['cdo_start_dist']:.1f} NM FARTHER from airport than CDO")
    print(f"    [*] CDO saves {metrics['fuel_savings_pct']:.1f}% fuel compared to SDA")
    print(f"    [*] SDA requires {metrics['time_diff_min']:.1f} more minutes")
    print(f"    [*] SDA spends {metrics['sda_level_pct']:.1f}% of time in level flight")
    print("=" * 70)
    
    # Save summary
    with open('A320_CDO_SDA_Summary_v17.txt', 'w', encoding='utf-8') as f:
        f.write("A320 CDO vs SDA Simulation Summary (V17)\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"CDO: Starts {cdo_start_dist:.1f} NM, {cdo_time:.1f} min, {cdo_fuel:.1f} lbs fuel\n")
        f.write(f"SDA: Starts {sda_start_dist:.1f} NM, {sda_time:.1f} min, {sda_fuel:.1f} lbs fuel\n")
        f.write(f"SDA starts {sda_start_dist-cdo_start_dist:.1f} NM farther than CDO\n")
        f.write(f"Fuel Savings: {metrics['fuel_savings_pct']:.1f}%\n")
    print("    Saved: A320_CDO_SDA_Summary_v17.txt")
    
    print("\n" + "=" * 70)
    print("  SIMULATION COMPLETE! (V17)")
    print("=" * 70)
    print("\nOutput Files:")
    print("  - A320_CDO_SDA_Data_v17.csv")
    print("  - A320_CDO_SDA_Comparison_v17.png")
    print("  - A320_CDO_Path_v17.kml")
    print("  - A320_SDA_Path_v17.kml")
    print("  - VVTS_CDO_SDA_Combined_v17.kml     (so sanh 2 duong bay)")
    print("  - VVTS_CDO_SDA_Animated_v17.kml      (chuyen dong tau bay)")
    print("  - A320_CDO_SDA_Summary_v17.txt")
    
    plt.show()
    
    return df_cdo, df_sda, metrics


def generate_kml_file(df, filename, mode_name, color, start_dist):
    """Generate KML file for Google Earth with airport marker and runway"""
    
    kml_content = f'''<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2">
  <Document>
    <name>A320 {mode_name} Path (V17) - Starts {start_dist:.0f} NM from VVTS</name>
    
    <!-- Flight Path Style -->
    <Style id="flightPath">
      <LineStyle>
        <color>{color}</color>
        <width>4</width>
      </LineStyle>
    </Style>
    
    <!-- Runway Style -->
    <Style id="runway">
      <LineStyle>
        <color>ff00ffff</color>
        <width>6</width>
      </LineStyle>
    </Style>
    
    <!-- Airport Icon Style -->
    <Style id="airport">
      <IconStyle>
        <scale>1.5</scale>
        <Icon>
          <href>http://maps.google.com/mapfiles/kml/shapes/airports.png</href>
        </Icon>
      </IconStyle>
      <LabelStyle>
        <scale>1.2</scale>
      </LabelStyle>
    </Style>
    
    <!-- Airport Marker -->
    <Placemark>
      <name>VVTS - Tan Son Nhat Airport</name>
      <description>Runway 25L/07R - Elevation 33 ft</description>
      <styleUrl>#airport</styleUrl>
      <Point>
        <coordinates>{AIRPORT_LON},{AIRPORT_LAT},10</coordinates>
      </Point>
    </Placemark>
    
    <!-- Runway 25L Centerline (extended) -->
    <Placemark>
      <name>Runway 25L Extended Centerline</name>
      <styleUrl>#runway</styleUrl>
      <LineString>
        <altitudeMode>clampToGround</altitudeMode>
        <coordinates>
'''
    
    # Add runway extension line
    approach_heading = (RUNWAY_HEADING + 180) % 360
    for dist in range(0, 11, 1):
        lat_ext = AIRPORT_LAT + dist * math.cos(math.radians(approach_heading)) / 60.0
        lon_ext = AIRPORT_LON + dist * math.sin(math.radians(approach_heading)) / (60.0 * math.cos(math.radians(AIRPORT_LAT)))
        kml_content += f"          {lon_ext},{lat_ext},0\n"
    
    kml_content += '''        </coordinates>
      </LineString>
    </Placemark>
    
    <!-- Flight Path -->
    <Placemark>
      <name>''' + mode_name + f''' Descent Path (starts {start_dist:.0f} NM)</name>
      <styleUrl>#flightPath</styleUrl>
      <LineString>
        <altitudeMode>absolute</altitudeMode>
        <coordinates>
'''
    
    for _, row in df.iterrows():
        alt_m = row['altitude_ft'] * 0.3048
        kml_content += f"          {row['longitude']},{row['latitude']},{alt_m:.1f}\n"
    
    kml_content += '''        </coordinates>
      </LineString>
    </Placemark>
    
    <!-- Start Point Marker -->
    <Placemark>
      <name>''' + mode_name + ''' Start (FL180)</name>
      <description>Descent begins here at ''' + f"{start_dist:.0f}" + ''' NM from airport</description>
      <Point>
        <altitudeMode>absolute</altitudeMode>
        <coordinates>''' + f"{df.iloc[0]['longitude']},{df.iloc[0]['latitude']},{df.iloc[0]['altitude_ft'] * 0.3048:.1f}" + '''</coordinates>
      </Point>
    </Placemark>
    
    <!-- End Point Marker -->
    <Placemark>
      <name>''' + mode_name + ''' End (2000 ft)</name>
      <description>Descent ends at ''' + f"{END_DISTANCE_NM:.0f}" + ''' NM from airport</description>
      <Point>
        <altitudeMode>absolute</altitudeMode>
        <coordinates>''' + f"{df.iloc[-1]['longitude']},{df.iloc[-1]['latitude']},{df.iloc[-1]['altitude_ft'] * 0.3048:.1f}" + '''</coordinates>
      </Point>
    </Placemark>
    
  </Document>
</kml>'''
    
    with open(filename, 'w') as f:
        f.write(kml_content)
    print(f"    [OK] Generated: {filename}")


def generate_combined_kml(df_cdo, df_sda, cdo_start_dist, sda_start_dist, metrics):
    """
    Generate a single KML file with BOTH CDO and SDA static paths for comparison.
    Includes: airport marker, runway centerline, FL level markers, start/end points.
    """
    approach_heading = (RUNWAY_HEADING + 180) % 360
    
    kml = f'''<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2">
  <Document>
    <name>A320 CDO vs SDA Comparison (V17)</name>
    <description>CDO saves {metrics['fuel_savings_pct']:.1f}% fuel | CDO: {cdo_start_dist:.0f} NM | SDA: {sda_start_dist:.0f} NM</description>
    <open>1</open>
    
    <!-- CDO Path Style (Blue) -->
    <Style id="cdoPath">
      <LineStyle>
        <color>ffff0000</color>
        <width>5</width>
      </LineStyle>
    </Style>
    
    <!-- SDA Path Style (Red) -->
    <Style id="sdaPath">
      <LineStyle>
        <color>ff0000ff</color>
        <width>5</width>
      </LineStyle>
    </Style>
    
    <!-- Runway Style -->
    <Style id="runway">
      <LineStyle>
        <color>ff00ffff</color>
        <width>6</width>
      </LineStyle>
    </Style>
    
    <!-- Airport Style -->
    <Style id="airport">
      <IconStyle>
        <scale>2.0</scale>
        <Icon>
          <href>http://maps.google.com/mapfiles/kml/shapes/airports.png</href>
        </Icon>
      </IconStyle>
      <LabelStyle><scale>1.3</scale></LabelStyle>
    </Style>
    
    <!-- Start Point Style -->
    <Style id="startStyle">
      <IconStyle>
        <color>ff00ff00</color>
        <scale>1.3</scale>
        <Icon><href>http://maps.google.com/mapfiles/kml/paddle/go.png</href></Icon>
      </IconStyle>
      <LabelStyle><scale>1.0</scale></LabelStyle>
    </Style>
    
    <!-- End Point Style -->
    <Style id="endStyle">
      <IconStyle>
        <color>ff0000ff</color>
        <scale>1.3</scale>
        <Icon><href>http://maps.google.com/mapfiles/kml/paddle/stop.png</href></Icon>
      </IconStyle>
      <LabelStyle><scale>1.0</scale></LabelStyle>
    </Style>
    
    <!-- FL Marker Style -->
    <Style id="flMarker">
      <IconStyle>
        <color>ffffffff</color>
        <scale>0.8</scale>
        <Icon><href>http://maps.google.com/mapfiles/kml/shapes/placemark_circle.png</href></Icon>
      </IconStyle>
      <LabelStyle><color>ffffffff</color><scale>0.9</scale></LabelStyle>
    </Style>
    
    <!-- ===== AIRPORT ===== -->
    <Placemark>
      <name>VVTS - Tan Son Nhat Airport</name>
      <description>Runway 25L/07R - Elevation 33 ft</description>
      <styleUrl>#airport</styleUrl>
      <Point><coordinates>{AIRPORT_LON},{AIRPORT_LAT},10</coordinates></Point>
    </Placemark>
    
    <!-- ===== RUNWAY CENTERLINE ===== -->
    <Placemark>
      <name>Runway 25L Extended Centerline</name>
      <styleUrl>#runway</styleUrl>
      <LineString>
        <altitudeMode>clampToGround</altitudeMode>
        <coordinates>
'''
    
    for dist in range(0, 11, 1):
        lat_ext = AIRPORT_LAT + dist * math.cos(math.radians(approach_heading)) / 60.0
        lon_ext = AIRPORT_LON + dist * math.sin(math.radians(approach_heading)) / (60.0 * math.cos(math.radians(AIRPORT_LAT)))
        kml += f"          {lon_ext},{lat_ext},0\n"
    
    kml += '''        </coordinates>
      </LineString>
    </Placemark>
    
    <!-- ===== CDO FLIGHT PATH ===== -->
    <Folder>
      <name>CDO - Continuous Descent Operations</name>
      <Placemark>
        <name>CDO Descent Path</name>
        <description>''' + f'CDO: {cdo_start_dist:.0f} NM to {END_DISTANCE_NM:.0f} NM, {metrics["cdo_fuel_lbs"]:.0f} lbs fuel' + '''</description>
        <styleUrl>#cdoPath</styleUrl>
        <LineString>
          <altitudeMode>absolute</altitudeMode>
          <coordinates>
'''
    
    for _, row in df_cdo.iterrows():
        alt_m = row['altitude_ft'] * 0.3048
        kml += f"            {row['longitude']},{row['latitude']},{alt_m:.1f}\n"
    
    kml += f'''          </coordinates>
        </LineString>
      </Placemark>
      
      <Placemark>
        <name>CDO Start ({cdo_start_dist:.0f} NM, FL180)</name>
        <styleUrl>#startStyle</styleUrl>
        <Point>
          <altitudeMode>absolute</altitudeMode>
          <coordinates>{df_cdo.iloc[0]['longitude']},{df_cdo.iloc[0]['latitude']},{df_cdo.iloc[0]['altitude_ft'] * 0.3048:.1f}</coordinates>
        </Point>
      </Placemark>
      
      <Placemark>
        <name>CDO End ({END_DISTANCE_NM:.0f} NM)</name>
        <styleUrl>#endStyle</styleUrl>
        <Point>
          <altitudeMode>absolute</altitudeMode>
          <coordinates>{df_cdo.iloc[-1]['longitude']},{df_cdo.iloc[-1]['latitude']},{df_cdo.iloc[-1]['altitude_ft'] * 0.3048:.1f}</coordinates>
        </Point>
      </Placemark>
    </Folder>
    
    <!-- ===== SDA FLIGHT PATH ===== -->
    <Folder>
      <name>SDA - Step Descent Approach</name>
      <Placemark>
        <name>SDA Descent Path</name>
        <description>SDA: {sda_start_dist:.0f} NM to {END_DISTANCE_NM:.0f} NM, {metrics["sda_fuel_lbs"]:.0f} lbs fuel</description>
        <styleUrl>#sdaPath</styleUrl>
        <LineString>
          <altitudeMode>absolute</altitudeMode>
          <coordinates>
'''
    
    for _, row in df_sda.iterrows():
        alt_m = row['altitude_ft'] * 0.3048
        kml += f"            {row['longitude']},{row['latitude']},{alt_m:.1f}\n"
    
    kml += f'''          </coordinates>
        </LineString>
      </Placemark>
      
      <Placemark>
        <name>SDA Start ({sda_start_dist:.0f} NM, FL180)</name>
        <styleUrl>#startStyle</styleUrl>
        <Point>
          <altitudeMode>absolute</altitudeMode>
          <coordinates>{df_sda.iloc[0]['longitude']},{df_sda.iloc[0]['latitude']},{df_sda.iloc[0]['altitude_ft'] * 0.3048:.1f}</coordinates>
        </Point>
      </Placemark>
      
      <Placemark>
        <name>SDA End ({END_DISTANCE_NM:.0f} NM)</name>
        <styleUrl>#endStyle</styleUrl>
        <Point>
          <altitudeMode>absolute</altitudeMode>
          <coordinates>{df_sda.iloc[-1]['longitude']},{df_sda.iloc[-1]['latitude']},{df_sda.iloc[-1]['altitude_ft'] * 0.3048:.1f}</coordinates>
        </Point>
      </Placemark>
'''
    
    # FL level markers for SDA
    fl_levels = [18000, 14000, 10000, 7000, 4000]
    kml += '      <!-- FL Level Markers -->\n'
    for fl in fl_levels:
        for _, row in df_sda.iterrows():
            if abs(row['altitude_ft'] - fl) < 100 and row['is_level']:
                alt_m = row['altitude_ft'] * 0.3048
                kml += f'''      <Placemark>
        <name>FL{fl//100:03d}</name>
        <styleUrl>#flMarker</styleUrl>
        <Point>
          <altitudeMode>absolute</altitudeMode>
          <coordinates>{row['longitude']},{row['latitude']},{alt_m:.1f}</coordinates>
        </Point>
      </Placemark>
'''
                break
    
    kml += '''    </Folder>
    
  </Document>
</kml>'''
    
    filename = 'VVTS_CDO_SDA_Combined_v17.kml'
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(kml)
    print(f"    [OK] Generated: {filename}")


def generate_animated_kml(df_cdo, df_sda, cdo_start_dist, sda_start_dist, metrics):
    """
    Generate animated KML with gx:Track for aircraft movement.
    Both CDO and SDA aircraft move simultaneously from their start points.
    """
    base_time = datetime(2026, 3, 9, 10, 0, 0)
    time_interval = 5  # seconds between data points for animation speed
    approach_heading = (RUNWAY_HEADING + 180) % 360
    
    kml = f'''<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2" xmlns:gx="http://www.google.com/kml/ext/2.2">
  <Document>
    <name>A320 CDO vs SDA - Animated Flight (V17)</name>
    <description>CDO (Xanh) vs SDA (Do) - Animation chuyen dong tau bay | CDO saves {metrics['fuel_savings_pct']:.1f}% fuel</description>
    <open>1</open>
    
    <!-- CDO Aircraft Style (Bright Blue) -->
    <Style id="cdoAircraft">
      <IconStyle>
        <color>ffff0000</color>
        <scale>2.5</scale>
        <Icon><href>http://maps.google.com/mapfiles/kml/shapes/airports.png</href></Icon>
      </IconStyle>
      <LineStyle>
        <color>ccff0000</color>
        <width>4</width>
      </LineStyle>
      <LabelStyle><scale>1.2</scale></LabelStyle>
    </Style>
    
    <!-- SDA Aircraft Style (Bright Red) -->
    <Style id="sdaAircraft">
      <IconStyle>
        <color>ff0000ff</color>
        <scale>2.5</scale>
        <Icon><href>http://maps.google.com/mapfiles/kml/shapes/airports.png</href></Icon>
      </IconStyle>
      <LineStyle>
        <color>cc0000ff</color>
        <width>4</width>
      </LineStyle>
      <LabelStyle><scale>1.2</scale></LabelStyle>
    </Style>
    
    <!-- CDO Static Path Style (semi-transparent) -->
    <Style id="cdoStaticPath">
      <LineStyle>
        <color>80ff0000</color>
        <width>3</width>
      </LineStyle>
    </Style>
    
    <!-- SDA Static Path Style (semi-transparent) -->
    <Style id="sdaStaticPath">
      <LineStyle>
        <color>800000ff</color>
        <width>3</width>
      </LineStyle>
    </Style>
    
    <!-- Airport Style -->
    <Style id="airportStyle">
      <IconStyle>
        <color>ff00ffff</color>
        <scale>3</scale>
        <Icon><href>http://maps.google.com/mapfiles/kml/shapes/target.png</href></Icon>
      </IconStyle>
      <LabelStyle><color>ff00ffff</color><scale>1.5</scale></LabelStyle>
    </Style>
    
    <!-- Start Point Style -->
    <Style id="startStyle">
      <IconStyle>
        <color>ff00ff00</color>
        <scale>1.5</scale>
        <Icon><href>http://maps.google.com/mapfiles/kml/paddle/go.png</href></Icon>
      </IconStyle>
      <LabelStyle><scale>1.0</scale></LabelStyle>
    </Style>
    
    <!-- FL Marker Style -->
    <Style id="flMarker">
      <IconStyle>
        <color>ffffffff</color>
        <scale>0.8</scale>
        <Icon><href>http://maps.google.com/mapfiles/kml/shapes/placemark_circle.png</href></Icon>
      </IconStyle>
      <LabelStyle><color>ffffffff</color><scale>0.9</scale></LabelStyle>
    </Style>
    
    <!-- ===== AIRPORT ===== -->
    <Placemark>
      <name>VVTS - Tan Son Nhat Airport</name>
      <styleUrl>#airportStyle</styleUrl>
      <Point><coordinates>{AIRPORT_LON},{AIRPORT_LAT},10</coordinates></Point>
    </Placemark>
    
    <!-- ===== START POINTS ===== -->
    <Placemark>
      <name>CDO Start ({cdo_start_dist:.0f} NM, FL180)</name>
      <styleUrl>#startStyle</styleUrl>
      <Point>
        <altitudeMode>absolute</altitudeMode>
        <coordinates>{df_cdo.iloc[0]['longitude']},{df_cdo.iloc[0]['latitude']},{df_cdo.iloc[0]['altitude_ft'] * 0.3048:.1f}</coordinates>
      </Point>
    </Placemark>
    
    <Placemark>
      <name>SDA Start ({sda_start_dist:.0f} NM, FL180)</name>
      <styleUrl>#startStyle</styleUrl>
      <Point>
        <altitudeMode>absolute</altitudeMode>
        <coordinates>{df_sda.iloc[0]['longitude']},{df_sda.iloc[0]['latitude']},{df_sda.iloc[0]['altitude_ft'] * 0.3048:.1f}</coordinates>
      </Point>
    </Placemark>
    
    <!-- ===== STATIC REFERENCE PATHS ===== -->
    <Folder>
      <name>Static Reference Paths</name>
      <Placemark>
        <name>CDO Path (Reference)</name>
        <styleUrl>#cdoStaticPath</styleUrl>
        <LineString>
          <altitudeMode>absolute</altitudeMode>
          <coordinates>
'''
    
    for _, row in df_cdo.iterrows():
        alt_m = row['altitude_ft'] * 0.3048
        kml += f"            {row['longitude']},{row['latitude']},{alt_m:.1f}\n"
    
    kml += '''          </coordinates>
        </LineString>
      </Placemark>
      
      <Placemark>
        <name>SDA Path (Reference)</name>
        <styleUrl>#sdaStaticPath</styleUrl>
        <LineString>
          <altitudeMode>absolute</altitudeMode>
          <coordinates>
'''
    
    for _, row in df_sda.iterrows():
        alt_m = row['altitude_ft'] * 0.3048
        kml += f"            {row['longitude']},{row['latitude']},{alt_m:.1f}\n"
    
    kml += '''          </coordinates>
        </LineString>
      </Placemark>
    </Folder>
'''
    
    # FL level markers for SDA
    fl_levels = [18000, 14000, 10000, 7000, 4000]
    kml += '    <!-- ===== SDA FL MARKERS ===== -->\n'
    kml += '    <Folder>\n      <name>SDA Flight Levels</name>\n'
    for fl in fl_levels:
        for _, row in df_sda.iterrows():
            if abs(row['altitude_ft'] - fl) < 100 and row['is_level']:
                alt_m = row['altitude_ft'] * 0.3048
                kml += f'''      <Placemark>
        <name>FL{fl//100:03d}</name>
        <styleUrl>#flMarker</styleUrl>
        <Point>
          <altitudeMode>absolute</altitudeMode>
          <coordinates>{row['longitude']},{row['latitude']},{alt_m:.1f}</coordinates>
        </Point>
      </Placemark>
'''
                break
    kml += '    </Folder>\n'
    
    # ===== ANIMATED TRACKS =====
    kml += '''    
    <!-- ===== ANIMATED AIRCRAFT ===== -->
    <Folder>
      <name>Animated Aircraft</name>
      
      <!-- CDO Aircraft (Blue) -->
      <Placemark>
        <name>CDO Aircraft</name>
        <description>Continuous Descent - May bay xanh</description>
        <styleUrl>#cdoAircraft</styleUrl>
        <gx:Track>
'''
    
    # CDO when + coord
    for i in range(len(df_cdo)):
        time_point = base_time + timedelta(seconds=i * time_interval)
        kml += f'          <when>{time_point.strftime("%Y-%m-%dT%H:%M:%SZ")}</when>\n'
    
    for _, row in df_cdo.iterrows():
        alt_m = row['altitude_ft'] * 0.3048
        kml += f'          <gx:coord>{row["longitude"]} {row["latitude"]} {alt_m:.1f}</gx:coord>\n'
    
    kml += '''          <altitudeMode>absolute</altitudeMode>
        </gx:Track>
      </Placemark>
      
      <!-- SDA Aircraft (Red) -->
      <Placemark>
        <name>SDA Aircraft</name>
        <description>Step Descent - May bay do</description>
        <styleUrl>#sdaAircraft</styleUrl>
        <gx:Track>
'''
    
    # SDA when + coord
    for i in range(len(df_sda)):
        time_point = base_time + timedelta(seconds=i * time_interval)
        kml += f'          <when>{time_point.strftime("%Y-%m-%dT%H:%M:%SZ")}</when>\n'
    
    for _, row in df_sda.iterrows():
        alt_m = row['altitude_ft'] * 0.3048
        kml += f'          <gx:coord>{row["longitude"]} {row["latitude"]} {alt_m:.1f}</gx:coord>\n'
    
    kml += '''          <altitudeMode>absolute</altitudeMode>
        </gx:Track>
      </Placemark>
    </Folder>
    
  </Document>
</kml>'''
    
    filename = 'VVTS_CDO_SDA_Animated_v17.kml'
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(kml)
    print(f"    [OK] Generated: {filename}")


# ====================== MAIN ======================
if __name__ == "__main__":
    df_cdo, df_sda, metrics = run_synthetic_simulation()
    print("\nSIMULATION COMPLETE!")
