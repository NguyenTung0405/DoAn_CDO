import jsbsim
import pandas as pd
import matplotlib.pyplot as plt

# ====================== CẤU HÌNH ======================
MODEL_NAME = '737'                     # ← Chọn model: '737' hoặc 'A320'
START_ALTITUDE = 20000.0               # feet
START_SPEED = 250.0                    # knots (IAS)
INITIAL_FUEL_LBS = 60000.0             # lbs - Realistic cho A320/737

# Vertical Speed
VS_CDO = -1400.0      # CDO descent nhanh hơn (fpm)
VS_SDA = -1000.0      # SDA descent segments

# Flaps và Gear thresholds
FLAPS_ALTITUDE = 6000.0     # Hạ flaps khi dưới 6000 ft
GEAR_ALTITUDE = 3000.0      # Hạ gear khi dưới 3000 ft

def run_simulation(mode_name):
    print(f"\n✈️ Khởi tạo mô phỏng {mode_name} - Model: {MODEL_NAME}...")

    fdm = jsbsim.FGFDMExec('.')

    try:
        fdm.load_model(MODEL_NAME)
    except Exception as e:
        print(f"❌ Lỗi load model {MODEL_NAME}: {e}")
        return []

    # ================= Thiết lập ban đầu =================
    fdm.set_property_value('ic/h-agl-ft', START_ALTITUDE)
    fdm.set_property_value('ic/ve-kts', START_SPEED)
    fdm.set_property_value('ic/psi-true-deg', 100.0)

    # Nhiên liệu 3 tanks
    fuel_per_tank = INITIAL_FUEL_LBS / 3.0
    fdm.set_property_value('propulsion/tank[0]/contents-lbs', fuel_per_tank)
    fdm.set_property_value('propulsion/tank[1]/contents-lbs', fuel_per_tank)
    fdm.set_property_value('propulsion/tank[2]/contents-lbs', fuel_per_tank)

    fdm.run_ic()

    # Khởi động động cơ
    print("   ⚙️ Khởi động động cơ...")
    fdm.set_property_value('propulsion/engine[0]/set-running', 1)
    fdm.set_property_value('propulsion/engine[1]/set-running', 1)
    
    for _ in range(120):
        fdm.run()

    initial_fuel = fdm.get_property_value('propulsion/total-fuel-lbs')

    # Bật Autopilot cơ bản
    fdm.set_property_value('autopilot/master', 1)
    fdm.set_property_value('autopilot/heading-select', 100.0)

    # ====================== MÔ PHỎNG CHÍNH ======================
    data_log = []
    print("   📉 Bắt đầu descent...")

    while fdm.get_property_value('position/h-agl-ft') > 2000:
        current_alt = fdm.get_property_value('position/h-agl-ft')
        current_speed = fdm.get_property_value('velocities/vc-kts')

        # === LOGIC CDO vs SDA ===
        throttle_cmd = 0.0
        vs_cmd = VS_CDO if mode_name == "CDO" else VS_SDA

        if mode_name == "SDA":
            if 11000 < current_alt <= 14000:
                throttle_cmd = 0.68
                vs_cmd = 0.0                     # Level-off
            elif 9000 < current_alt <= 11000:
                throttle_cmd = 0.65
                vs_cmd = 0.0                     # Level-off thứ 2
            else:
                vs_cmd = VS_SDA

        # === SPEED CONTROL LOGIC ===
        speed_error = current_speed - START_SPEED
        
        # Proportional control cho Elevator (Pitch)
        elevator_cmd = -speed_error * 0.015     # Gain = 0.015 (có thể tune)

        # === FLAPS và GEAR LOGIC MỚI ===
        # Flaps
        if current_alt < FLAPS_ALTITUDE:
            fdm.set_property_value('fcs/flap-cmd-norm', 0.5)   # Flaps 1/2
        else:
            fdm.set_property_value('fcs/flap-cmd-norm', 0.0)

        # Gear Down (Thêm yếu tố mới)
        if current_alt < GEAR_ALTITUDE:
            fdm.set_property_value('gear/gear-cmd-norm', 1.0)  # Gear down
        else:
            fdm.set_property_value('gear/gear-cmd-norm', 0.0)  # Gear up

        # Gửi lệnh điều khiển
        fdm.set_property_value('autopilot/vertical-speed-hold-fpm', vs_cmd)
        fdm.set_property_value('fcs/throttle-cmd-norm', throttle_cmd)
        fdm.set_property_value('fcs/elevator-cmd-norm', elevator_cmd)

        fdm.run()

        # Lưu dữ liệu mỗi 0.5 giây
        current_time = fdm.get_sim_time()
        if current_time % 0.5 < 0.01:
            fuel_burned = initial_fuel - fdm.get_property_value('propulsion/total-fuel-lbs')
            data_log.append({
                'Time': current_time,
                'Altitude': current_alt,
                'Fuel_Burned': fuel_burned,
                'Speed_Kts': current_speed,
                'Throttle': throttle_cmd,
                'Elevator': elevator_cmd,
                'VS_fpm': vs_cmd,
                'Flaps': fdm.get_property_value('fcs/flap-cmd-norm'),
                'Gear': fdm.get_property_value('gear/gear-cmd-norm'),
                'Mode': mode_name
            })

    final_fuel = data_log[-1]['Fuel_Burned'] if data_log else 0
    print(f"   ✓ Hoàn thành {mode_name} → Fuel Burned: {final_fuel:.1f} lbs")
    return data_log


# ====================== CHẠY CHƯƠNG TRÌNH ======================
if __name__ == "__main__":
    cdo_data = run_simulation("CDO")
    sda_data = run_simulation("SDA")

    if cdo_data and sda_data:
        df = pd.DataFrame(cdo_data + sda_data)
        df.to_csv(f'KetQua_CDO_SDA_{MODEL_NAME}.csv', index=False)

        cdo_final = cdo_data[-1]['Fuel_Burned']
        sda_final = sda_data[-1]['Fuel_Burned']
        savings = (sda_final - cdo_final) / sda_final * 100 if sda_final > 0 else 0

        print(f"\n✅ XONG! (Model: {MODEL_NAME})")
        print(f"   CDO Fuel : {cdo_final:.1f} lbs")
        print(f"   SDA Fuel : {sda_final:.1f} lbs")
        print(f"   → CDO Tiết kiệm: {savings:.2f}% ")

        # Plot
        plt.figure(figsize=(12, 6))
        plt.plot(pd.DataFrame(cdo_data)['Time'], pd.DataFrame(cdo_data)['Fuel_Burned'], label='CDO')
        plt.plot(pd.DataFrame(sda_data)['Time'], pd.DataFrame(sda_data)['Fuel_Burned'], label='SDA')
        plt.xlabel('Time (seconds)')
        plt.ylabel('Fuel Burned (lbs)')
        plt.title(f'So sánh CDO vs SDA - {MODEL_NAME} (20000 ft)')
        plt.legend()
        plt.grid(True)
        plt.savefig(f'{MODEL_NAME}_CDO_vs_SDA.png', dpi=300)
        plt.show()

    else:
        print("❌ Có lỗi xảy ra!")