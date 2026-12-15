# Chương 4 — Giải Thích Cách Hoạt Động Của Mô Phỏng CDO vs SDA

> Tài liệu này giải thích **từ A đến Z** cách mô phỏng hoạt động trong đồ án, dành cho người **chưa biết gì về lập trình hay hàng không**. Mọi khái niệm đều kèm ví dụ thực tế.

---

## Mục lục

1. [Ý tưởng cốt lõi — CDO vs SDA là gì?](#1-ý-tưởng-cốt-lõi)
2. [Tổng quan pipeline — Từ chuyến bay thật đến kết quả](#2-tổng-quan-pipeline)
3. [Bước 1 — Thu thập dữ liệu chuyến bay thật](#3-bước-1--thu-thập-dữ-liệu-chuyến-bay-thật)
4. [Bước 2 — Lọc và phân tích dữ liệu](#4-bước-2--lọc-và-phân-tích-dữ-liệu)
5. [Bước 3 — Hiệu chỉnh mô hình (Calibration)](#5-bước-3--hiệu-chỉnh-mô-hình)
6. [Bước 4 — Mô phỏng 4 kịch bản bay](#6-bước-4--mô-phỏng-4-kịch-bản-bay)
7. [Bước 5 — Tối ưu hóa TOD](#7-bước-5--tối-ưu-hóa-tod)
8. [Bước 6 — Trực quan hóa kết quả](#8-bước-6--trực-quan-hóa-kết-quả)
9. [Giải thích code chi tiết](#9-giải-thích-code-chi-tiết)
10. [Kết quả và ý nghĩa thực tiễn](#10-kết-quả-và-ý-nghĩa-thực-tiễn)

---

## 1. Ý tưởng cốt lõi

### CDO vs SDA qua ví dụ đời thường

Hãy tưởng tượng bạn đang **đạp xe từ đỉnh đồi xuống chân đồi**:

🟢 **CDO (Continuous Descent Operations)** — giống như bạn **thả dốc liên tục** từ đỉnh đến chân đồi. Bạn không cần đạp (không tốn sức), trọng lực kéo bạn xuống tự nhiên. Quãng đường ngắn, thời gian nhanh, và bạn gần như không mệt.

🔴 **SDA (Step Descent Approach)** — giống như trên đường xuống, bạn phải **dừng lại 2 lần** ở các bãi đỗ giữa đồi. Mỗi lần dừng, bạn phải đạp xe trên đường bằng (tốn sức) rồi mới được xuống tiếp. Quãng đường dài hơn, mất thời gian hơn, và bạn mệt hơn nhiều.

> **Trong hàng không, "sức" ở đây chính là nhiên liệu. CDO thả dốc liên tục → tiết kiệm nhiên liệu. SDA dừng lại bay bằng → tốn nhiên liệu.**

### Tại sao SDA vẫn được dùng nhiều tại Tân Sơn Nhất?

Vì sân bay Tân Sơn Nhất rất **đông đúc**. Khi có nhiều máy bay cùng muốn hạ cánh:

- ATC (kiểm soát không lưu) buộc một số máy bay **giữ mực bay** (level-off) ở FL090 (~9,000 ft) để **giãn cách** với máy bay khác
- Giống như trên đường cao tốc, khi kẹt xe bạn phải dừng lại chờ, dù bạn muốn chạy thẳng

| Tình huống | Ví dụ đời thường | Trong hàng không |
|------------|------------------|-----------------|
| CDO lý tưởng | Đường trống, thả dốc thẳng | Vùng trời vắng, hạ liên tục |
| SDA trung vị | Dừng đèn đỏ 4 phút | Hold tại FL090 khoảng 245 giây |
| SDA bất lợi | Kẹt xe 6 phút | Hold tại FL090 khoảng 351 giây |

---

## 2. Tổng quan pipeline

### Quy trình giống nấu một món ăn

Hãy tưởng tượng bạn muốn nấu phở và cần biết **công thức nào ngon nhất**:

```mermaid
flowchart LR
    A["🛒 Mua nguyên liệu<br/>(Thu thập 27 chuyến bay thật)"] --> B["🔪 Sơ chế<br/>(Lọc còn 23 chuyến hợp lệ)"]
    B --> C["📏 Đo lường<br/>(Rút ra: bao xa? bao nhanh? bao lâu?)"]
    C --> D["🍲 Nấu thử 4 công thức<br/>(Mô phỏng 4 profile bay)"]
    D --> E["👅 Nếm thử & chỉnh<br/>(Tối ưu hóa TOD)"]
    E --> F["📸 Trình bày đẹp<br/>(Biểu đồ + KML Google Earth)"]
```

| Bước nấu ăn | Trong đồ án | File code |
|-------------|-------------|-----------|
| Mua nguyên liệu | Tải dữ liệu FlightRadar24 | Thủ công |
| Sơ chế | Lọc dữ liệu, tính VS | `Parse.py` |
| Đo lường | Hiệu chỉnh tham số | `A320v22.py` → `load_real_data()` |
| Nấu thử | Mô phỏng 4 profile | `A320v22.py` → `simulate_cdo/sda_profile()` |
| Nếm thử & chỉnh | Tối ưu hóa TOD | `A320v22.py` → `optimize_cdo()` |
| Trình bày | Vẽ biểu đồ + KML 3D | `A320v22.py` → `generate_*()` |

---

## 3. Bước 1 — Thu thập dữ liệu chuyến bay thật

### ADS-B là gì? Ví dụ cụ thể

**ADS-B** giống như **GPS trên điện thoại** nhưng dành cho máy bay. Mỗi vài giây, máy bay "hét lên" cho cả thế giới biết:

> "Tôi là VN123, đang ở vĩ độ 11.23, kinh độ 106.87, cao 15,000 ft, bay 280 km/h, đang hạ -900 ft/phút!"

Dịch vụ **FlightRadar24** thu thập tất cả những "tiếng hét" này và lưu thành file.

### Ví dụ một dòng dữ liệu thực

Khi mở file CSV, bạn thấy kiểu như:

| Thời gian | Vĩ độ | Kinh độ | Độ cao | Tốc độ | Hướng | Tốc độ hạ |
|-----------|-------|---------|--------|--------|-------|-----------|
| 08:45:30 | 11.234 | 106.876 | 15,000 ft | 280 kt | 250° | -900 fpm |
| 08:45:35 | 11.230 | 106.870 | 14,925 ft | 278 kt | 250° | -920 fpm |
| 08:45:40 | 11.226 | 106.864 | 14,850 ft | 275 kt | 251° | -910 fpm |

**Giải thích từng cột:**
- **Thời gian**: Mỗi 5 giây ghi 1 lần (nhưng không đều, có khi 2s, có khi 40s)
- **Vĩ độ, Kinh độ**: Vị trí trên bản đồ (VVTS ở 10.82°N, 106.65°E)
- **Độ cao**: Đang ở bao cao so với mực nước biển (đơn vị ft = feet, 1 ft ≈ 0.3 mét)
- **Tốc độ**: Bao nhanh trên mặt đất (đơn vị kt = knots, 1 kt ≈ 1.85 km/h)
- **Tốc độ hạ**: Đang hạ bao nhanh (đơn vị fpm = feet per minute, số âm = đang hạ)

### Con số cụ thể

- **27 chuyến bay** A320 đã được thu thập
- Các hãng: **VietJet** (VJC), **Vietnam Airlines** (HVN), **Bamboo Airways** (BAV)
- Thư mục chứa: `C:\DoAn_TSN\Data\`
- Ví dụ tên file: `VJC155_3ef7e90b.csv`, `HVN812_3eef5b55.kml`

> [!TIP]
> **Mẹo đọc tên file:** `VJC155` = hãng VietJet, chuyến 155. Phần `_3ef7e90b` là mã định danh duy nhất cho chuyến bay đó.

---

## 4. Bước 2 — Lọc và phân tích dữ liệu

### Tại sao phải lọc? Ví dụ trực quan

Dữ liệu thô giống như bạn **quay video cả ngày** nhưng chỉ cần **3 phút** quan trọng. File FlightRadar24 ghi lại TẤT CẢ — cả lúc máy bay đang lăn trên đường băng, đang đỗ, hay đang bay ngang qua (không hạ cánh). Code phải "cắt" chỉ giữ lại phần **tiếp cận hạ cánh**.

### Bộ lọc 5 lớp (như rây bột)

Hãy tưởng tượng bạn đang **rây bột** qua 5 lớp lưới:

```
Lớp 1: Chỉ giữ điểm dưới 18,000 ft    → Loại giai đoạn bay hành trình
Lớp 2: Chỉ giữ điểm trên 100 ft       → Loại lúc đang lăn/đỗ trên mặt đất
Lớp 3: Chỉ giữ trong bán kính 70 NM   → Loại lúc còn xa sân bay
Lớp 4: Chỉ giữ ngoài 1 NM             → Loại lúc đã chạm đường băng
Lớp 5: Chỉ giữ tốc độ ≥ 60 kt        → Loại lúc taxi chậm
```

**Ví dụ thực tế bị lọc bỏ:**

| Tình huống | Dữ liệu | Lý do loại |
|------------|---------|------------|
| Máy bay đang bay ngang ở FL350 | alt = 35,000 ft | Lớp 1: trên 18,000 ft |
| Máy bay đang taxi ra đường băng | alt = 30 ft, spd = 20 kt | Lớp 2 + 5: quá thấp + quá chậm |
| Máy bay cách sân bay 120 NM | dist = 120 NM | Lớp 3: ngoài 70 NM |
| Máy bay vừa chạm đất | dist = 0.3 NM | Lớp 4: trong 1 NM |

### Phát hiện level-off (đoạn bay bằng)

Đây là phần thông minh: code tự **nhận biết** lúc nào máy bay "dừng hạ cánh" và bay ngang.

**Cách nhận biết:** Khi tốc độ thẳng đứng `|VS| < 200 fpm` kéo dài liên tiếp ≥ 4 điểm dữ liệu ở độ cao trên 1,000 ft.

**Ví dụ thực tế:**

```
Thời gian    Độ cao     VS        Nhận xét
08:50:10     9,100 ft   -50 fpm   ← Gần như bay bằng (|50| < 200)
08:50:15     9,095 ft   -30 fpm   ← Vẫn (|30| < 200)
08:50:20     9,090 ft   +10 fpm   ← Vẫn (|10| < 200)
08:50:25     9,088 ft   -20 fpm   ← Vẫn (|20| < 200)
08:50:30     9,080 ft   -40 fpm   ← 5 điểm liên tiếp → LEVEL-OFF!
```

→ Code đánh dấu: "Chuyến này có **level-off tại ~9,000 ft** → xếp vào nhóm **SDA**"

### Phân loại tự động

| Điều kiện | Phân loại | Ý nghĩa |
|-----------|-----------|---------|
| Không có level-off nào | **CDO observed** | Máy bay hạ liên tục từ đầu đến cuối |
| Có ≥ 1 level-off | **SDA observed** | Máy bay bị giữ mực giữa chừng |

**Kết quả thực tế trên 23 chuyến:**
- ~70% bay CDO (hạ liên tục)
- ~30% bay SDA (bị hold ở FL090)

### 4 chuyến bị loại — lý do cụ thể

| Chuyến | Nguồn | TOD | Độ cao TOD | Lý do |
|--------|-------|-----|-----------|-------|
| VJC198 | KML | 42.5 NM | 10,325 ft | Độ cao TOD < 15,000 ft |
| BAV216 | CSV | 55.2 NM | 16,800 ft | Không đủ timestamp để tính VS |
| HVN678 | CSV | 35.1 NM | 4,925 ft | TOD < 40 NM |
| HVN812 | CSV | 24.3 NM | 7,425 ft | TOD < 40 NM |

> [!NOTE]
> **Tại sao loại chuyến TOD < 40 NM?** Vì ADS-B coverage không phải lúc nào cũng đầy đủ. Nếu dữ liệu chỉ bắt đầu ghi lúc máy bay đã gần sân bay (< 40 NM), nghĩa là data bị thiếu phần đầu → không tin cậy cho hiệu chỉnh.

---

## 5. Bước 3 — Hiệu chỉnh mô hình

### Hiệu chỉnh là gì? Ví dụ đời thường

Bạn muốn mô phỏng việc **nấu cơm**. Thay vì đoán "chắc 2 ly nước cho 1 ly gạo", bạn **nhìn mẹ nấu 23 nồi cơm** rồi ghi lại: "À, trung bình mẹ dùng 1.8 ly nước, nấu 20 phút, lửa vừa."

**Trong đồ án, "nhìn mẹ nấu" chính là phân tích 23 chuyến bay thật.**

### Các tham số được "học" từ dữ liệu thật

Hàm [load_real_data()](file:///c:/DoAn_CDO/A320v22.py#L259-L350) tính toán:

| Tham số | Giá trị | Ví dụ đời thường |
|---------|---------|------------------|
| `cdo_tod_median = 63.5 NM` | Nhóm CDO thường bắt đầu hạ cách sân bay 63.5 NM | "Mẹ thường bắt đầu nấu lúc 5 giờ chiều" |
| `sda_tod_median = 67.8 NM` | Nhóm SDA bắt đầu hạ xa hơn | "Bố nấu muộn hơn mẹ → mất thêm thời gian" |
| `hold_sec_p50 = 245 s` | Trung vị thời gian giữ mực FL090 là ~4 phút | "Trung bình chờ đèn đỏ 4 phút" |
| `hold_sec_p75 = 351 s` | 25% trường hợp chờ lâu hơn, lên đến ~6 phút | "Giờ cao điểm kẹt đèn đỏ 6 phút" |
| `cdo_vs_median = -944 fpm` | Nhóm CDO hạ trung bình 944 ft mỗi phút | "Thang máy xuống ~300 mét/phút" |

### Bảng tốc độ tham chiếu — Ví dụ giải thích

Code chia bầu trời thành 5 "tầng" và tính tốc độ trung bình ở mỗi tầng:

| Tầng bay | Khoảng độ cao | Tốc độ trung vị | Ví dụ đời thường |
|----------|--------------|-----------------|------------------|
| Tầng 5 | 15,000–18,000 ft | ~310 kt (~574 km/h) | Xe chạy trên cao tốc |
| Tầng 4 | 10,000–15,000 ft | ~290 kt (~537 km/h) | Xe trên đường quốc lộ |
| Tầng 3 | 6,000–10,000 ft | ~270 kt (~500 km/h) | Xe trong nội thành |
| Tầng 2 | 3,000–6,000 ft | ~230 kt (~426 km/h) | Xe qua khu dân cư |
| Tầng 1 | 0–3,000 ft | ~180 kt (~333 km/h) | Xe vào bãi đỗ |

> [!IMPORTANT]
> Tốc độ ADS-B là **ground speed** (so với mặt đất). Trong thực tế, phi công điều khiển theo **IAS** (so với không khí). Sự khác biệt phụ thuộc gió. Đồ án nêu rõ hạn chế này.

### Hiệu quả quỹ đạo (Track Efficiency) — Ví dụ

**Track efficiency** đo xem máy bay bay thẳng đến đâu:

```
η = Khoảng cách thẳng đến sân bay / Quãng đường thực bay
```

**Ví dụ dễ hiểu:**

- Bạn ở nhà cách trường 5 km theo đường chim bay
- Nếu đi thẳng: đi 5.2 km → η = 5/5.2 = **0.96** (gần như thẳng)
- Nếu đi vòng (kẹt đường): đi 7 km → η = 5/7 = **0.71** (vòng nhiều)

**Trong thực tế tại VVTS:**
- CDO: η ≈ **0.97** (bay gần thẳng vì không bị ATC vector)
- SDA: η ≈ **0.90** (bị ATC cho vòng, chờ giãn cách)

---

## 6. Bước 4 — Mô phỏng 4 kịch bản bay

### 4 kịch bản là gì? Ví dụ bằng giao thông

| # | Profile | Ví dụ đi xe | Bay thế nào? |
|---|---------|------------|-------------|
| 1 | **CDO calibrated** | Đi làm giờ bình thường, đường trống, đi thẳng | Hạ liên tục từ 18,000 ft, TOD = 63.5 NM |
| 2 | **CDO optimized** | Chọn tuyến đường tối ưu nhất (dùng Google Maps) | Hạ liên tục, TOD = 62.0 NM (tối ưu hơn) |
| 3 | **SDA median delay** | Đi giờ cao điểm, kẹt 1 đèn đỏ 4 phút | Hạ, hold tại FL090 (245s), hạ tiếp, hold 4,000 ft (90s) |
| 4 | **SDA P75 delay** | Đi giờ siêu cao điểm, kẹt 1 đèn đỏ 6 phút | Hạ, hold tại FL090 (351s), hạ tiếp, hold 4,000 ft (150s) |

### Mô phỏng CDO — Giải thích cực dễ

**Điều kiện ban đầu (giống nhau cho tất cả):**
- Bắt đầu: **18,000 ft** (≈ 5,500 mét, khoảng bằng ngọn núi)
- Kết thúc: **2,000 ft** (≈ 600 mét) tại **8 NM** trước ngưỡng đường băng

**CDO bay thế nào? (Ví dụ số):**

```
Bước 1: Tính GRADIENT (độ dốc đường hạ)
   - Phải hạ: 18,000 - 2,000 = 16,000 ft
   - Quãng đường: (63.5 - 8) / 0.97 ≈ 57.2 NM (chia cho η vì bay không thẳng 100%)
   - Gradient = 16,000 / 57.2 ≈ 280 ft/NM
   
   → Mỗi NM bay, máy bay hạ 280 ft (≈ 85 mét)
   → Tương đương 1 tòa nhà 28 tầng mỗi NM bay

Bước 2: VÀO VÒNG LẶP (mỗi 1 giây)
   Giây 0:   alt=18,000 ft | dist=63.5 NM | fuel=0 lbs
   Giây 1:   alt=17,976 ft | dist=63.4 NM | fuel=0.65 lbs
   Giây 2:   alt=17,952 ft | dist=63.3 NM | fuel=1.30 lbs
   ...
   Giây 836: alt=2,000 ft  | dist=8.0 NM  | fuel=596 lbs
   
   → Tổng cộng: ~836 giây ≈ 13.9 phút | 596 lbs nhiên liệu
```

**Code thực hiện điều này trong hàm** [simulate_cdo_profile()](file:///c:/DoAn_CDO/A320v22.py#L530-L588)

```mermaid
flowchart TD
    A["🛫 Bắt đầu: 18,000 ft, cách sân bay 63.5 NM"] 
    A --> B["Tính gradient: 16,000 ft ÷ 57 NM ≈ 280 ft/NM"]
    B --> C["⏱️ Mỗi 1 giây:"]
    C --> D["1️⃣ Tra bảng → tốc độ tại độ cao hiện tại<br/>Ví dụ: ở 12,000 ft → 290 kt"]
    D --> E["2️⃣ Bay được bao xa trong 1s?<br/>290 kt × 1s ÷ 3600 = 0.081 NM"]
    E --> F["3️⃣ Hạ bao nhiêu?<br/>0.081 NM × 280 ft/NM = 22.6 ft"]
    F --> G["4️⃣ Tiến gần sân bay bao nhiêu?<br/>0.081 NM × 0.97 = 0.078 NM"]
    G --> H["5️⃣ Tốn bao nhiêu nhiên liệu?<br/>43 × 0.95 × 1.05 = 42.9 lbs/min<br/>÷ 60 = 0.71 lbs/giây"]
    H --> I{"Đã đến 2,000 ft?"}
    I -- "Chưa" --> C
    I -- "Rồi ✅" --> J["Tổng: 13.9 phút | 596 lbs"]
```

### Mô phỏng SDA — Giải thích cực dễ

SDA khác CDO ở chỗ **chèn 2 đoạn bay bằng** vào giữa:

```mermaid
flowchart TD
    A["🛫 18,000 ft"] --> B["📉 Hạ xuống 9,000 ft<br/>(giống CDO, nhưng dốc hơn)"]
    B --> C["✈️ BAY BẰNG tại 9,000 ft<br/>245 giây (≈ 4 phút)<br/>Tốn: 62 × 4/60 ≈ 252 lbs/4min"]
    C --> D["📉 Hạ xuống 4,000 ft"]
    D --> E["✈️ BAY BẰNG tại 4,000 ft<br/>90 giây (≈ 1.5 phút)<br/>Tốn: 62 × 1.5/60 ≈ 95 lbs/1.5min"]
    E --> F["📉 Hạ xuống 2,000 ft"]
    F --> G["Tổng: 21.5 phút | 1,108 lbs"]

    style C fill:#FFE0B2,stroke:#E65100
    style E fill:#FFE0B2,stroke:#E65100
```

**Ví dụ cụ thể tại FL090 hold:**

```
Giây 0:   alt=9,000 ft | dist=45.2 NM | VS=0 fpm     ← bắt đầu hold
Giây 1:   alt=9,000 ft | dist=45.1 NM | VS=0 fpm     ← vẫn giữ mực
Giây 2:   alt=9,000 ft | dist=45.0 NM | VS=0 fpm     ← tiếp tục bay bằng
...
Giây 244: alt=9,000 ft | dist=27.3 NM | VS=0 fpm     ← sắp hết hold
Giây 245: alt=9,000 ft | dist=27.2 NM | VS=0 fpm     ← hết hold, bắt đầu hạ tiếp
```

Trong suốt 245 giây này:
- Máy bay **không hạ** (VS = 0) nhưng **vẫn tiến về phía sân bay**
- Nhiên liệu tốn **62 lbs/min** (cao nhất) vì phải duy trì lực đẩy
- Tính ra: 245/60 × 62 ≈ **253 lbs nhiên liệu** chỉ cho đoạn hold này!

### So sánh trực quan CDO vs SDA

| | CDO calibrated | SDA median delay |
|---|---|---|
| **Hình dung** | 🏔️ Trượt tuyết từ đỉnh xuống chân, không dừng | 🏔️ Trượt tuyết, dừng 2 lần giữa đường |
| **Đoạn bay bằng** | 0 giây | 335 giây (245 + 90) |
| **Tiêu thụ lúc hạ** | ~43 lbs/min (thấp) | ~48 lbs/min (cao hơn) |
| **Tiêu thụ lúc bay bằng** | 0 (không có) | ~62 lbs/min × 5.6 phút |
| **Tổng thời gian** | 13.9 phút | 21.5 phút |
| **Fuel index** | **596 lbs** | **1,108 lbs** |

### Cách tính nhiên liệu — Giải thích bằng ví dụ

Hàm [estimate_fuel_flow_lbs_min()](file:///c:/DoAn_CDO/A320v22.py#L385-L393) tính **lưu lượng nhiên liệu mỗi phút**:

**Ví dụ 1: CDO đang hạ ở 12,000 ft, tốc độ 280 kt**
```
Base rate (CDO descent)   = 43.0 lbs/min
Hệ số độ cao (12,000 ft) = nội suy(12000, [2000→1.06, 18000→0.88]) = 0.95
Hệ số tốc độ (280 kt)    = nội suy(280, [160→0.90, 320→1.10])     = 1.05

→ Fuel flow = 43.0 × 0.95 × 1.05 = 42.9 lbs/min
```

**Ví dụ 2: SDA đang bay bằng ở 9,000 ft, tốc độ 260 kt**
```
Base rate (bay bằng)      = 62.0 lbs/min   ← Cao hơn 44% so với CDO descent!
Hệ số độ cao (9,000 ft)  = 0.99
Hệ số tốc độ (260 kt)    = 1.025

→ Fuel flow = 62.0 × 0.99 × 1.025 = 62.9 lbs/min
```

> [!IMPORTANT]
> **Điểm mấu chốt:** Bay bằng (62 lbs/min) tốn nhiên liệu hơn **44% so với hạ CDO** (43 lbs/min). Đây là lý do chính CDO tiết kiệm hơn SDA.

**Tại sao bay bằng tốn hơn?** 
- Khi hạ liên tục, trọng lực "giúp" máy bay → động cơ gần idle → ít nhiên liệu
- Khi bay bằng, máy bay phải **chống lại trọng lực** bằng lực đẩy → động cơ phải làm việc nhiều hơn → tốn nhiên liệu

---

## 7. Bước 5 — Tối ưu hóa TOD

### Tối ưu hóa là gì? Ví dụ lái xe

Bạn đang xuống dốc đường đèo:
- Bắt đầu nhả ga **quá sớm** → xe chạy chậm, phải đạp ga thêm cuối → tốn xăng
- Bắt đầu nhả ga **quá muộn** → xuống quá dốc, phải đạp phanh mạnh → nguy hiểm
- Bắt đầu nhả ga **đúng chỗ** → xe xuống vừa đẹp → tiết kiệm nhất

**Trong hàng không:** "Nhả ga" = bắt đầu hạ cánh = **TOD (Top Of Descent)**. Bài toán tối ưu tìm **TOD ở đâu thì tiết kiệm nhiên liệu nhất**.

### Grid search — "Thử tất cả rồi chọn"

Hàm [optimize_cdo()](file:///c:/DoAn_CDO/A320v22.py#L694-L742):

```
Bước 1: "Tôi sẽ thử 41 vị trí TOD khác nhau"
   TOD = 55.0, 55.5, 56.0, 56.5, ..., 74.5, 75.0 NM

Bước 2: Với MỖI vị trí, chạy mô phỏng CDO hoàn chỉnh

Bước 3: Kiểm tra ràng buộc:
   ✅ Gradient phải trong [256, 291] ft/NM (quan sát từ CDO thật)
   ✅ Mean VS phải trong [-1192, -818] fpm (quan sát từ CDO thật)
   
Bước 4: Trong số những TOD hợp lệ, chọn TOD tốn ít fuel nhất
```

**Ví dụ kết quả quét (trích):**

| TOD | Gradient | Mean VS | Fuel | Hợp lệ? |
|-----|----------|---------|------|----------|
| 55.0 NM | 340 ft/NM | -1,450 fpm | 512 lbs | ❌ Gradient quá lớn |
| 60.0 NM | 296 ft/NM | -1,230 fpm | 559 lbs | ❌ VS ngoài miền |
| 62.0 NM | 277 ft/NM | -1,153 fpm | **580 lbs** | ✅ **Tối ưu!** |
| 63.5 NM | 262 ft/NM | -1,080 fpm | 596 lbs | ✅ Hợp lệ |
| 65.0 NM | 249 ft/NM | -1,010 fpm | 613 lbs | ❌ Gradient quá nhỏ |
| 75.0 NM | 200 ft/NM | -810 fpm | 715 lbs | ❌ Gradient quá nhỏ |

> [!NOTE]
> **Tại sao TOD gần hơn → ít fuel hơn?** Vì TOD gần = quãng đường ngắn hơn = thời gian bay ngắn hơn = ít nhiên liệu hơn. Nhưng không được gần quá vì gradient sẽ quá dốc (nguy hiểm).

**Kết quả:** TOD tối ưu = **62.0 NM**, fuel index = **580 lbs** (tiết kiệm thêm 2.7% so với 63.5 NM)

### Tại sao cần ràng buộc?

Nếu không có ràng buộc, code sẽ chọn TOD = 55 NM (fuel = 512 lbs) — nhưng:
- Gradient = 340 ft/NM → máy bay phải hạ **cực dốc** → phi công và hành khách khó chịu, không an toàn
- Mean VS = -1,450 fpm → hạ quá nhanh

**Ràng buộc đảm bảo nghiệm tối ưu vẫn "bay được" trong thực tế**, vì gradient và VS nằm trong khoảng mà các chuyến CDO thật tại VVTS đã bay.

---

## 8. Bước 6 — Trực quan hóa kết quả

### 6 hình + 2 KML + 6 bảng

Hàm [main_v22()](file:///c:/DoAn_CDO/A320v22.py#L1560) tạo ra toàn bộ output:

| Output | Nội dung | Giống cái gì? |
|--------|----------|-------------|
| **Hình 4.1** Ground Track | Nhìn từ trên xuống: đường bay thật (chấm màu) + 4 đường mô phỏng | Google Maps satellite view |
| **Hình 4.2** Boxplot | Hộp thống kê cho TOD, thời gian, VS, gradient theo từng hãng | Biểu đồ phân bố điểm thi |
| **Hình 4.3** Dashboard | 4 biểu đồ: độ cao, tốc độ, VS, bảng tổng hợp | Dashboard sức khỏe |
| **Hình 4.4** Optimization | Đồ thị fuel vs TOD + vùng feasible + điểm tối ưu | Biểu đồ giá xăng theo tuyến đường |
| **Hình 4.5** Excluded | Bảng 4 chuyến bị loại, lý do rõ ràng | Danh sách vắng mặt lớp học |
| **Hình 4.6** 3D Preview | 4 quỹ đạo bay nhìn từ góc 3D | Google Earth |
| **KML tĩnh** | File mở được bằng Google Earth, xem 4 đường bay 3D | Tour ảo |
| **KML động** | Máy bay "bay" theo thời gian trên Google Earth | Phim hoạt hình |

### KML là gì? Ví dụ

KML giống như bạn **vẽ đường trên Google Maps** rồi lưu lại. Khi mở file `VVTS_CDO_SDA_Combined_v22.kml` bằng Google Earth, bạn sẽ thấy:
- **4 đường bay** bay từ xa về đến Tân Sơn Nhất
- Mỗi đường một màu: CDO xanh dương, SDA cam/đỏ
- Có thể xoay, zoom, xem từ mọi góc
- Đường CDO chạy **thẳng mượt**, đường SDA có **đoạn ngang** rõ ràng

### Hàm tính tọa độ

Hàm [calc_pos()](file:///c:/DoAn_CDO/A320v22.py#L178-L192) tính vị trí (lat, lon) cho mỗi điểm trong mô phỏng:

**Ví dụ:**
- Sân bay VVTS ở (10.8188°N, 106.6520°E)
- Đường băng 25L hướng 250° → tiếp cận từ hướng 70°
- Muốn tìm vị trí cách sân bay 63.5 NM theo hướng 70°:
  → Code tính ra: khoảng (11.17°N, 107.68°E) — ở đâu đó phía đông bắc Tân Sơn Nhất

---

## 9. Giải thích code chi tiết

### Cấu trúc 2 file code chính

**File 1: `Parse.py` (601 dòng) — "Đầu bếp sơ chế"**

```
📂 Parse.py
├── load_fr24_csv()        → Đọc file CSV từ FlightRadar24
├── load_kml()             → Đọc file KML từ FlightRadar24
├── _compute_vs_time_based() → Tính tốc độ thẳng đứng nếu file thiếu
├── haversine_nm()         → Tính khoảng cách từ máy bay đến sân bay
├── extract_approach()     → Lọc 5 lớp, chỉ giữ giai đoạn tiếp cận
├── extract_params()       → Trích xuất: TOD, VS, level-off...
├── run_batch()            → Xử lý tất cả 27 file cùng lúc
└── Output: 
     ├── all_approach_tracks.csv    (tất cả điểm dữ liệu)
     ├── flight_params_summary.csv  (tóm tắt 23 chuyến)
     └── excluded_flights_v22.csv   (4 chuyến bị loại)
```

**File 2: `A320v22.py` (2,022 dòng) — "Đầu bếp chính + thợ trang trí"**

```
📂 A320v22.py
├── load_real_data()               → Đọc output của Parse.py, tính calibration
├── estimate_fuel_flow_lbs_min()   → Công thức nhiên liệu
├── _simulate_descent_segment()    → Mô phỏng đoạn HẠ (trái tim code)
├── _simulate_level_segment()      → Mô phỏng đoạn BAY BẰNG
├── simulate_cdo_profile()         → Tạo profile CDO (gọi descent 1 lần)
├── simulate_sda_profile()         → Tạo profile SDA (gọi descent + level xen kẽ)
├── optimize_cdo()                 → Grid search tìm TOD tối ưu
├── generate_*_figure_v22() ×6     → Vẽ 6 biểu đồ Final
├── generate_*_kml_v22() ×2        → Xuất KML cho Google Earth
├── save_report_tables_v22()       → Xuất 6 bảng (Bảng A–F)
├── build_headline_numbers_v22()   → Tổng hợp số liệu headline
├── detect_metric_drift_v22()      → Kiểm tra khớp mốc chuẩn
└── main_v22()                     → Chạy TOÀN BỘ từ đầu đến cuối
```

### Mối quan hệ giữa 2 file

```mermaid
flowchart TD
    subgraph "File 1: Parse.py (chạy trước)"
        P1["Đọc 27 file CSV/KML"] --> P2["Lọc & phân tích"]
        P2 --> P3["Xuất:<br/>• all_approach_tracks.csv<br/>• flight_params_summary.csv<br/>• excluded_flights_v22.csv"]
    end
    
    subgraph "File 2: A320v22.py (chạy sau)"
        A1["Đọc output của Parse.py"] --> A2["Hiệu chỉnh (calibration)"]
        A2 --> A3["Mô phỏng 4 profile"]
        A3 --> A4["Tối ưu hóa TOD"]
        A4 --> A5["Xuất biểu đồ + KML + bảng"]
    end
    
    P3 --> A1
```

### Dòng code quan trọng nhất — giải thích

**1. Vòng lặp mô phỏng descent** (dòng 442–473):

```python
while alt_ft > target_alt_ft + 1e-6:           # Lặp cho đến khi đạt độ cao mục tiêu
    gs_kt = get_reference_gs(alt_ft, gs_table)  # Tốc độ ở độ cao này là bao nhiêu?
    path_dd_nom = gs_kt * dt_sec / 3600.0       # Bay được bao xa trong 1 giây?
    alt_next = max(target, alt_ft - gradient * path_dd_nm)  # Độ cao mới
    d2a_nm = max(8.0, d2a_nm - path_dd_nm * η)  # Khoảng cách mới đến sân bay
    vs_fpm = -(alt_ft - alt_next) / (dt/60)     # Tốc độ hạ (fpm)
    ff = estimate_fuel_flow(alt, gs, regime)     # Nhiên liệu mỗi phút
    fuel_burned += ff * (dt/60)                  # Cộng dồn nhiên liệu
```

> [!TIP]
> **Ví dụ đời thường:** Giống như bạn chơi game lái máy bay. Mỗi "tick" (1 giây), game cập nhật: vị trí mới, độ cao mới, xăng còn bao nhiêu. Lặp lại hàng trăm lần cho đến khi hạ cánh xong.

**2. Sự khác biệt CDO vs SDA trong code:**

```python
# CDO: gọi descent 1 LẦN DUY NHẤT
def simulate_cdo_profile(…):
    _simulate_descent_segment(…, target=2000ft)      # Hạ thẳng 18,000→2,000
    
# SDA: gọi descent + level XEN KẼ
def simulate_sda_profile(…):
    _simulate_descent_segment(…, target=9000ft)      # Hạ 18,000→9,000
    _simulate_level_segment(…, duration=245s)         # Bay bằng 245 giây
    _simulate_descent_segment(…, target=4000ft)       # Hạ 9,000→4,000
    _simulate_level_segment(…, duration=90s)           # Bay bằng 90 giây
    _simulate_descent_segment(…, target=2000ft)       # Hạ 4,000→2,000
```

> **Đây chính là sự khác biệt cốt lõi**: CDO gọi 1 hàm, SDA gọi 5 hàm (3 descent + 2 level). Những đoạn level tốn thêm nhiều nhiên liệu.

---

## 10. Kết quả và ý nghĩa thực tiễn

### Bảng kết quả chính

| Chỉ tiêu | CDO calibrated | CDO optimized | SDA median | SDA P75 |
|-----------|---------------|--------------|------------|---------|
| TOD (NM) | 63.5 | 62.0 | 67.8 | 69.0 |
| Thời gian (phút) | 13.9 | 13.5 | 21.5 | 21.8 |
| Fuel index (lbs) | 596 | 580 | 1,108 | 1,166 |
| Tiết kiệm vs SDA median | **-46.2%** | **-47.6%** | (cơ sở) | +5.2% |
| Mean VS (fpm) | -1,153 | -1,184 | -1,008 | -1,185 |
| Bay bằng | 0 s | 0 s | 335 s | 501 s |

### Nếu tất cả chuyến bay đều CDO? (Ước tính hàm ý)

Giả sử mỗi ngày Tân Sơn Nhất có **~200 chuyến A320 đến** (con số tham khảo):

| Hạng mục | Tính toán | Kết quả ước tính |
|----------|-----------|-----------------|
| Tiết kiệm fuel index/chuyến | 1,108 - 596 = 512 lbs ≈ 232 kg | ~232 kg/chuyến |
| Tiết kiệm/ngày | 232 × 200 | ~46,400 kg/ngày |
| Tiết kiệm/năm | 46,400 × 365 | ~16,936 tấn/năm |
| Giảm CO₂/năm | 16,936 × 3.15 | ~53,348 tấn CO₂/năm |

> [!CAUTION]
> **Cảnh báo:** Con số trên chỉ mang tính **minh họa xu hướng**, KHÔNG phải dự báo chính xác. Fuel index là chỉ số so sánh tương đối, không phải lượng nhiên liệu tuyệt đối. Ngoài ra, CDO không thể áp dụng cho TẤT CẢ chuyến bay vì ràng buộc điều hành.

### Tại sao kết quả đáng tin?

| Tiêu chí | Cách đảm bảo |
|----------|-------------|
| **Dữ liệu thật** | Dùng 23 chuyến bay A320 thật tại VVTS, không bịa |
| **Kiểm chứng** | Đối chiếu TOD, thời gian, VS mô phỏng với trung vị dữ liệu thực |
| **Ràng buộc thực tế** | Nghiệm tối ưu phải nằm trong miền gradient & VS quan sát được |
| **Minh bạch** | Công khai 4 chuyến bị loại + lý do, công khai hạn chế mô hình |
| **Nhất quán quốc tế** | ~46% tiết kiệm phù hợp với nghiên cứu CDO tại Kansai, Ottawa, Schiphol |

### Hạn chế — Nói thẳng

| Hạn chế | Giải thích dễ hiểu |
|---------|-------------------|
| Fuel index ≠ nhiên liệu thật | Giống như "so sánh điểm thi" chứ không phải "điểm thi chính thức" |
| Tốc độ là ground speed | Giống như đo tốc độ xe bằng GPS thay vì đồng hồ tốc độ |
| Chưa tính gió chi tiết | Như nấu ăn trong phòng máy lạnh thay vì ngoài trời |
| Chưa mô hình tiếng ồn | Chỉ tính về nhiên liệu, chưa đo tiếng ồn cụ thể |
| 23 chuyến = mẫu nhỏ | Như hỏi 23 người rồi kết luận cho cả thành phố |

---

## Tóm tắt cuối cùng

> **Một câu:** Đồ án thu thập 27 chuyến bay A320 thật tại Tân Sơn Nhất → lọc còn 23 → học các tham số từ dữ liệu → mô phỏng 4 kịch bản bay → phát hiện CDO tiết kiệm **~46% fuel index** và nhanh hơn **~36%** so với SDA → tối ưu thêm **2.7%** bằng cách dịch TOD về 62 NM.

> **Ví dụ cuối:** Nếu CDO là đi thang máy thẳng từ tầng 60 xuống tầng 1 (13.9 phút), thì SDA là đi thang máy xuống tầng 30, ra ngoài đi bộ một vòng (4 phút), rồi lại vào thang máy xuống tầng 13, ra ngoài đi bộ tiếp (1.5 phút), rồi mới xuống tầng 1 (21.5 phút). Đương nhiên cách đầu nhanh hơn và ít mệt hơn!
