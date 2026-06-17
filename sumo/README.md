# Thư mục SUMO (`/sumo`)

Thư mục này chứa toàn bộ các file định nghĩa môi trường mô phỏng giao thông SUMO cho dự án BTL_AIT2004_2 (Hệ thống điều khiển đèn giao thông học tăng cường).
Đây là nền tảng để tác tử AI (DQN) thao tác học tập.

## Các file cấu hình

Mô phỏng SUMO không dùng 1 file duy nhất mà được ghép lại từ nhiều XML files khác nhau:

### 1. File mạng lưới (Network)
- **`nodes.nod.xml`**: Định nghĩa tọa độ các nút giao. Trong dự án này có 1 nút trung tâm (`J_center`) và 4 nút ở 4 đầu (dead-ends).
- **`edges.edg.xml`**: Định nghĩa các con đường nối các nút với nhau. Đã cấu hình `numLanes="3"` (3 làn: rẽ trái, đi thẳng, rẽ phải) và giới hạn tốc độ mặc định.
- **`map.net.xml`**: Đây là **file mạng lưới tổng hợp** chứa tất cả hình học (geometry), các làn (lanes), vạch vôi, và logic kết nối bên trong ngã tư.
  - File này **được sinh tự động** từ lệnh `netconvert` (ghép `nodes` và `edges`).
  - **Lưu ý:** Không nên sửa tay file này. Nếu muốn đổi cấu trúc, hãy sửa nodes/edges rồi chạy lại `netconvert`.

### 2. File phương tiện & Kịch bản giao thông (Traffic Flow)

Dự án có **3 kịch bản lưu lượng** để đánh giá hiệu năng baseline vs DQN:

| Kịch bản | File route | File config | Lưu lượng/hướng | Tổng 4 hướng |
|----------|-----------|-------------|-----------------|-------------|
| **Low** | `routes_low.rou.xml` | `config_low.sumocfg` | 60 xe/h | 240 xe/h |
| **Med** | `routes_med.rou.xml` | `config_med.sumocfg` | 150 xe/h | 600 xe/h |
| **High** | `routes_high.rou.xml` | `config_high.sumocfg` | 450 xe/h | 1800 xe/h |

Tỉ lệ rẽ cho mọi kịch bản: Đi thẳng 60% / Rẽ trái 20% / Rẽ phải 20%.

> File `routes.rou.xml` và `config.sumocfg` gốc vẫn giữ (kịch bản Med) để tương thích code cũ.

### 3. File cấu hình bổ sung (Additional)
- **`additional.add.xml`**: Chứa các cấu trúc gắn thêm vào ngã tư, cụ thể nhất là **Fixed-Time Baseline**.
  - Nó định nghĩa chu kỳ đèn xanh-vàng-đỏ cố định (Static Program) cho `tlLogic` của ngã tư trung tâm.
  - Tác dụng: làm "bia" (Baseline) so sánh hiệu năng. Sẽ so sánh tổng thời gian chờ của xe giữa Fixed-Time và hệ DQN tự tối ưu.

### 4. File trỏ tổng (Meta-config)
- **`config.sumocfg`**: File gốc điều khiển SUMO — mặc định dùng kịch bản **Med**.
- **`config_low.sumocfg`** / **`config_med.sumocfg`** / **`config_high.sumocfg`**: Config riêng cho từng kịch bản.
  - Đường dẫn trỏ tới `map.net.xml`, route tương ứng, `additional.add.xml`.
  - Cấu hình thời gian mô phỏng (`begin=0`, `end=3600`), step mặc định.
  - Có block `<gui_only>` để thiết lập `delay=50ms` giúp làm chậm GUI để quan sát lúc test.

---

## Cách chạy thử

### Tương tác được (GUI):
```bash
sumo-gui -c config_low.sumocfg     # Low traffic
sumo-gui -c config_med.sumocfg     # Med traffic (baseline)
sumo-gui -c config_high.sumocfg    # High traffic
```

### Chạy ngầm trong Terminal (CLI):
```bash
sumo -c config_low.sumocfg  --duration-log.statistics true
sumo -c config_med.sumocfg  --duration-log.statistics true
sumo -c config_high.sumocfg --duration-log.statistics true
```

---

## Kết quả mô phỏng Baseline Fixed-Time 

### Kịch bản LOW (60 xe/h × 4 hướng = 240 xe/h)

| Chỉ số | Giá trị |
|--------|---------|
| 🚗 Xe đã vào mô phỏng | 240 xe |
| 📏 Chiều dài lộ trình TB | 390.73 m |
| ⚡ Tốc độ TB | 7.70 m/s (~27.7 km/h) |
| ⏱️ Thời gian di chuyển TB | 67.56s |
| 🔴 Thời gian chờ đèn TB | 29.78s |
| ⏳ Thời gian mất mát TB | 37.71s |
| 🕐 Độ trễ xuất phát TB | 0.50s |

### Kịch bản MED (150 xe/h × 4 hướng = 600 xe/h)

| Chỉ số | Giá trị |
|--------|---------|
| 🚗 Xe đã vào mô phỏng | 600 xe |
| 📏 Chiều dài lộ trình TB | 390.70 m |
| ⚡ Tốc độ TB | 7.67 m/s (~27.6 km/h) |
| ⏱️ Thời gian di chuyển TB | 67.79s |
| 🔴 Thời gian chờ đèn TB | 29.71s |
| ⏳ Thời gian mất mát TB | 37.85s |
| 🕐 Độ trễ xuất phát TB | 0.45s |

### Kịch bản HIGH (450 xe/h × 4 hướng = 1800 xe/h)

| Chỉ số | Giá trị |
|--------|---------|
| 🚗 Xe đã vào mô phỏng | 1800 xe |
| 📏 Chiều dài lộ trình TB | 390.71 m |
| ⚡ Tốc độ TB | 7.20 m/s (~25.9 km/h) |
| ⏱️ Thời gian di chuyển TB | 72.73s |
| 🔴 Thời gian chờ đèn TB | 32.55s |
| ⏳ Thời gian mất mát TB | 42.71s |
| 🕐 Độ trễ xuất phát TB | 0.43s |

### So sánh tổng hợp

| Metric | Low | Med | High |
|--------|-----|-----|------|
| Xe inserted | 240 | 600 | 1800 |
| Tốc độ TB (m/s) | 7.70 | 7.67 | 7.20 |
| WaitingTime TB (s) | 29.78 | 29.71 | 32.55 |
| TimeLoss TB (s) | 37.71 | 37.85 | 42.71 |
| DepartDelay TB (s) | 0.50 | 0.45 | 0.43 |

