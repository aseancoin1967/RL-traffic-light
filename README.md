
# BTL_AIT2004_2 — CSTTNT Nhóm 14

> Điều khiển đèn giao thông thông minh bằng Deep Reinforcement Learning (DQN) + SUMO

---

## Cấu trúc dự án

```
BTL_AIT2004_2/
├── sumo/                        # (Owner: Member 1) Môi trường mô phỏng SUMO
│   ├── map.net.xml              # Mạng đường (auto-gen bởi netconvert)
│   ├── nodes.nod.xml            # Định nghĩa các nút (input netconvert)
│   ├── edges.edg.xml            # Định nghĩa các cạnh (input netconvert)
│   ├── routes.rou.xml           # Luồng xe (kịch bản lưu lượng)
│   ├── additional.add.xml       # Baseline fixed-time TLS program
│   └── config.sumocfg           # File cấu hình chạy SUMO
├── env/
│   └── traffic_env.py           # (Owner: Member 3) SUMO–TraCI Gym environment
├── run_baseline.py              # Chạy baseline fixed-time và thu metric
├── requirements.txt
└── README.md
```

---

## Chạy thử trên SUMO GUI

```bash
sumo-gui -c sumo/config.sumocfg
```

## Chạy CLI (train / eval)

```bash
sumo -c sumo/config.sumocfg --duration-log.statistics true
```

---

## ⚙️ Handover cho Member 3 (TraCI)

```python
# === COPY VÀO traffic_env.py ===

SUMOCFG      = "sumo/config.sumocfg"

TLS_ID       = "J_center"

# Các làn vào ngã tư (theo thứ tự incLanes trong map.net.xml)
IN_LANES     = ["north_in_0", "east_in_0", "south_in_0", "west_in_0"]

# Ánh xạ phase index → ý nghĩa (programID="baseline" trong additional.add.xml)
PHASES = {
    0: "NS_green",   # Bắc-Nam xanh, Đông-Tây đỏ  (93s)
    1: "NS_yellow",  # Bắc-Nam vàng               (12s)
    2: "EW_green",   # Đông-Tây xanh, Bắc-Nam đỏ  (93s)
    3: "EW_yellow",  # Đông-Tây vàng              (12s)
}

# Kịch bản lưu lượng (chỉnh vehsPerHour trong routes.rou.xml)
ROUTE_SCENARIOS = {
    "low":  60,   # xe/giờ mỗi hướng
    "med":  150,  # xe/giờ mỗi hướng (mặc định)
    "high": 450,  # xe/giờ mỗi hướng
}
```

### State string TLS (12 ký tự)

| linkIndex | Kết nối | Phase 0 (NS🟢) | Phase 2 (EW🟢) |
|-----------|---------|----------------|----------------|
| 0 | north → west  (phải) | g | g |
| 1 | north → south (thẳng)| G | r |
| 2 | north → east  (trái) | g | r |
| 3 | east  → north (phải) | g | g |
| 4 | east  → west  (thẳng)| r | G |
| 5 | east  → south (trái) | r | g |
| 6 | south → east  (phải) | g | g |
| 7 | south → north (thẳng)| G | r |
| 8 | south → west  (trái) | g | r |
| 9 | west  → south (phải) | g | g |
| 10| west  → east  (thẳng)| r | G |
| 11| west  → north (trái) | r | g |



# BTL_AIT2004_2
BTL môn CSTTNT nhóm 14 
cd BTL_AIT2004_2
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt

mỗi lần chạy sẽ phải gõ lại lệnh .\venv\Scripts\activate

Bật web lên: streamlit run dashboard.py
