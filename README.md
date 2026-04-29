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
