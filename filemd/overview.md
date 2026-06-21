# 📘 Overview — BTL_AIT2004_2 (Nhóm 14)

> Tài liệu hướng dẫn tổng thể dự án. Mọi thành viên nên đọc file này trước khi bắt đầu code.
> **Cập nhật lần cuối:** 2026-06-17

---

## 1. Tổng quan dự án

Dự án **BTL_AIT2004_2** là bài tập lớn môn **Cơ sở Trí tuệ Nhân tạo (AIT2004)**, do **Nhóm 14** thực hiện.

**Mục tiêu:** Xây dựng hệ thống điều khiển đèn giao thông thông minh tại ngã tư 4 hướng, sử dụng thuật toán **Dueling Deep Q-Network (DQN)** kết hợp trình mô phỏng giao thông **SUMO** (Simulation of Urban Mobility). So sánh với phương pháp đèn cố định (Fixed-Time Baseline).

### ✅ Kết quả đạt được (kịch bản med, 500 episodes)

| Metric | Dueling DQN | Baseline |
|---|---|---|
| **Reward** | **-32.79** | -77.45 (+57.7%) |
| **Wait Time** | **1278.0s** | 5250.8s (-75.7%) |
| Best Reward | **-25.88** | — |

---

## 2. Tech Stack

| Công nghệ | Phiên bản | Vai trò |
|---|---|---|
| **Python** | 3.10+ | Ngôn ngữ chính |
| **SUMO** | ≥ 1.18.0 (khuyến nghị 1.26.0) | Trình mô phỏng giao thông |
| **TraCI** | ≥ 1.18.0 | Giao tiếp Python ↔ SUMO |
| **PyTorch** | ≥ 2.0.0 | Framework DQN |
| **NumPy** | ≥ 1.24.0 | Tính toán vector/tensor |
| **Pandas** | ≥ 2.0.0 | Xử lý dữ liệu, xuất CSV |
| **Matplotlib + Seaborn** | ≥ 3.7 / 0.12 | Vẽ biểu đồ kết quả |
| **TensorBoard** | ≥ 2.13.0 | Theo dõi quá trình training |

### Cài đặt môi trường

```powershell
# 1. Tạo virtual environment
python -m venv venv

# 2. Kích hoạt (Windows)
.\venv\Scripts\activate

# 3. Cài dependencies
pip install -r requirements.txt
```

> **Lưu ý:** SUMO cần cài riêng từ [sumo.dlr.de](https://sumo.dlr.de/docs/Installing/index.html) và đảm bảo biến môi trường `SUMO_HOME` đã được thiết lập.

---

## 3. Cấu trúc dự án (thực tế)

```
BTL_AIT2004_2/
├── agent/                           # 👤 Member 2 — DQN Agent
│   ├── dqn_agent.py                 #   DQNAgent: epsilon-greedy, learn(), target net
│   ├── memory.py                    #   ReplayBuffer FIFO (50,000 transitions)
│   ├── network.py                   #   QNetwork + DuelingQNetwork (PyTorch)
│   └── README.md
│
├── env/                             # 👤 Member 3 — SUMO Environment
│   ├── traffic_env.py               #   Gym-like Environment (TraCI)
│   └── reward.py                    #   Hàm tính reward
│
├── trainer/                         # 👤 Member 3 — Training Pipeline
│   ├── trainer.py                   #   Vòng lặp huấn luyện + baseline runner
│   └── __init__.py
│
├── utils/                           # 👤 Member 3 — Tiện ích
│   ├── logger.py                    #   CSVLogger (real-time flush)
│   └── visualizer.py                #   Vẽ learning curve, biểu đồ so sánh
│
├── sumo/                            # 👤 Member 1 — Mô phỏng SUMO
│   ├── map.net.xml                  #   Mạng đường ngã tư 4 hướng
│   ├── additional.add.xml           #   Chương trình đèn cố định (baseline)
│   ├── config_low.sumocfg           #   Kịch bản lưu lượng thấp
│   ├── config_med.sumocfg           #   Kịch bản lưu lượng trung bình
│   ├── config_high.sumocfg          #   Kịch bản lưu lượng cao
│   ├── config_eval.sumocfg          #   Kịch bản đánh giá (DEFAULT_SCENARIO)
│   ├── routes_low.rou.xml
│   ├── routes_med.rou.xml
│   └── routes_high.rou.xml
│
├── outputs/                         # Kết quả training & evaluation
│   ├── models/dqn_best.pth          #   Model tốt nhất sau 500 episodes
│   ├── logs/train_log.csv           #   Log reward/loss/epsilon mỗi episode
│   ├── logs/baseline_log.csv        #   Log baseline fixed-time
│   ├── logs/evaluation_results.csv  #   Kết quả so sánh DQN vs Baseline
│   └── plots/dqn_vs_baseline.png    #   Biểu đồ so sánh
│
├── tests/
│   └── test_agent.py                #   7/7 unit tests PASSED
│
├── filemd/                          # 📝 Tài liệu nội bộ nhóm
│   ├── overview.md                  #   File này — hướng dẫn tổng quan
│   ├── GEMINI.md                    #   Context cho AI assistant
│   ├── todo.md                      #   Checklist công việc Member 2
│   ├── member2.md                   #   Tiến độ & kết quả Member 2
│   ├── creative_ideas.md            #   Ý tưởng nâng cấp kỹ thuật
│   └── AI suy nghĩ trước khi code.md  # Hướng dẫn hành vi AI
│
├── config.py                        #   Source of truth: hằng số toàn dự án
├── evaluate.py                      #   So sánh DQN vs Fixed-Time Baseline
├── requirements.txt
└── .gitignore
```

---

## 4. Luồng hoạt động (Data Flow)

```
┌─────────────┐    TraCI API    ┌──────────────────┐   state (10-dim)   ┌─────────────┐
│             │ ◄─────────────► │                  │ ─────────────────► │             │
│    SUMO     │                 │  traffic_env.py  │                    │  DQN Agent  │
│  Simulator  │                 │  (Gym-like Env)  │ ◄───────────────── │  (PyTorch)  │
│             │                 │                  │   action (0 or 1)  │             │
└─────────────┘                 └──────────────────┘                    └─────────────┘
                                        │                                      │
                                 reward, info                           trainer/trainer.py
                                 (avg_wait, queue)                      CSVLogger, TensorBoard
```

### State (10 chiều)

```
[queue_N, queue_E, queue_S, queue_W,    ← 4 hướng, normalize [0,1]
 wait_N,  wait_E,  wait_S,  wait_W,     ← 4 hướng, normalize [0,1]
 phase_NS, phase_EW]                    ← one-hot encoding pha hiện tại
```

### Action (2 hành động)
- `0` = NS_green (Bắc-Nam xanh)
- `1` = EW_green (Đông-Tây xanh)
- Yellow phase (3s) được env **tự động chèn** khi cần chuyển pha

### Reward function
```
reward = -(queue/10 + 0.5 × wait/100) + bonus_queue
```

---

## 5. Thông số kỹ thuật Agent (Member 2)

| Tham số | Giá trị |
|---|---|
| State dim | 10 = 4 queue_norm + 4 wait_norm + 2 phase_one_hot |
| Action dim | 2 (0=NS_green, 1=EW_green) |
| Network | **Dueling DQN** (hidden_dim=128, sub-streams: 64) |
| Loss function | **Huber (SmoothL1Loss)** |
| Learning rate | 1e-4 (Adam) |
| Gamma | 0.99 |
| Epsilon | 1.0 → 0.01 (decay=0.995, 500 ep → ε≈0.08) |
| Batch size | 64 |
| Memory capacity | 50,000 transitions (FIFO deque) |
| Target update | Hard update mỗi 10 episode |
| Gradient clipping | max_norm=10.0 |
| Seed mặc định | 42 |
| Weight init | He (Kaiming) initialization |

---

## 6. Phân công & Trạng thái

| Module | Owner | Trạng thái |
|---|---|---|
| `sumo/*` | Member 1 | ✅ Hoàn thành — 3 kịch bản low/med/high + eval, baseline program |
| `env/traffic_env.py` | Member 3 | ✅ Hoàn thành — TraCI, state 10-dim, yellow tự động |
| `env/reward.py` | Member 3 | ✅ Hoàn thành — Huber-friendly, bonus giảm queue |
| `trainer/trainer.py` | Member 3 | ✅ Hoàn thành — CSVLogger, checkpoint, baseline runner |
| `utils/logger.py` | Member 3 | ✅ Hoàn thành — real-time flush |
| `utils/visualizer.py` | Member 3 | ✅ Hoàn thành — learning curve, comparison bar |
| `agent/network.py` | Member 2 | ✅ Hoàn thành — QNetwork + DuelingQNetwork, He init |
| `agent/memory.py` | Member 2 | ✅ Hoàn thành — ReplayBuffer FIFO, typed |
| `agent/dqn_agent.py` | Member 2 | ✅ Hoàn thành — Dueling DQN, Huber loss, 7/7 tests |
| `config.py` | Member 2 | ✅ Hoàn thành — source of truth, load_env helper |
| `evaluate.py` | Member 2 | ✅ Hoàn thành — DQN vs Baseline, CSV + biểu đồ |
| `tests/test_agent.py` | Member 2 | ✅ Hoàn thành — 7/7 tests PASSED |

---

## 7. Các lệnh thường dùng

```powershell
# Kích hoạt venv (BẮT BUỘC mỗi session)
.\venv\Scripts\activate

# Training với SUMO thực (entry point chính)
python trainer/trainer.py --sumo

# Training không cần SUMO (DummyEnv, để test agent nhanh)
python trainer/trainer.py

# Đánh giá DQN vs Fixed-Time Baseline (cần SUMO)
python evaluate.py --sumo --model outputs/models/dqn_best.pth --episodes 5

# Theo dõi training (mở http://localhost:6006)
tensorboard --logdir=runs/

# Chạy unit tests (không cần SUMO)
python tests/test_agent.py
```

---

## 8. Quy ước lập trình

### Ngôn ngữ & Encoding
- Code Python tuân thủ **PEP 8**
- Encoding: **UTF-8**
- Comment: **tiếng Việt**; docstring có thể tiếng Anh

### Đặt tên

| Thành phần | Quy tắc | Ví dụ |
|---|---|---|
| Biến, hàm | `snake_case` | `get_queue_length()`, `total_reward` |
| Hằng số | `UPPER_SNAKE_CASE` | `TLS_ID`, `STATE_DIM` |
| Class | `PascalCase` | `TrafficEnv`, `DQNAgent` |
| File Python | `snake_case.py` | `traffic_env.py`, `dqn_agent.py` |

### Quy tắc quan trọng
- **KHÔNG** sửa `map.net.xml` bằng tay — sửa `nodes.nod.xml` / `edges.edg.xml` rồi chạy `netconvert`
- **KHÔNG** thay đổi ID TLS, lane sau khi đã freeze
- **KHÔNG** hardcode đường dẫn tuyệt đối
- **KHÔNG** commit: `venv/`, `__pycache__/`, `runs/`, `outputs/`, `.env`
- **NÊN** dùng `type hints` và `docstring` cho mọi hàm/class

---

## 9. Git Workflow

### Branching
```
main          ← Branch ổn định
├── huyhung   ← Branch Member 2
├── env       ← Branch Member 3
└── sumo      ← Branch Member 1
```

### Commit Message Format
```
<loại>: <mô tả ngắn>
```

| Loại | Khi dùng |
|---|---|
| `feat` | Thêm tính năng mới |
| `fix` | Sửa lỗi |
| `docs` | Cập nhật tài liệu |
| `refactor` | Tái cấu trúc (không đổi logic) |
| `test` | Thêm/sửa test |

### Checklist trước khi merge / nộp bài
- [x] Code chạy được không hardcode path
- [x] Không có file thừa trong commit
- [x] `requirements.txt` đã cập nhật
- [x] Comment/docstring đã viết đủ
- [x] SUMO simulation không crash
- [x] Kết quả metric đã ghi vào `outputs/`

---

## 10. Các mốc bàn giao

| Tuần | Mốc | Trạng thái |
|---|---|---|
| W1 | Setup SUMO, clone chạy được | ✅ Hoàn thành |
| W2 | Baseline hoạt động, env kết nối | ✅ Hoàn thành |
| W3 | Training end-to-end không crash | ✅ Hoàn thành |
| W4 | Có số liệu so sánh baseline vs DQN | ✅ Hoàn thành — DQN tốt hơn 69.6% |
| W5 | Fix lỗi, tối ưu, hoàn thiện báo cáo | ✅ Hoàn thành |

---

## 11. Lỗi thường gặp

| Lỗi | Nguyên nhân | Giải pháp |
|---|---|---|
| `ModuleNotFoundError` | Chưa kích hoạt venv | `.\venv\Scripts\activate` |
| `UnicodeEncodeError` | Windows terminal CP1252 | `$env:PYTHONIOENCODING="utf-8"` |
| `SUMO_HOME not set` | Biến môi trường chưa cấu hình | Thêm `SUMO_HOME` vào System Env |
| `RuntimeError: Missing key` khi load model | Sai kiến trúc DQN | Đảm bảo `USE_DUELING` khớp train vs eval |
| `AttributeError: DummyEnv has no sumocfg` | `run_baseline()` với DummyEnv | Dùng `load_env(use_sumo=True)` |
| `NaN loss` | LR quá cao | Giảm LR, kiểm tra gradient clipping |
| `KeyError: config_eval.sumocfg` | File SUMO eval chưa tạo | Tạo `sumo/config_eval.sumocfg` hoặc đổi `DEFAULT_SCENARIO="med"` |
