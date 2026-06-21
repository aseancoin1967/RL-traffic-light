# Member 2 — Tiến độ & Kết quả

> Cập nhật: 2026-06-17

---

## Trạng thái tổng quan: ✅ HOÀN THÀNH

---

## Checklist công việc

### Module Agent (`agent/`)
- [x] `agent/network.py` — QNetwork (FC: 10→128→128→2)
- [x] `agent/network.py` — DuelingQNetwork (shared 10→128 → value 64→1 & advantage 64→2)
- [x] `agent/network.py` — He (Kaiming) initialization cho cả 2 kiến trúc
- [x] `agent/memory.py` — ReplayBuffer (capacity 50,000, FIFO deque)
- [x] `agent/memory.py` — Typed `Transition` alias, đầy đủ docstring
- [x] `agent/dqn_agent.py` — DQNAgent hoàn chỉnh, API chuẩn hóa
- [x] `tests/test_agent.py` — 7/7 tests PASSED

### Config & Evaluate
- [x] `config.py` — source of truth dùng chung: STATE_DIM, NUM_ACTIONS, USE_DUELING
- [x] `config.py` — SUMO_CONFIG, TRAIN_CONFIG, AGENT_CONFIG đầy đủ
- [x] `config.py` — `EnvProtocol`, `DummyEnv`, `load_env()` helper
- [x] `evaluate.py` — DQN vs Fixed-Time Baseline, CSV + biểu đồ seaborn

### Tích hợp với nhóm
- [x] API đồng bộ với `trainer/trainer.py` (Member 3):
  - `select_action(state, evaluate=False)`
  - `store(state, action, reward, next_state, done)`
  - `store_transition(...)` — alias tương thích trainer.py
  - `learn() → dict {"loss", "q_mean", "grad_norm"} | None`
  - `decay_epsilon()` / `update_target_network_if_needed(episode)`
  - `save(path)` / `load(path, map_location=None)`

### Training thực với SUMO
- [x] Chạy `python trainer/trainer.py --sumo` — không crash
- [x] 500 episodes hoàn thành, loss hội tụ về ~0.04
- [x] Best model lưu tại `outputs/models/dqn_best.pth`
- [x] Log lưu tại `outputs/logs/train_log.csv`

### Đánh giá kết quả
- [x] Chạy `python evaluate.py --sumo --model outputs/models/dqn_best.pth`
- [x] Biểu đồ so sánh xuất tại `outputs/plots/dqn_vs_baseline.png`
- [x] CSV kết quả tại `outputs/logs/evaluation_results.csv`

---

## Thông số kỹ thuật cuối

| Tham số | Giá trị |
|---|---|
| State dim | 10 (4 queue_norm + 4 wait_norm + 2 phase_one_hot) |
| Action dim | 2 (0=NS_green, 1=EW_green) |
| Network | Dueling DQN (shared→128 ReLU, sub-streams→64 ReLU → V:1, A:2) |
| Loss function | Huber (SmoothL1Loss) |
| Weight init | He (Kaiming) initialization |
| Learning rate | 1e-4 (Adam) |
| Gamma | 0.99 |
| Epsilon | 1.0 → 0.01 (decay=0.995, 500 ep) |
| Batch size | 64 |
| Memory capacity | 50,000 (FIFO deque) |
| Target update | Hard update mỗi 10 episode |
| Gradient clipping | max_norm=10.0 |
| Seed mặc định | 42 |

---

## Kết quả thực nghiệm (kịch bản med, 500 episodes)

| Metric | DQN (Agent) | Fixed-Time (Baseline) |
|---|---|---|
| Avg Total Reward | **-32.79** | -77.45 |
| Avg Total Waiting Time | **1278.0 s** | 5250.8 s |

> **Nhận xét:**
> - Reward cải thiện **+57.7%**.
> - Tổng thời gian chờ (Total Waiting Time) giảm **-75.7%**.
> - Epsilon cuối cùng: **0.08** (đủ thấp để khai thác hiệu quả).
> - Loss cuối cùng: **0.15** (hội tụ cực tốt).

---

## File đầu ra

| File | Mô tả |
|---|---|
| `outputs/models/dqn_best.pth` | Model tốt nhất sau training |
| `outputs/logs/train_log.csv` | Log reward/loss/epsilon mỗi episode |
| `outputs/logs/baseline_log.csv` | Log baseline fixed-time |
| `outputs/logs/evaluation_results.csv` | Kết quả so sánh DQN vs Baseline |
| `outputs/plots/dqn_vs_baseline.png` | Biểu đồ so sánh (seaborn darkgrid) |
