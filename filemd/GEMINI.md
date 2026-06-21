# GEMINI.md — Project Context for Antigravity AI

> File này giúp AI (Antigravity) hiểu toàn bộ ngữ cảnh dự án ngay từ đầu.
> Cập nhật lần cuối: 2026-06-17

---

## 🎯 Dự án

**Tên:** BTL_AIT2004_2
**Môn:** Cơ sở Trí tuệ Nhân tạo (AIT2004)
**Nhóm:** Nhóm 14
**Mục tiêu:** Xây dựng hệ thống điều khiển đèn giao thông thông minh bằng **Dueling DQN** kết hợp với trình mô phỏng **SUMO**. So sánh với phương pháp Fixed-Time Baseline.

---

## 👤 Người dùng hiện tại

- **Vai trò:** Member 2
- **Phụ trách:** `agent/`, `config.py`, `evaluate.py`, `tests/test_agent.py`

| File | Nhiệm vụ | Trạng thái |
|---|---|---|
| `agent/network.py` | QNetwork + DuelingQNetwork | ✅ Hoàn thành |
| `agent/memory.py` | ReplayBuffer FIFO (50,000) | ✅ Hoàn thành |
| `agent/dqn_agent.py` | DQNAgent — API chuẩn hóa hoàn chỉnh | ✅ Hoàn thành |
| `config.py` | Source of truth toàn dự án | ✅ Hoàn thành |
| `evaluate.py` | So sánh DQN vs Baseline, CSV + biểu đồ | ✅ Hoàn thành |
| `tests/test_agent.py` | 7/7 unit tests PASSED | ✅ Hoàn thành |

---

## 🤝 Phân công nhóm

| Module | Owner | Trạng thái |
|---|---|---|
| `sumo/` | Member 1 | ✅ Hoàn thành (3 kịch bản low/med/high + eval) |
| `env/traffic_env.py`, `env/reward.py` | Member 3 | ✅ Hoàn thành |
| `trainer/trainer.py`, `utils/` | Member 3 | ✅ Hoàn thành |
| `agent/`, `config.py`, `evaluate.py` | Member 2 | ✅ Hoàn thành |

---

## 📊 Kết quả thực nghiệm (kịch bản med, 500 episodes)

| Metric | DQN Agent | Fixed-Time Baseline | Cải thiện |
|---|---|---|---|
| Avg Total Reward | **-27.75** | -503.27 | **+94.5%** |
| Avg Waiting Time | **242.2s** | 797.1s | **-69.6%** |
| Best Reward | -25.88 | — | — |
| Loss cuối training | ~0.04 (từ 2.04) | — | — |
| Epsilon cuối | ~0.08 | — | — |

---

## 🏗️ Kiến trúc Agent chi tiết (Member 2)

| Tham số | Giá trị |
|---|---|
| State dim | 10 = 4 queue_norm + 4 wait_norm + 2 phase_one_hot |
| Action dim | 2 (0=NS_green, 1=EW_green; env tự chèn yellow 3s) |
| Network | **Dueling DQN** (shared 128 → sub-streams 64 → output) |
| Loss function | **Huber (SmoothL1Loss)** — ổn định với reward outliers |
| Learning rate | 1e-4 (Adam) |
| Gamma | 0.99 |
| Epsilon | 1.0 → 0.01 (decay=0.995, 500 ep → epsilon≈0.08) |
| Batch size | 64 |
| Memory | 50,000 transitions (deque FIFO) |
| Target update | Hard update mỗi 10 episode |
| Gradient clipping | max_norm=10.0 |
| Weight init | He (Kaiming) initialization |
| Seed | 42 |

---

## 🔄 Luồng hoạt động

```
SUMO Simulator
     ↕ (TraCI)
env/traffic_env.py  →  state: [q0,q1,q2,q3, w0,w1,w2,w3, p0,p1] (10-dim)
                    →  reward = -(queue/10 + 0.5×wait/100) + bonus_queue
     ↕
agent/dqn_agent.py
     ├── network.py:  DuelingQNetwork Q(s,a) = V(s) + [A(s,a) - mean(A)]
     ├── memory.py:   ReplayBuffer lưu (s, a, r, s', done)
     └── learn():     Huber loss, Bellman target → update weights
     ↕
trainer/trainer.py   →  CSVLogger + TensorBoard + checkpoint
```

---

## 📁 Cấu trúc dự án (thực tế)

```
BTL_AIT2004_2/
├── agent/                          # 👤 Member 2
│   ├── dqn_agent.py                #   DQNAgent hoàn chỉnh
│   ├── memory.py                   #   ReplayBuffer
│   ├── network.py                  #   QNetwork + DuelingQNetwork
│   └── README.md
├── env/                            # 👤 Member 3
│   ├── traffic_env.py              #   SUMO TraCI Gym-like Environment
│   └── reward.py                   #   Hàm tính reward
├── trainer/                        # 👤 Member 3
│   ├── trainer.py                  #   Training loop chính
│   └── __init__.py
├── utils/                          # 👤 Member 3
│   ├── logger.py                   #   CSVLogger
│   └── visualizer.py               #   Vẽ biểu đồ learning curve
├── sumo/                           # 👤 Member 1
│   ├── map.net.xml                 #   Mạng đường ngã tư
│   ├── additional.add.xml          #   Fixed-time program (baseline)
│   ├── config_low/med/high/eval.sumocfg  # 4 kịch bản
│   └── routes_low/med/high.rou.xml
├── outputs/
│   ├── models/dqn_best.pth         #   Model tốt nhất
│   ├── logs/train_log.csv
│   ├── logs/baseline_log.csv
│   ├── logs/evaluation_results.csv
│   └── plots/dqn_vs_baseline.png
├── tests/
│   └── test_agent.py               #   7/7 unit tests
├── filemd/                         #   Tài liệu nội bộ nhóm
├── config.py                       #   Source of truth toàn dự án
├── evaluate.py                     #   So sánh DQN vs Baseline
└── requirements.txt
```

---

## ⚙️ Lệnh thường dùng

```powershell
# Kích hoạt venv (BẮT BUỘC mỗi session)
.\venv\Scripts\activate

# Training với SUMO thực (entry point chính)
python trainer/trainer.py --sumo

# Training test không cần SUMO (DummyEnv)
python trainer/trainer.py

# Đánh giá so sánh DQN vs Baseline
python evaluate.py --sumo --model outputs/models/dqn_best.pth --episodes 5

# Theo dõi training (mở http://localhost:6006)
tensorboard --logdir=runs/

# Chạy unit tests
python tests/test_agent.py
```

---

## 🔌 API Agent (đã chuẩn hóa, dùng chung với trainer.py)

```python
from agent.dqn_agent import DQNAgent
from config import STATE_DIM, NUM_ACTIONS, USE_DUELING

agent = DQNAgent(state_dim=STATE_DIM, num_actions=NUM_ACTIONS, use_dueling=USE_DUELING)

# Chọn action
action = agent.select_action(state)               # epsilon-greedy (training)
action = agent.select_action(state, evaluate=True) # greedy (evaluation mode)

# Lưu transition vào buffer
agent.store(state, action, reward, next_state, done)
agent.store_transition(...)  # alias — tương thích trainer.py

# Học một bước
metrics = agent.learn()  # → dict {"loss", "q_mean", "grad_norm"} | None

# Cuối episode
agent.decay_epsilon()
agent.update_target_network_if_needed(episode)
agent.log_episode(episode, total_reward, total_wait)

# Save/Load model
agent.save("outputs/models/model.pth")
agent.load("outputs/models/model.pth")
```

---

## ⚠️ Lỗi thường gặp

| Lỗi | Nguyên nhân | Giải pháp |
|---|---|---|
| `ModuleNotFoundError` | Chưa kích hoạt venv | `.\venv\Scripts\activate` |
| `UnicodeEncodeError` | Windows terminal CP1252 | `$env:PYTHONIOENCODING="utf-8"` |
| `SUMO_HOME not set` | Biến môi trường chưa cấu hình | Thêm `SUMO_HOME` vào System Env |
| `RuntimeError: Missing key` khi load model | Sai kiến trúc (Dueling vs Standard) | Đảm bảo `USE_DUELING` khớp giữa train và eval |
| `NaN loss` | LR quá cao hoặc gradient exploding | Giảm LR, kiểm tra `clip_grad_norm_` |
| `AttributeError: DummyEnv has no sumocfg` | Gọi `run_baseline()` với DummyEnv | Dùng `load_env(use_sumo=True)` |
| `KeyError` khi load scenario "eval" | File `config_eval.sumocfg` chưa tạo | Tạo file SUMO hoặc đổi DEFAULT_SCENARIO |

---

## 📚 Tài liệu tham khảo

- [PyTorch DQN Tutorial](https://pytorch.org/tutorials/intermediate/reinforcement_q_learning.html)
- [SUMO TraCI Docs](https://sumo.dlr.de/docs/TraCI/)
- [Dueling Network Architectures — Wang et al. 2016](https://arxiv.org/abs/1511.06581)
- [filemd/todo.md](./todo.md) — Kế hoạch & checklist theo giai đoạn
- [filemd/member2.md](./member2.md) — Tiến độ & kết quả Member 2
- [filemd/overview.md](./overview.md) — Hướng dẫn tổng thể nhóm
- [filemd/creative_ideas.md](./creative_ideas.md) — Ý tưởng nâng cấp kỹ thuật
