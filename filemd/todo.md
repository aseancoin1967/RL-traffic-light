# TODO — Member 2 (DQN Agent)

> Cập nhật: 2026-06-17 | Legend: ✅ Hoàn thành · ⏳ Đang làm · ❌ Chưa làm

---

## Giai đoạn 1 — Xây dựng module Agent (Tuần 1-2)

- [x] `agent/network.py` — QNetwork cơ bản (`forward` → q_values)
- [x] `agent/network.py` — DuelingQNetwork (V(s) + A(s,a) - mean(A))
- [x] `agent/network.py` — He (Kaiming) initialization cho cả 2 mạng
- [x] `agent/memory.py` — ReplayBuffer: `add()`, `sample()`, `is_ready()`
- [x] `agent/memory.py` — Typed Transition tuple alias
- [x] `agent/dqn_agent.py` — Khởi tạo 2 mạng (q_network + target_network)
- [x] `agent/dqn_agent.py` — `select_action(state, evaluate=False)` epsilon-greedy
- [x] `agent/dqn_agent.py` — `store()` + `store_transition()` (alias tương thích trainer)
- [x] `agent/dqn_agent.py` — `learn()` → Bellman update, trả dict metrics
- [x] `agent/dqn_agent.py` — Gradient clipping (`max_norm=10.0`)
- [x] `agent/dqn_agent.py` — `decay_epsilon()` / `update_target_network_if_needed(ep)`
- [x] `agent/dqn_agent.py` — `save()` / `load()` hỗ trợ `map_location`
- [x] `agent/dqn_agent.py` — TensorBoard logging (Loss, Q_mean, GradNorm, Epsilon)
- [x] `agent/dqn_agent.py` — Seed cố định (numpy/random/torch, mặc định 42)

---

## Giai đoạn 2 — Chuẩn hóa & tích hợp nhóm (Tuần 3)

- [x] Chuẩn hóa API khớp với `trainer/trainer.py` (Member 3)
- [x] `config.py` — source of truth: STATE_DIM=10, NUM_ACTIONS=2, USE_DUELING
- [x] `config.py` — TRAIN_CONFIG, SUMO_CONFIG, AGENT_CONFIG đầy đủ
- [x] `config.py` — `load_env(use_sumo, scenario, use_gui)` helper
- [x] `config.py` — `EnvProtocol` + `DummyEnv` để test không cần SUMO
- [x] Thêm `store_transition()` alias — tương thích trainer.py
- [x] Đổi Loss: MSE → **Huber (SmoothL1Loss)** — ổn định hơn với reward outliers
- [x] Bật **Dueling DQN** (`USE_DUELING=True` trong config)
- [x] Fix `evaluate.py`: truyền `use_dueling=USE_DUELING` khi load model
- [x] `tests/test_agent.py` — 7/7 tests PASSED

---

## Giai đoạn 3 — Training thực với SUMO (Tuần 4)

- [x] Chạy `python trainer/trainer.py --sumo` không crash
- [x] 500 episodes hoàn thành (epsilon cuối ~0.08)
- [x] Loss hội tụ: 2.04 → 0.04 (ổn định)
- [x] Best reward đạt: **-25.88**
- [x] Model lưu: `outputs/models/dqn_best.pth`
- [x] Log lưu: `outputs/logs/train_log.csv`
- [x] Chạy baseline: `outputs/logs/baseline_log.csv`

---

## Giai đoạn 4 — Đánh giá & so sánh

- [x] Chạy `python evaluate.py --sumo` — DQN vs Fixed-Time Baseline
- [x] Kết quả: DQN tốt hơn baseline **94.5% reward**, giảm **69.6% waiting time**
- [x] Xuất `outputs/logs/evaluation_results.csv`
- [x] Xuất `outputs/plots/dqn_vs_baseline.png`

---

## Kết quả cuối

| Metric | DQN | Baseline | Cải thiện |
|---|---|---|---|
| Avg Reward | -27.75 | -503.27 | **+94.5%** |
| Avg Wait Time | 242.2s | 797.1s | **-69.6%** |
| Best Reward | -25.88 | — | — |
| Loss (cuối) | ~0.04 | — | — |
| Epsilon (cuối) | ~0.08 | — | — |

---

## Các fix quan trọng đã thực hiện

| Ngày | Fix | Lý do |
|---|---|---|
| 24/04 | Thêm `store_transition()` alias | Tương thích trainer.py Member 3 |
| 24/04 | `learn()` trả `dict` thay `float` | Trainer cần metrics chi tiết |
| 29/04 | Fix comment `state_dim=8→10`, `action_dim=4→2` | Đồng bộ với traffic_env.py |
| 29/04 | Xóa auto target update trong `learn()` | Tránh update 2 lần với trainer |
| 29/04 | Đổi MSE → Huber Loss | Reward có outliers khi kẹt xe |
| 29/04 | Bật Dueling DQN | Tách V(s)+A(s,a) tốt hơn cho traffic |
| 29/04 | Fix `evaluate.py` load Dueling model | Khớp kiến trúc với model đã save |
| 29/04 | Tăng `NUM_EPISODES` 200→500 | Epsilon hội tụ về 0.08 thay vì 0.37 |
| 17/06 | Cập nhật tài liệu filemd | Đồng bộ với code thực tế |

---

## Không cần làm thêm

- `train.py` — đã thay bằng `trainer/trainer.py` (Member 3), không cần maintain
- MockAgent — đã xóa khỏi trainer.py
- DummyEnv — vẫn giữ trong config.py để test nhanh không cần SUMO

---

## Ý tưởng nâng cấp (tùy chọn — xem `creative_ideas.md`)

- [ ] **Double DQN** — tránh overestimation Q-value (10-20 phút)
- [ ] **Soft Target Update** (Polyak averaging) — ổn định hơn hard update
- [ ] **Learning Rate Scheduler** — giảm LR khi gần hội tụ
- [ ] **Rolling Average Checkpoint** — lưu model khi avg(10 ep) đạt kỷ lục
- [ ] **Prioritized Experience Replay** — rất khó, cần viết lại memory.py
