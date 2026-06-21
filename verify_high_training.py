"""
verify_high_training.py — Đo trực tiếp: việc train HIGH (ep151-500, epsilon thấp)
có thực sự hiệu quả không?

Đối chứng trên kịch bản HIGH:
  - dqn_phase1_ep150 : policy học CHỈ từ low/med (0 lần train high) → "warm-start"
  - dqn_final        : sau toàn bộ high-training (ep151-500)
  - FixedTime        : baseline đèn cố định

Nếu final >> ep150 trên high  → high-training hiệu quả (lo lắng KHÔNG thành hiện thực).
Nếu final ≈ ep150 trên high   → high-training vô ích (concern ĐÃ xảy ra).

Lưu ý: model train bằng reward CŨ, nhưng ta đo Avg Wait (chỉ số vật lý, độc lập
công thức reward) nên so sánh vẫn hợp lệ cho câu hỏi "high có train tốt không".

Chạy: .venv\\Scripts\\python.exe verify_high_training.py
"""
import sys, os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from env.traffic_env import TrafficEnv
from agent.dqn_agent import DQNAgent
from evaluate import run_evaluation_on_scenario, FixedTimeBaseline
from config import STATE_DIM, NUM_ACTIONS, USE_DUELING

SCENARIO = "high"
N_EPISODES = 3
MODELS = {
    "ep150 (0×high)": "outputs/models/dqn_phase1_ep150.pth",
    "final (full)":   "outputs/models/dqn_final.pth",
}

env = TrafficEnv(scenario=SCENARIO, use_gui=False)
results = {}

for label, path in MODELS.items():
    if not os.path.exists(path):
        print(f"[SKIP] {path} không tồn tại")
        continue
    agent = DQNAgent(state_dim=STATE_DIM, num_actions=NUM_ACTIONS,
                     use_dueling=USE_DUELING, log_dir="runs/_high_tmp", seed=7)
    agent.load(path)
    avg_r, avg_w, avg_t, avg_q, _ = run_evaluation_on_scenario(
        agent, env, SCENARIO, N_EPISODES, label)
    results[label] = (avg_w, avg_t, avg_q)

# Baseline fixed-time
baseline = FixedTimeBaseline()
avg_r, avg_w, avg_t, avg_q, _ = run_evaluation_on_scenario(
    baseline, env, SCENARIO, N_EPISODES, "FixedTime")
results["FixedTime"] = (avg_w, avg_t, avg_q)
env.close()

print("\n" + "=" * 64)
print(f"KẾT QUẢ TRÊN KỊCH BẢN {SCENARIO.upper()} (trung bình {N_EPISODES} episode)")
print("=" * 64)
print(f"{'Model':<18}{'AvgWait(s)':>12}{'Throughput':>12}{'MaxQueue':>10}")
for label, (w, t, q) in results.items():
    print(f"{label:<18}{w:>12.1f}{t:>12.0f}{q:>10.0f}")

# Phân tích
if "ep150 (0×high)" in results and "final (full)" in results:
    w150 = results["ep150 (0×high)"][0]
    wfin = results["final (full)"][0]
    wbase = results["FixedTime"][0]
    print("\n--- Phân tích ---")
    impr_vs150 = (w150 - wfin) / max(w150, 1e-9) * 100
    impr_vs_base = (wbase - wfin) / max(wbase, 1e-9) * 100
    print(f"Wait giảm nhờ high-training (ep150→final): {impr_vs150:+.1f}%")
    print(f"Wait final tốt hơn baseline:               {impr_vs_base:+.1f}%")
    if impr_vs150 > 10 and wfin < wbase:
        print("→ ✅ High-training HIỆU QUẢ: epsilon thấp KHÔNG cản học high.")
    elif wfin < wbase:
        print("→ ⚡ Final vẫn thắng baseline nhưng high-training cải thiện ít")
        print("    so với warm-start → concern có cơ sở, nên thử epsilon-bump.")
    else:
        print("→ 🚨 Final KHÔNG thắng baseline trên high → concern ĐÃ xảy ra.")
