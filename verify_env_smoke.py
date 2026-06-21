"""
verify_env_smoke.py — Smoke test env v3 với SUMO thật + min-green compliance.
Chạy: .venv\\Scripts\\python.exe verify_env_smoke.py
"""
import sys, os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from env.traffic_env import TrafficEnv
from agent.dqn_agent import DQNAgent
from config import STATE_DIM, NUM_ACTIONS, MIN_GREEN_TIME

print(f"MIN_GREEN_TIME = {MIN_GREEN_TIME}s")
env = TrafficEnv(scenario="low", use_gui=False, max_steps=600)
agent = DQNAgent(state_dim=STATE_DIM, num_actions=NUM_ACTIONS,
                 log_dir="runs/_smoke_tmp", seed=1)
agent.epsilon = 0.5  # vừa explore vừa exploit để test mask cả 2 nhánh

state = env.reset()
rewards, violations, switches, steps = [], 0, 0, 0
done = False
while not done:
    phase_before = env.current_phase
    dur_before = env.current_phase_duration
    mask = env.get_action_mask()
    action = agent.select_action(state, action_mask=mask)
    next_state, reward, done = env.step(action)
    rewards.append(reward)
    # Kiểm tra min-green: nếu vừa đổi pha thì pha cũ PHẢI đã chạy >= MIN_GREEN
    if env.current_phase != phase_before:
        switches += 1
        if dur_before < MIN_GREEN_TIME:
            violations += 1
            print(f"  ⚠️ VI PHẠM min-green: đổi pha sau {dur_before}s (<{MIN_GREEN_TIME})")
    state = next_state
    steps += 1
env.close()

r = np.array(rewards)
print(f"\nSteps={steps}  switches={switches}  violations={violations}")
print(f"Reward/step: min={r.min():.3f} max={r.max():.3f} mean={r.mean():.3f}")
print(f"Tổng reward episode = {r.sum():.2f}")

assert violations == 0, f"Có {violations} vi phạm min-green — masking KHÔNG hoạt động!"
assert r.min() >= -5.6 and r.max() <= 0.6, "Reward/step vượt biên kỳ vọng!"
assert np.isfinite(r).all(), "Reward chứa NaN/Inf!"
print("\n✅ SMOKE TEST ĐẠT: env chạy ổn, reward bounded, min-green tuân thủ 100%.")
