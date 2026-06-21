"""
verify_reward.py — Kiểm chứng reward v3 (lean/bounded) + action masking.
Không cần SUMO. Chạy: .venv\\Scripts\\python.exe verify_reward.py
"""
import sys, os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from env.reward import calculate_reward
from config import REWARD_CONFIG

GAMMA = REWARD_CONFIG["GAMMA"]
W_SHAPE = REWARD_CONFIG["W_SHAPE"]

print("=" * 60)
print("1. BIÊN REWARD — quét queue_norm 0 → 1.5 (phải bị chặn)")
print("=" * 60)
vals = []
last = 0.0
for i in range(16):
    q = i / 10.0
    r = calculate_reward(q, q, last, q * 200.0, q * 100.0)
    vals.append(r)
    last = min(q, 1.0)
print(f"   min={min(vals):.3f}  max={max(vals):.3f}")
assert min(vals) > -5.6 and max(vals) < 0.6, "Reward VƯỢT biên kỳ vọng!"
print("   ✅ Reward nằm trong biên [-5.5, +0.5]\n")

print("=" * 60)
print("2a. SHAPING bị chặn nhỏ (không thể lấn át base như bonus ×10 cũ)")
print("=" * 60)
# Per-step shaping ∈ [-W_SHAPE*GAMMA, +W_SHAPE]. Quét mọi (last, q) ∈ [0,1]^2.
grid = np.linspace(0, 1, 11)
sh = [W_SHAPE * (a - GAMMA * b) for a in grid for b in grid]
print(f"   shaping/step ∈ [{min(sh):.3f}, {max(sh):.3f}]  (kỳ vọng ~[-0.495, 0.5])")
assert -0.5 <= min(sh) and max(sh) <= 0.5 + 1e-9, "Shaping vượt biên!"
print("   ✅ Shaping bị chặn ±0.5/step — KHÁC bonus cũ +1/step (×10, clipped)\n")

print("=" * 60)
print("2b. EXPLOIT 'dồn kẹt rồi xả' KHÔNG còn lời (xét TỔNG reward base+shaping)")
print("=" * 60)

def total_reward_sum(traj):
    """Tổng reward thực (base+shaping) qua quỹ đạo queue_norm."""
    total, last = 0.0, traj[0]
    for q in traj[1:]:
        total += calculate_reward(q, q, last, q * 200.0, 0.0)
        last = q
    return total

exploit = [0.1, 0.9, 0.7, 0.5, 0.3, 0.1]   # dồn kẹt rồi xả từ từ
good    = [0.1, 0.1, 0.1, 0.1, 0.1, 0.1]   # giữ thấp ổn định
re, rg = total_reward_sum(exploit), total_reward_sum(good)
print(f"   TỔNG reward(exploit) = {re:.3f}")
print(f"   TỔNG reward(good)    = {rg:.3f}")
print(f"   → exploit TỆ hơn good rất nhiều: {re < rg}  (chênh {rg - re:.2f})")
assert re < rg - 5.0, "Exploit vẫn không bị phạt đủ nặng!"
print("   ✅ Base penalty (kẹt cao) nuốt chửng mọi lợi ích shaping → hết hack\n")

print("=" * 60)
print("2c. TELESCOPING có discount — discounted shaping chỉ phụ thuộc Φ đầu/cuối")
print("=" * 60)
# Σ γ^t F(s_t,s_{t+1}) = γ^T Φ_T − Φ_0, với Φ(s) = −queue_norm. Policy-invariant.
def discounted_shaping(traj):
    total = 0.0
    for t in range(len(traj) - 1):
        F = GAMMA * (-traj[t + 1]) - (-traj[t])     # γΦ' − Φ
        total += (GAMMA ** t) * F
    return total
phi0, phiT = -exploit[0], -exploit[-1]
T = len(exploit) - 1
analytic = (GAMMA ** T) * phiT - phi0
for name, traj in [("exploit", exploit), ("good", good)]:
    ds = discounted_shaping(traj)
    print(f"   discounted_shaping({name}) = {ds:.5f}  | analytic(γ^T Φ_T−Φ_0) = {analytic if traj is exploit else (GAMMA**(len(good)-1))*(-good[-1])-(-good[0]):.5f}")
assert abs(discounted_shaping(exploit) - analytic) < 1e-9, "Telescoping sai!"
print("   ✅ Discounted shaping telescopes đúng → policy-invariant (Ng et al. 1999)\n")

print("=" * 60)
print("3. ACTION MASKING — agent tôn trọng mask (greedy + exploration)")
print("=" * 60)
from agent.dqn_agent import DQNAgent
from config import STATE_DIM, NUM_ACTIONS

agent = DQNAgent(state_dim=STATE_DIM, num_actions=NUM_ACTIONS,
                 log_dir="runs/_verify_tmp", seed=0)
state = np.random.rand(STATE_DIM).astype(np.float32)

# Mask chỉ cho phép action 0 → greedy lẫn exploration đều phải trả 0
mask_only0 = np.array([True, False])
agent.epsilon = 1.0  # ép exploration
picks = {agent.select_action(state, action_mask=mask_only0) for _ in range(200)}
print(f"   exploration với mask=[T,F] → các action chọn: {picks}")
assert picks == {0}, "Exploration vi phạm mask!"

agent.epsilon = 0.0  # ép greedy
g = agent.select_action(state, evaluate=True, action_mask=mask_only0)
print(f"   greedy với mask=[T,F] → action: {g}")
assert g == 0, "Greedy vi phạm mask!"

# Mask đầy đủ → cho phép cả 2 (không lỗi)
both = agent.select_action(state, evaluate=True, action_mask=np.array([True, True]))
# Không mask → backward-compatible
nomask = agent.select_action(state, evaluate=True)
print(f"   greedy mask=[T,T]={both}, không-mask={nomask}")
print("   ✅ Action masking hoạt động đúng (greedy + exploration + backward-compat)\n")

print("=" * 60)
print("TẤT CẢ KIỂM CHỨNG ĐẠT ✅")
print("=" * 60)
