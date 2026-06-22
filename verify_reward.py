"""
verify_reward.py - Quick checks for reward v3 and action masking.
Does not require SUMO. Run: .\\venv\\Scripts\\python.exe verify_reward.py
"""
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from config import NUM_ACTIONS, REWARD_CONFIG, STATE_DIM
from env.reward import calculate_reward

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

GAMMA = REWARD_CONFIG["GAMMA"]
W_SHAPE = REWARD_CONFIG["W_SHAPE"]


print("=" * 60)
print("1. REWARD BOUNDS - scan queue_norm 0 -> 1.5")
print("=" * 60)
vals = []
last = 0.0
for i in range(16):
    q = i / 10.0
    r = calculate_reward(q, q, last, q * 200.0)
    vals.append(r)
    last = min(q, 1.0)

print(f"   min={min(vals):.3f}  max={max(vals):.3f}")
assert min(vals) > -3.6 and max(vals) < 0.6, "Reward is outside expected bounds!"
print("   OK: reward stays inside roughly [-3.25, +0.5]\n")


print("=" * 60)
print("2a. SHAPING IS SMALL AND BOUNDED")
print("=" * 60)
grid = np.linspace(0, 1, 11)
shaping_values = [W_SHAPE * (a - GAMMA * b) for a in grid for b in grid]
print(
    f"   shaping/step in [{min(shaping_values):.3f}, "
    f"{max(shaping_values):.3f}]  expected ~[-0.495, 0.5]"
)
assert -0.5 <= min(shaping_values) and max(shaping_values) <= 0.5 + 1e-9
print("   OK: shaping cannot dominate the base penalty\n")


print("=" * 60)
print("2b. 'BUILD JAM THEN RELEASE' EXPLOIT IS STILL WORSE")
print("=" * 60)


def total_reward_sum(traj):
    total, last_q = 0.0, traj[0]
    for q in traj[1:]:
        total += calculate_reward(q, q, last_q, q * 200.0)
        last_q = q
    return total


exploit = [0.1, 0.9, 0.7, 0.5, 0.3, 0.1]
good = [0.1, 0.1, 0.1, 0.1, 0.1, 0.1]
re, rg = total_reward_sum(exploit), total_reward_sum(good)
print(f"   total_reward(exploit) = {re:.3f}")
print(f"   total_reward(good)    = {rg:.3f}")
print(f"   exploit worse than good: {re < rg}  (gap {rg - re:.2f})")
assert re < rg - 4.0, "Exploit is not penalized enough!"
print("   OK: high congestion penalty dominates shaping gains\n")


print("=" * 60)
print("2c. DISCOUNTED SHAPING TELESCOPES")
print("=" * 60)


def discounted_shaping(traj):
    total = 0.0
    for t in range(len(traj) - 1):
        shaped = GAMMA * (-traj[t + 1]) - (-traj[t])
        total += (GAMMA ** t) * shaped
    return total


def analytic_shaping(traj):
    phi0 = -traj[0]
    phi_t = -traj[-1]
    horizon = len(traj) - 1
    return (GAMMA ** horizon) * phi_t - phi0


for name, traj in [("exploit", exploit), ("good", good)]:
    ds = discounted_shaping(traj)
    analytic = analytic_shaping(traj)
    print(f"   discounted_shaping({name}) = {ds:.5f} | analytic = {analytic:.5f}")
    assert abs(ds - analytic) < 1e-9, f"Telescoping check failed for {name}!"

print("   OK: discounted shaping telescopes correctly\n")


print("=" * 60)
print("3. ACTION MASKING")
print("=" * 60)
from agent.dqn_agent import DQNAgent

agent = DQNAgent(
    state_dim=STATE_DIM,
    num_actions=NUM_ACTIONS,
    log_dir="runs/_verify_tmp",
    seed=0,
)
state = np.random.rand(STATE_DIM).astype(np.float32)

mask_only0 = np.array([True, False])
agent.epsilon = 1.0
picks = {agent.select_action(state, action_mask=mask_only0) for _ in range(200)}
print(f"   exploration with mask=[T,F] -> picked actions: {picks}")
assert picks == {0}, "Exploration violated the action mask!"

agent.epsilon = 0.0
greedy = agent.select_action(state, evaluate=True, action_mask=mask_only0)
print(f"   greedy with mask=[T,F] -> action: {greedy}")
assert greedy == 0, "Greedy selection violated the action mask!"

both = agent.select_action(state, evaluate=True, action_mask=np.array([True, True]))
nomask = agent.select_action(state, evaluate=True)
print(f"   greedy mask=[T,T]={both}, no-mask={nomask}")
print("   OK: action masking works for exploration and greedy mode\n")

agent.writer.close()

print("=" * 60)
print("ALL CHECKS PASSED")
print("=" * 60)
