"""
test_asym_adaptivity.py — Phép thử QUYẾT ĐỊNH: agent có thật sự thích nghi không?

Chạy agent đã train trên 2 chế độ demand và so sánh:
  - "high" : đối xứng hoàn hảo (NS = EW)           → kỳ vọng ~50/50 green share
  - "asym" : NS nặng ~7.5x EW (routes_asym)         → agent THÍCH NGHI phải dồn xanh cho NS

Nếu green-share của NS tăng rõ rệt khi sang "asym" → agent DÙNG per-direction state để
thích nghi; hành vi "giống đèn hẹn giờ" ở chế độ đối xứng chỉ là phản ứng ĐÚNG.
Nếu green-share vẫn ~50/50 bất chấp NS đông → agent BỎ QUA state → đây mới là bug thật.
"""

import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

if 'SUMO_HOME' in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
    if tools not in sys.path:
        sys.path.append(tools)

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import traci
from config import MODEL_SAVE_DIR, STATE_DIM, NUM_ACTIONS, USE_DUELING
from env.traffic_env import TrafficEnv
from agent.dqn_agent import DQNAgent

NS_EDGES = ["north_in", "south_in"]
EW_EDGES = ["east_in", "west_in"]


def run_scenario(agent, scenario: str) -> dict:
    env = TrafficEnv(scenario=scenario, use_gui=False)
    state = env.reset()

    ns_blocks = ew_blocks = 0          # số block (10s) thực sự phục vụ mỗi trục
    switches = 0
    steps = 0
    q_ns_sum = q_ew_sum = 0.0
    arrived = 0
    dur_ns, dur_ew = [], []            # độ dài pha khi pha đó KẾT THÚC (lúc switch)

    while True:
        phase_before = env.current_phase
        dur_before = env.current_phase_duration

        q_ns = sum(traci.edge.getLastStepHaltingNumber(e) for e in NS_EDGES)
        q_ew = sum(traci.edge.getLastStepHaltingNumber(e) for e in EW_EDGES)
        q_ns_sum += q_ns
        q_ew_sum += q_ew

        mask = env.get_action_mask()
        action = agent.select_action(state, evaluate=True, action_mask=mask)
        next_state, reward, done = env.step(action)

        # step_arrived: env đã cộng dồn getArrivedNumber() qua TỪNG sim-step trong block
        # (traffic_env.py) → đếm đúng. Gọi getArrivedNumber() ở đây chỉ thấy 1/ACTION_STEPS.
        arrived += env.last_info.get("step_arrived", 0)

        phase_after = env.current_phase
        if phase_after == 0:
            ns_blocks += 1
        elif phase_after == 2:
            ew_blocks += 1

        if phase_before != phase_after:
            switches += 1
            if phase_before == 0:
                dur_ns.append(dur_before)
            elif phase_before == 2:
                dur_ew.append(dur_before)

        state = next_state
        steps += 1
        if done:
            break

    env.close()
    total_blocks = ns_blocks + ew_blocks
    return {
        "scenario": scenario,
        "steps": steps,
        "ns_share": ns_blocks / max(total_blocks, 1) * 100,
        "ew_share": ew_blocks / max(total_blocks, 1) * 100,
        "switch_rate": switches / max(steps, 1) * 100,
        "avg_q_ns": q_ns_sum / max(steps, 1),
        "avg_q_ew": q_ew_sum / max(steps, 1),
        "avg_dur_ns": float(np.mean(dur_ns)) if dur_ns else float("nan"),
        "avg_dur_ew": float(np.mean(dur_ew)) if dur_ew else float("nan"),
        "arrived": arrived,
    }


def main():
    model_path = None
    for cand in ("dqn_final.pth", "dqn_best.pth"):
        p = os.path.join(MODEL_SAVE_DIR, cand)
        if os.path.exists(p):
            model_path = p
            break
    if model_path is None:
        print(f"[LỖI] Không tìm thấy model trong {MODEL_SAVE_DIR}")
        sys.exit(1)

    print(f"Model: {model_path}")
    agent = DQNAgent(state_dim=STATE_DIM, num_actions=NUM_ACTIONS, use_dueling=USE_DUELING)
    agent.load(model_path)
    agent.epsilon = 0.0

    hi  = run_scenario(agent, "high")      # đối xứng NS=EW
    ans = run_scenario(agent, "asym_ns")   # NS nặng
    aew = run_scenario(agent, "asym_ew")   # EW nặng

    W = 86
    print("\n" + "=" * W)
    print("  PHÉP THỬ ADAPTIVITY: green-share theo trục đông (mirror NS/EW)")
    print("=" * W)
    print(f"  {'Metric':<28}{'high (NS=EW)':>18}{'asym_ns (NS nặng)':>20}{'asym_ew (EW nặng)':>20}")
    print("  " + "-" * (W - 2))
    rows = [
        ("Avg queue NS (xe)",      'avg_q_ns'),
        ("Avg queue EW (xe)",      'avg_q_ew'),
        ("GREEN share NS (%)",     'ns_share'),
        ("GREEN share EW (%)",     'ew_share'),
        ("Avg pha NS khi đổi (s)", 'avg_dur_ns'),
        ("Avg pha EW khi đổi (s)", 'avg_dur_ew'),
        ("Switch rate (%)",        'switch_rate'),
        ("Throughput (xe thoát)",  'arrived'),
    ]
    for name, key in rows:
        fmt = "{:.1f}" if key != 'arrived' else "{}"
        print(f"  {name:<28}{fmt.format(hi[key]):>18}{fmt.format(ans[key]):>20}{fmt.format(aew[key]):>20}")

    print("\n" + "=" * W)
    print("  PHÁN QUYẾT")
    print("  " + "-" * (W - 2))
    # NS nặng → NS share PHẢI tăng so với đối xứng; EW nặng → NS share PHẢI giảm.
    up_ns   = ans["ns_share"] - hi["ns_share"]   # kỳ vọng > 0 nhiều
    down_ns = hi["ns_share"]  - aew["ns_share"]  # kỳ vọng > 0 nhiều (NS share giảm khi EW nặng)
    print(f"  NS đông : NS green-share {hi['ns_share']:.1f}% → {ans['ns_share']:.1f}%  [Δ {up_ns:+.1f}]")
    print(f"  EW đông : NS green-share {hi['ns_share']:.1f}% → {aew['ns_share']:.1f}%  [Δ {-down_ns:+.1f}]")
    bias = abs(up_ns - down_ns)
    if up_ns >= 10 and down_ns >= 10:
        print("  → ✅ AGENT THÍCH NGHI HAI CHIỀU: dồn xanh đúng trục đông ở cả 2 mirror.")
        if bias <= 8:
            print(f"     Không lệch trục (|Δ chênh| = {bias:.1f} ≤ 8).")
        else:
            print(f"     ⚠️ Có dấu hiệu lệch trục (|Δ chênh| = {bias:.1f} > 8) — theo dõi thêm.")
    elif up_ns >= 4 and down_ns >= 4:
        print("  → ⚡ Thích nghi YẾU ở một/both chiều — cân nhắc tăng tỉ trọng asym khi train.")
    else:
        print("  → 🚨 KHÔNG thích nghi đủ ở ít nhất một chiều — kiểm tra lại training.")
    print("=" * W)


if __name__ == "__main__":
    main()
