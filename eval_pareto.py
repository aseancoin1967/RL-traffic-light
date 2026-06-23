"""
eval_pareto.py — Đánh giá nhiều controller theo Pareto (throughput vs wait), tái lập.

Hai chế độ:
  --mode diagnose : (Phase 0 gate) DQN + Fixed30 + MaxPress trên 1 scenario, in
                    switch_rate / yellow / avg_phase / green_share / throughput / wait / pending_end.
  --mode pareto   : (Phase 5) MỌI controller (nhiều biến thể DQN + Fixed20/30/40 + MaxPress)
                    trên nhiều scenario × nhiều seed → bảng mean±std + CSV + Pareto plot.

Nhiều biến thể DQN trong MỘT lần chạy (đỡ eval lại baseline):
  --models w0=outputs/models/dqn_final.pth w010=outputs/models/w010_s1/dqn_final.pth ...

Mọi rollout cố định SUMO seed (env.reset(sumo_seed=...)) ⇒ tái lập.
"""
import os
import sys
import csv
import argparse

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if 'SUMO_HOME' in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
    if tools not in sys.path:
        sys.path.append(tools)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from config import STATE_DIM, NUM_ACTIONS, USE_DUELING, MODEL_SAVE_DIR
from env.traffic_env import TrafficEnv, ACTION_STEPS
from agent.dqn_agent import DQNAgent
from evaluate import FixedTimeBaseline, MaxPressureBaseline

METRICS = ["throughput", "wait", "switch_rate", "avg_phase", "yellow",
           "ns_share", "pending_end", "max_queue", "reward"]


# ─────────────────────────────────────────────────────────────
#  Rollout 1 episode (tái lập theo sumo_seed)
# ─────────────────────────────────────────────────────────────
def rollout(controller, env, scenario, sumo_seed, is_dqn) -> dict:
    state = env.reset(scenario=scenario, sumo_seed=sumo_seed)
    if hasattr(controller, "reset"):
        controller.reset()

    ep_reward = wait_sum = 0.0
    thru = switches = yellow = steps = 0
    ns_blocks = ew_blocks = 0
    maxq = 0.0
    pending_end = 0
    done = False

    while not done:
        if is_dqn and hasattr(env, "get_action_mask"):
            a = controller.select_action(state, evaluate=True, action_mask=env.get_action_mask())
        else:
            a = controller.select_action(state, evaluate=True)
        state, r, done = env.step(a)
        info = env.last_info

        ep_reward += r
        wait_sum  += info.get("avg_waiting_time", 0.0)
        thru      += info.get("step_arrived", 0)
        maxq       = max(maxq, info.get("total_queue", 0.0))
        yellow    += info.get("yellow_time", 0)
        if info.get("is_switched"):
            switches += 1
        ph = info.get("current_phase", 0)
        if ph == 0:
            ns_blocks += 1
        elif ph == 2:
            ew_blocks += 1
        pending_end = info.get("pending", 0)
        steps += 1

    n = max(steps, 1)
    tot = ns_blocks + ew_blocks
    return {
        "reward": ep_reward,
        "wait": wait_sum / n,
        "throughput": thru,
        "max_queue": maxq,
        "switch_rate": switches / n * 100,
        "yellow": yellow,
        "avg_phase": steps * ACTION_STEPS / (switches + 1),  # phase_duration reset khi switch
        "ns_share": ns_blocks / max(tot, 1) * 100,
        "pending_end": pending_end,
    }


def run_controller(controller, env, scenario, seeds, is_dqn) -> dict:
    """Chạy controller trên 1 scenario qua nhiều seed → (mean, std) mỗi metric."""
    runs = [rollout(controller, env, scenario, s, is_dqn) for s in seeds]
    return {k: (float(np.mean([r[k] for r in runs])),
                float(np.std([r[k] for r in runs]))) for k in runs[0]}


# ─────────────────────────────────────────────────────────────
#  Controllers
# ─────────────────────────────────────────────────────────────
def _load_dqn(path):
    agent = DQNAgent(state_dim=STATE_DIM, num_actions=NUM_ACTIONS, use_dueling=USE_DUELING)
    if os.path.exists(path):
        agent.load(path)
    else:
        print(f"[CẢNH BÁO] không thấy model '{path}' → DQN ngẫu nhiên (chưa train).")
    agent.epsilon = 0.0
    return agent


def build_controllers(models: dict, with_baselines=True):
    """models = {label: model_path}. Trả về list (name, controller, is_dqn)."""
    ctrls = [(label, _load_dqn(path), True) for label, path in models.items()]
    if with_baselines:
        ctrls += [
            ("Fixed20",  FixedTimeBaseline(green_time=20), False),
            ("Fixed30",  FixedTimeBaseline(green_time=30), False),
            ("Fixed40",  FixedTimeBaseline(green_time=40), False),
            ("MaxPress", MaxPressureBaseline(),            False),
        ]
    return ctrls


# ─────────────────────────────────────────────────────────────
#  Mode: diagnose (Phase 0 gate)
# ─────────────────────────────────────────────────────────────
def mode_diagnose(models, scenario, seeds):
    label0 = next(iter(models))
    env = TrafficEnv(scenario=scenario, use_gui=False)
    controllers = [(label0, _load_dqn(models[label0]), True),
                   ("Fixed30", FixedTimeBaseline(green_time=30), False),
                   ("MaxPress", MaxPressureBaseline(), False)]
    rows = {name: run_controller(ctrl, env, scenario, seeds, is_dqn)
            for name, ctrl, is_dqn in controllers}
    env.close()

    W = 96
    print("\n" + "=" * W)
    print(f"  PHASE 0 — DIAGNOSTIC trên '{scenario}'  (mean qua {len(seeds)} seed: {seeds})")
    print("=" * W)
    cols = ["throughput", "wait", "switch_rate", "avg_phase", "yellow", "ns_share", "pending_end", "max_queue"]
    print(f"  {'controller':<12}" + "".join(f"{c:>11}" for c in cols))
    print("  " + "-" * (W - 2))
    for name in rows:
        m = rows[name]
        print(f"  {name:<12}" + "".join(f"{m[c][0]:>11.1f}" for c in cols))
    print("=" * W)
    print("  Gate PASS nếu DQN throughput < baseline VÀ switch_rate cao / avg_phase thấp /")
    print("  yellow cao hơn rõ ⇒ tụt throughput do switch/lost-time → cho phép W_SWITCH.")
    print("=" * W)


# ─────────────────────────────────────────────────────────────
#  Mode: pareto (Phase 5)
# ─────────────────────────────────────────────────────────────
def mode_pareto(models, scenarios, seeds, plot_scenario):
    controllers = build_controllers(models)
    results = {name: {} for name, _, _ in controllers}
    for sc in scenarios:
        env = TrafficEnv(scenario=sc, use_gui=False)
        for name, ctrl, is_dqn in controllers:
            print(f"  ... {name} @ {sc}")
            results[name][sc] = run_controller(ctrl, env, sc, seeds, is_dqn)
        env.close()

    _print_tables(results, scenarios, seeds)
    _save_csv(results, scenarios)
    _plot_pareto(results, plot_scenario)


def _print_tables(results, scenarios, seeds):
    W = 100
    for sc in scenarios:
        print("\n" + "=" * W)
        print(f"  PARETO — scenario '{sc}'  ({len(seeds)} seed)")
        print("=" * W)
        print(f"  {'controller':<12}{'throughput':>20}{'wait':>16}{'switch%':>11}{'avg_phase':>11}{'pending':>10}")
        print("  " + "-" * (W - 2))
        for name in results:
            r = results[name][sc]
            t, w, s, p, ph = r["throughput"], r["wait"], r["switch_rate"], r["pending_end"], r["avg_phase"]
            print(f"  {name:<12}{t[0]:>11.0f}±{t[1]:<7.0f}{w[0]:>9.1f}±{w[1]:<5.1f}"
                  f"{s[0]:>10.1f}{ph[0]:>11.1f}{p[0]:>10.0f}")
        print("=" * W)


def _save_csv(results, scenarios):
    os.makedirs("outputs/logs", exist_ok=True)
    path = os.path.join("outputs/logs", "pareto_results.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        head = ["controller", "scenario"]
        for m in METRICS:
            head += [f"{m}_mean", f"{m}_std"]
        w.writerow(head)
        for name in results:
            for sc in scenarios:
                if sc not in results[name]:
                    continue
                r = results[name][sc]
                row = [name, sc]
                for m in METRICS:
                    row += [f"{r[m][0]:.3f}", f"{r[m][1]:.3f}"]
                w.writerow(row)
    print(f"\n[pareto] CSV → {path}")


def _plot_pareto(results, scenario):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[pareto] bỏ qua plot (matplotlib lỗi: {e})")
        return
    os.makedirs("outputs/plots", exist_ok=True)
    path = os.path.join("outputs/plots", f"pareto_{scenario}.png")

    plt.figure(figsize=(8, 6), facecolor="#1a1a2e")
    ax = plt.gca(); ax.set_facecolor("#16213e")
    for name in results:
        if scenario not in results[name]:
            continue
        w = results[name][scenario]["wait"][0]
        t = results[name][scenario]["throughput"][0]
        if name.startswith("Fixed"):
            marker, size = "o", 110
        elif name == "MaxPress":
            marker, size = "D", 240
        else:                       # các biến thể DQN
            marker, size = "*", 300
        ax.scatter(w, t, s=size, marker=marker, label=name, alpha=0.9, zorder=3)
        ax.annotate(name, (w, t), color="white", fontsize=9,
                    xytext=(5, 5), textcoords="offset points")
    ax.set_xlabel("Avg wait (s)  ← thấp tốt hơn", color="white")
    ax.set_ylabel("Throughput (xe)  ↑ cao tốt hơn", color="white")
    ax.set_title(f"Pareto throughput–wait | '{scenario}'  (góc trên-trái = tốt nhất)",
                 color="white", fontweight="bold")
    ax.tick_params(colors="white")
    for sp in ax.spines.values():
        sp.set_color("#666")
    ax.legend(facecolor="#1a1a2e", labelcolor="white", loc="best")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="#1a1a2e")
    plt.close()
    print(f"[pareto] biểu đồ → {path}")


# ─────────────────────────────────────────────────────────────
def _parse_models(items):
    """['w0=path', 'w010=path'] → {'w0':path,...}. Không có '=' → nhãn 'DQN'."""
    out = {}
    for it in items:
        label, sep, path = it.partition("=")
        if not sep:
            label, path = "DQN", it
        out[label] = path
    return out


def parse_args():
    p = argparse.ArgumentParser(description="Pareto / diagnostic eval đa controller")
    p.add_argument("--mode", choices=["diagnose", "pareto"], default="diagnose")
    p.add_argument("--models", nargs="+",
                   default=[f"DQN={os.path.join(MODEL_SAVE_DIR, 'dqn_final.pth')}"],
                   help="Danh sách 'nhãn=đường_dẫn.pth' (nhiều biến thể DQN trong 1 lần chạy).")
    p.add_argument("--scenario", default="high", help="scenario cho --diagnose")
    p.add_argument("--scenarios", nargs="+",
                   default=["test_reversal", "test_burst", "test_peak", "high"],
                   help="scenarios cho --pareto")
    p.add_argument("--plot-scenario", default="test_reversal")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    models = _parse_models(a.models)
    print(f"Models: {models} | seeds={a.seeds}")
    if a.mode == "diagnose":
        mode_diagnose(models, a.scenario, a.seeds)
    else:
        mode_pareto(models, a.scenarios, a.seeds, a.plot_scenario)
