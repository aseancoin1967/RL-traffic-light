"""
Module: evaluate.py
Mô tả: So sánh hiệu năng DQN Agent vs Fixed-Time Baseline sau training.
       Chạy N episode đánh giá trên CẢ 3 kịch bản (low, med, high),
       ghi kết quả ra CSV và vẽ biểu đồ so sánh nhóm (Grouped Bar Chart).

Cách chạy:
    .\\venv\\Scripts\\activate

    # So sánh với SUMO thực (tất cả 3 kịch bản):
    python evaluate.py --sumo

    # Chỉ định model checkpoint:
    python evaluate.py --sumo --model outputs/models/dqn_best.pth

    # Số episode mỗi kịch bản:
    python evaluate.py --sumo --episodes 5
"""

# --- Imports ---
import os
import argparse
import csv
from typing import List, Tuple, Dict

import numpy as np
import matplotlib.pyplot as plt

from agent.dqn_agent import DQNAgent
from config import (
    load_env, STATE_DIM, NUM_ACTIONS, MAX_STEPS, MODEL_SAVE_DIR,
    USE_DUELING, IN_LANES, MIN_GREEN_TIME,
)
import traci


# --- Constants ---
EVAL_EPISODES: int  = 5            # Số episode đánh giá mỗi kịch bản
EVAL_SCENARIOS: List[str] = ["low", "med", "high", "asym_ns", "asym_ew"]  # 5 kịch bản
RESULTS_DIR: str    = "outputs"
PLOTS_DIR: str      = os.path.join(RESULTS_DIR, "plots")
LOGS_DIR: str       = os.path.join(RESULTS_DIR, "logs")
DEFAULT_MODEL: str  = os.path.join(MODEL_SAVE_DIR, "dqn_final.pth")

# Nhãn thân thiện để hiển thị
SCENARIO_LABELS = {
    "low":     "Thấp Điểm\n(~1200 xe/h)",
    "med":     "Bình Thường\n(~2400 xe/h)",
    "high":    "Cao Điểm\n(~3600 xe/h)",
    "asym_ns": "Bất ĐX: NS nặng\n(~2040 xe/h)",
    "asym_ew": "Bất ĐX: EW nặng\n(~2040 xe/h)",
}

# Fixed-Time Baseline: thời gian cố định mỗi pha (giây)
FIXED_GREEN_TIME: int = 30


# --- Fixed-Time Baseline ---

class FixedTimeBaseline:
    """
    Phương pháp điều khiển đèn cố định (Fixed-Time Control).
    Luân phiên chuyển pha theo chu kỳ cố định FIXED_GREEN_TIME giây.
    """

    def __init__(self, num_actions=NUM_ACTIONS, green_time=FIXED_GREEN_TIME, action_steps=10):
        self.num_actions = num_actions
        self.green_time = green_time
        self.action_steps = max(action_steps, 1)
        self._decision_count = 0
        self._cur_phase = 0

    def select_action(self, state: np.ndarray, evaluate: bool = True) -> int:
        decisions_per_phase = max(1, round(self.green_time / self.action_steps))
        self._cur_phase = (self._decision_count // decisions_per_phase) % self.num_actions
        self._decision_count += 1
        return self._cur_phase

    def reset(self) -> None:
        self._decision_count = 0
        self._cur_phase = 0


# --- Max-Pressure Baseline (đối thủ chính) ---

class MaxPressureBaseline:
    """
    Max-pressure controller cho nút đơn 2 pha — đối thủ THROUGHPUT mạnh.

    Dùng hàng đợi THÔ (raw halting) đọc thẳng từ traci, KHÔNG dùng state đã cap
    (state cap ≤ 1.0 nên ở bão hòa 2 trục hòa nhau → mất khả năng quyết định).

    Phải MẠNH (không chatter): tự enforce min-green + hysteresis δ — chỉ đổi pha
    khi đã giữ ≥ min_green VÀ pressure phía đỏ vượt phía xanh ≥ δ (xe).
    """
    NS_EDGES = ("north_in", "south_in")
    EW_EDGES = ("east_in", "west_in")

    def __init__(self, num_actions=NUM_ACTIONS, min_green=MIN_GREEN_TIME,
                 action_steps=10, delta=3.0):
        self.num_actions = num_actions
        self.min_green = min_green
        self.action_steps = max(action_steps, 1)
        self.delta = delta            # ngưỡng hysteresis (số xe)
        self._cur_phase = 0           # 0 = NS_green, 1 = EW_green
        self._dur = 0.0

    def select_action(self, state=None, evaluate: bool = True) -> int:
        ns = sum(traci.edge.getLastStepHaltingNumber(e) for e in self.NS_EDGES)
        ew = sum(traci.edge.getLastStepHaltingNumber(e) for e in self.EW_EDGES)
        self._dur += self.action_steps
        if self._dur < self.min_green:        # chưa đủ min-green → giữ
            return self._cur_phase
        cur = ns if self._cur_phase == 0 else ew
        oth = ew if self._cur_phase == 0 else ns
        if oth - cur >= self.delta:           # phía đỏ vượt rõ → đổi
            self._cur_phase = 1 - self._cur_phase
            self._dur = 0.0
        return self._cur_phase

    def reset(self) -> None:
        self._cur_phase = 0
        self._dur = 0.0


# --- Evaluation Runner (1 kịch bản) ---

def run_evaluation_on_scenario(
    agent,
    env,
    scenario: str,
    num_episodes: int,
    label: str,
) -> Tuple[float, float]:
    """
    Chạy N episode đánh giá trên 1 kịch bản cụ thể.

    Returns:
    Returns:
        (avg_reward, avg_wait, avg_throughput, avg_max_queue, last_queue_history): Metrics.
    """
    rewards = []
    wait_times = []
    throughputs = []
    max_queues = []
    last_queue_history = []

    is_dqn = isinstance(agent, DQNAgent)
    if is_dqn:
        saved_eps = agent.epsilon
        agent.epsilon = 0.0

    if isinstance(agent, FixedTimeBaseline):
        agent.reset()

    for ep in range(num_episodes):
        state = env.reset(scenario=scenario)
        ep_reward = 0.0
        ep_wait   = 0.0
        ep_throughput = 0
        ep_max_queue = 0
        ep_queue_history = []
        step = 0
        done = False

        while not done:
            # Enforce Min-Green qua action mask cho DQN (baseline tự cycle pha riêng)
            if is_dqn and hasattr(env, "get_action_mask"):
                action = agent.select_action(
                    state, evaluate=True, action_mask=env.get_action_mask()
                )
            else:
                action = agent.select_action(state, evaluate=True)
            next_state, reward, done = env.step(action)
            ep_reward += reward
            info = getattr(env, "last_info", {})
            ep_wait += float(info.get("avg_waiting_time", 0.0))
            ep_throughput += info.get("step_arrived", 0)
            
            # Record max queue
            current_queue = info.get("total_queue", 0)
            if current_queue > ep_max_queue:
                ep_max_queue = current_queue
            
            if step % 10 == 0:
                ep_queue_history.append(current_queue)

            state = next_state
            step += 1

        # Average the waiting time across the episode
        ep_wait = ep_wait / max(step, 1)

        rewards.append(ep_reward)
        wait_times.append(ep_wait)
        throughputs.append(ep_throughput)
        max_queues.append(ep_max_queue)
        last_queue_history = ep_queue_history
        
        print(f"  [{label:>8}][{scenario.upper():>4}] Ep {ep+1}/{num_episodes} | "
              f"Reward: {ep_reward:>8.3f} | Wait: {ep_wait:.0f}s | "
              f"Thru: {ep_throughput} | MaxQ: {ep_max_queue}")

    if is_dqn:
        agent.epsilon = saved_eps

    avg_r = sum(rewards) / len(rewards)
    avg_w = sum(wait_times) / len(wait_times)
    avg_t = sum(throughputs) / len(throughputs)
    avg_q = sum(max_queues) / len(max_queues)
    return avg_r, avg_w, avg_t, avg_q, last_queue_history


# --- Multi-Scenario Evaluation ---

def run_all_scenarios(
    agent,
    env,
    label: str,
    scenarios: List[str],
    num_episodes: int,
) -> Dict[str, Tuple[float, float]]:
    """
    Chạy đánh giá trên tất cả kịch bản.

    Returns:
        Dict: {scenario: (avg_reward, avg_wait, avg_throughput, avg_max_queue)}
    """
    results = {}
    print(f"\n{'='*60}")
    print(f"  DANH GIA: {label}")
    print(f"{'='*60}")
    for sc in scenarios:
        print(f"\n  > Kich ban: {sc.upper()}")
        avg_r, avg_w, avg_t, avg_q, q_history = run_evaluation_on_scenario(agent, env, sc, num_episodes, label)
        results[sc] = (avg_r, avg_w, avg_t, avg_q)
        print(f"  > [{sc.upper()}] Avg Reward: {avg_r:.3f} | Avg Wait: {avg_w:.0f}s | "
              f"Avg Thru: {avg_t:.0f} | Avg MaxQ: {avg_q:.0f}")
        
        # Save queue history for high scenario to plot later
        if sc == "high":
            results[f"queue_history_{sc}"] = q_history
            
    return results


# --- Save Results to CSV ---

def save_results_csv(
    dqn_results: dict,
    baseline_results: dict,
) -> str:
    """Lưu kết quả đánh giá đa kịch bản ra CSV."""
    os.makedirs(LOGS_DIR, exist_ok=True)
    csv_path = os.path.join(LOGS_DIR, "evaluation_results.csv")

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "scenario",
            "dqn_reward", "dqn_wait", "dqn_throughput", "dqn_max_queue",
            "baseline_reward", "baseline_wait", "baseline_throughput", "baseline_max_queue",
            "reward_improvement_pct", "wait_reduction_pct"
        ])
        for sc in EVAL_SCENARIOS:
            if sc not in dqn_results: continue
            dr, dw, dt, dq = dqn_results[sc]
            br, bw, bt, bq = baseline_results[sc]
            reward_imp = ((dr - br) / abs(br)) * 100 if br != 0 else 0
            wait_red   = ((bw - dw) / bw) * 100 if bw != 0 else 0
            writer.writerow([sc, f"{dr:.3f}", f"{dw:.1f}", f"{dt:.1f}", f"{dq:.1f}",
                             f"{br:.3f}", f"{bw:.1f}", f"{bt:.1f}", f"{bq:.1f}",
                             f"{reward_imp:.1f}", f"{wait_red:.1f}"])

    print(f"\n[Evaluate] Da luu CSV -> {csv_path}")
    return csv_path


# --- Print Summary Table ---

def print_summary(
    dqn_results: Dict[str, Tuple[float, float]],
    baseline_results: Dict[str, Tuple[float, float]],
) -> None:
    """In bang tong ket so sanh theo tung kich ban."""
    print(f"\n{'='*70}")
    print(f"  KET QUA SO SANH DA KICH BAN ({EVAL_EPISODES} ep/kich ban)")
    print(f"{'='*70}")
    print(f"  {'Kich ban':<12} {'DQN Reward':>12} {'Base Reward':>12} "
          f"{'DQN Wait':>10} {'Base Wait':>10}")
    print(f"  {'-'*66}")
    for sc in EVAL_SCENARIOS:
        if sc not in dqn_results: continue
        dr, dw, dt, dq = dqn_results[sc]
        br, bw, bt, bq = baseline_results[sc]
        reward_imp = ((dr - br) / abs(br)) * 100 if br != 0 else 0
        wait_red   = ((bw - dw) / bw) * 100 if bw != 0 else 0
        print(f"  {sc.upper():<12} {dr:>12.3f} {br:>12.3f} "
              f"{reward_imp:>+8.1f}% {wait_red:>+11.1f}%")
    print(f"{'='*70}\n")


# --- Plot Grouped Bar Chart ---

def plot_grouped_comparison(
    dqn_results: Dict[str, Tuple[float, float]],
    baseline_results: Dict[str, Tuple[float, float]],
    scenarios: List[str],
) -> str:
    """Vẽ Grouped Bar Chart so sánh DQN vs Baseline trên 3 kịch bản."""
    os.makedirs(PLOTS_DIR, exist_ok=True)
    plot_path = os.path.join(PLOTS_DIR, "dqn_vs_baseline_multi_scenario.png")

    labels = [SCENARIO_LABELS.get(sc, sc) for sc in scenarios]
    dqn_rewards   = [dqn_results[sc][0]      for sc in scenarios]
    base_rewards  = [baseline_results[sc][0] for sc in scenarios]
    dqn_waits     = [dqn_results[sc][1]      for sc in scenarios]
    base_waits    = [baseline_results[sc][1] for sc in scenarios]

    x = range(len(scenarios))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.patch.set_facecolor("#1a1a2e")
    for ax in axes:
        ax.set_facecolor("#16213e")

    # --- Biểu đồ 1: Reward ---
    b1 = axes[0].bar([i - width/2 for i in x], dqn_rewards,  width, label="Dueling DQN", color="#00CC96", alpha=0.85)
    b2 = axes[0].bar([i + width/2 for i in x], base_rewards, width, label="Baseline",    color="#EF553B", alpha=0.85)
    axes[0].set_title("So sánh Tổng Reward\n(Cao hơn là tốt hơn)", color="white", fontsize=13, fontweight="bold")
    axes[0].set_xticks(list(x))
    axes[0].set_xticklabels(labels, color="white", fontsize=10)
    axes[0].set_ylabel("Avg Reward (normalized)", color="white")
    axes[0].tick_params(colors="white")
    axes[0].legend(facecolor="#1a1a2e", labelcolor="white")
    axes[0].spines["bottom"].set_color("#666")
    axes[0].spines["left"].set_color("#666")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # --- Biểu đồ 2: Max Queue ---
    axes[1].bar([i - width/2 for i in x], [dqn_results[sc][3] for sc in scenarios],  width, label="Dueling DQN", color="#636EFA", alpha=0.85)
    axes[1].bar([i + width/2 for i in x], [baseline_results[sc][3] for sc in scenarios], width, label="Baseline",    color="#FFA15A", alpha=0.85)
    axes[1].set_title("So sánh Hàng Đợi Lớn Nhất (Max Queue)\n(Thấp hơn là tốt hơn)", color="white", fontsize=13, fontweight="bold")
    axes[1].set_xticks(list(x))
    axes[1].set_xticklabels(labels, color="white", fontsize=10)
    axes[1].set_ylabel("Max Queue (số xe)", color="white")
    axes[1].tick_params(colors="white")
    axes[1].legend(facecolor="#1a1a2e", labelcolor="white")
    axes[1].spines["bottom"].set_color("#666")
    axes[1].spines["left"].set_color("#666")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    fig.suptitle("DQN vs Fixed-Time Baseline — Đánh giá đa kịch bản",
                 color="white", fontsize=15, fontweight="bold")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()

    print(f"[Evaluate] Da luu bieu do -> {plot_path}")
    return plot_path

def plot_queue_history(dqn_results, baseline_results):
    os.makedirs(PLOTS_DIR, exist_ok=True)
    plot_path = os.path.join(PLOTS_DIR, "queue_over_time_high.png")
    
    dqn_q = dqn_results.get("queue_history_high", [])
    base_q = baseline_results.get("queue_history_high", [])
    
    plt.figure(figsize=(10, 5), facecolor="#1a1a2e")
    ax = plt.gca()
    ax.set_facecolor("#16213e")
    
    x_dqn = [i * 10 for i in range(len(dqn_q))]
    x_base = [i * 10 for i in range(len(base_q))]
    
    plt.plot(x_dqn, dqn_q, label="Dueling DQN", color="#00CC96", linewidth=2)
    plt.plot(x_base, base_q, label="Baseline", color="#EF553B", linewidth=2, linestyle="--")
    
    plt.title("Tiến trình Xả Hàng Đợi (Kịch bản Bão hòa 4000 xe/h)", color="white", fontsize=13, fontweight="bold")
    plt.xlabel("Thời gian mô phỏng (giây)", color="white")
    plt.ylabel("Tổng số xe đang dừng chờ", color="white")
    plt.legend(facecolor="#1a1a2e", labelcolor="white")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_color("#666")
    
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150, bbox_inches="tight", facecolor="#1a1a2e")
    plt.close()
    
    print(f"[Evaluate] Da luu bieu do xa hang doi -> {plot_path}")


# --- Main ---

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Danh gia DQN vs Fixed-Time Baseline")
    parser.add_argument("--sumo",     action="store_true", help="Dung SUMO thuc")
    parser.add_argument("--model",    type=str, default=DEFAULT_MODEL, help="Duong dan model .pth")
    parser.add_argument("--episodes", type=int, default=EVAL_EPISODES,
                        help=f"So episode danh gia moi kich ban (mac dinh: {EVAL_EPISODES})")
    return parser.parse_args()


def evaluate(use_sumo=False, model_path=DEFAULT_MODEL, num_episodes=EVAL_EPISODES) -> None:
    """Hàm đánh giá chính — chạy trên tất cả 3 kịch bản."""
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # --- Khởi tạo môi trường (kịch bản ban đầu không quan trọng, sẽ đổi trong reset) ---
    env = load_env(use_sumo=use_sumo, scenario="med")

    # --- Khởi tạo DQN Agent ---
    agent = DQNAgent(
        state_dim=STATE_DIM,
        num_actions=NUM_ACTIONS,
        use_dueling=USE_DUELING,
        log_dir="runs/eval",
    )
    if os.path.exists(model_path):
        agent.load(model_path)
    else:
        print(f"[Evaluate] Canh bao: Khong tim thay model tai '{model_path}'.")
        print("           Danh gia voi model chua train (ngau nhien).")

    # --- Khởi tạo Baseline ---
    baseline = FixedTimeBaseline(
        num_actions=NUM_ACTIONS,
        action_steps=getattr(env, "action_steps", 10),
    )

    # --- Chạy đánh giá đa kịch bản ---
    dqn_results      = run_all_scenarios(agent,    env, "DQN",      EVAL_SCENARIOS, num_episodes)
    baseline_results = run_all_scenarios(baseline, env, "Baseline", EVAL_SCENARIOS, num_episodes)

    # --- Tổng kết & Lưu ---
    print_summary(dqn_results, baseline_results)
    save_results_csv(dqn_results, baseline_results)
    plot_grouped_comparison(dqn_results, baseline_results, EVAL_SCENARIOS)
    plot_queue_history(dqn_results, baseline_results)

    env.close()
    agent.writer.close()


if __name__ == "__main__":
    args = parse_args()
    evaluate(use_sumo=args.sumo, model_path=args.model, num_episodes=args.episodes)



