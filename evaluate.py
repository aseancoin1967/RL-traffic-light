"""
Module: evaluate.py
Mô tả: So sánh hiệu năng DQN Agent vs Fixed-Time Baseline sau training.
       Chạy N episode đánh giá (không training), ghi kết quả ra CSV
       và vẽ biểu đồ so sánh.

Cách chạy:
    .\\venv\\Scripts\\activate

    # So sánh với DummyEnv (test khi chưa có SUMO):
    python evaluate.py

    # So sánh với SUMO thực:
    python evaluate.py --sumo

    # Chỉ định model checkpoint:
    python evaluate.py --sumo --model outputs/models/best_model.pth
"""

# --- Imports ---
import os
import argparse
import csv
from typing import List, Tuple, Optional

import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from agent.dqn_agent import DQNAgent
from config import load_env, STATE_DIM, NUM_ACTIONS, MAX_STEPS, MODEL_SAVE_DIR, USE_DUELING


# --- Constants ---
EVAL_EPISODES: int  = 20          # Số episode đánh giá
RESULTS_DIR: str    = "outputs"
PLOTS_DIR: str      = os.path.join(RESULTS_DIR, "plots")
LOGS_DIR: str       = os.path.join(RESULTS_DIR, "logs")
DEFAULT_MODEL: str  = os.path.join(MODEL_SAVE_DIR, "dqn_best.pth")

# Fixed-Time Baseline: thời gian cố định mỗi pha (giây)
FIXED_GREEN_TIME: int = 30        # Mỗi pha xanh 30 giây — baseline đơn giản


# --- Fixed-Time Baseline ---

class FixedTimeBaseline:
    """
    Phương pháp điều khiển đèn cố định (Fixed-Time Control).

    Luân phiên chuyển pha theo chu kỳ cố định FIXED_GREEN_TIME giây.
    Đây là phương pháp truyền thống, dùng làm baseline so sánh với DQN.
    """

    def __init__(
        self,
        num_actions: int = NUM_ACTIONS,
        green_time: int = FIXED_GREEN_TIME,
        action_steps: int = 10,
    ) -> None:
        self.num_actions = num_actions
        self.green_time = green_time
        self.action_steps = max(action_steps, 1)
        self._decision_count = 0
        self._cur_phase = 0

    def select_action(self, state: np.ndarray, evaluate: bool = True) -> int:
        """
        Chọn pha đèn theo chu kỳ cố định, không phụ thuộc state.

        Args:
            state:    Bỏ qua (baseline không dùng observation).
            evaluate: Bỏ qua (baseline không có mode explore/exploit).

        Returns:
            action: Index của pha đèn hiện tại.
        """
        # Chuyển pha mỗi green_time bước
        decisions_per_phase = max(1, round(self.green_time / self.action_steps))
        self._cur_phase = (self._decision_count // decisions_per_phase) % self.num_actions
        self._decision_count += 1
        return self._cur_phase

    def reset(self) -> None:
        """Reset về trạng thái ban đầu cho mỗi episode mới."""
        self._decision_count = 0
        self._cur_phase = 0


# --- Evaluation Runner ---

def run_evaluation(
    agent,
    env,
    num_episodes: int = EVAL_EPISODES,
    label: str = "Agent",
) -> Tuple[List[float], List[float]]:
    """
    Chạy N episode đánh giá với agent/baseline đã cho.

    Args:
        agent:        DQNAgent hoặc FixedTimeBaseline.
        env:          Môi trường (TrafficEnv hoặc DummyEnv).
        num_episodes: Số episode đánh giá.
        label:        Nhãn hiển thị trong log ("DQN" hoặc "Baseline").

    Returns:
        Tuple (rewards, wait_times):
            rewards:    List tổng reward mỗi episode.
            wait_times: List tổng thời gian chờ mỗi episode (giây).
    """
    rewards: List[float]    = []
    wait_times: List[float] = []

    # Tắt epsilon nếu là DQNAgent (đảm bảo greedy hoàn toàn)
    is_dqn = isinstance(agent, DQNAgent)
    if is_dqn:
        original_epsilon = agent.epsilon
        agent.epsilon = 0.0

    # Reset baseline nếu cần
    if isinstance(agent, FixedTimeBaseline):
        agent.reset()

    print(f"\n[Evaluate] Dang danh gia {label} ({num_episodes} episodes)...")

    for ep in range(num_episodes):
        state        = env.reset()
        ep_reward    = 0.0
        ep_wait      = 0.0

        for _ in range(MAX_STEPS):
            action = agent.select_action(state, evaluate=True)
            next_state, reward, done = env.step(action)

            ep_reward += reward
            info = getattr(env, "last_info", {})
            # Sử dụng total_wait (tổng thời gian chờ thực tế từ SUMO) thay vì abs(reward)
            ep_wait += float(info.get("total_wait", 0.0))
            state = next_state

            if done:
                break

        rewards.append(ep_reward)
        wait_times.append(ep_wait)

        print(f"  [{label}] Ep {ep+1:>3}/{num_episodes} | "
              f"Reward: {ep_reward:>9.2f} | WaitTime: {ep_wait:.1f}s")

    # Khôi phục epsilon sau đánh giá
    if is_dqn:
        agent.epsilon = original_epsilon

    avg_r = sum(rewards) / len(rewards)
    avg_w = sum(wait_times) / len(wait_times)
    print(f"  [{label}] Trung binh → Reward: {avg_r:.2f} | WaitTime: {avg_w:.1f}s")

    return rewards, wait_times


# --- Save Results to CSV ---

def save_results_csv(
    dqn_rewards: List[float],
    dqn_waits: List[float],
    baseline_rewards: List[float],
    baseline_waits: List[float],
) -> str:
    """
    Lưu kết quả so sánh ra file CSV.

    Returns:
        Đường dẫn file CSV đã lưu.
    """
    os.makedirs(LOGS_DIR, exist_ok=True)
    csv_path = os.path.join(LOGS_DIR, "evaluation_results.csv")

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "dqn_reward", "dqn_wait", "baseline_reward", "baseline_wait"])
        for i, (dr, dw, br, bw) in enumerate(
            zip(dqn_rewards, dqn_waits, baseline_rewards, baseline_waits), start=1
        ):
            writer.writerow([i, f"{dr:.2f}", f"{dw:.2f}", f"{br:.2f}", f"{bw:.2f}"])

    print(f"\n[Evaluate] Da luu CSV → {csv_path}")
    return csv_path


# --- Plot Comparison ---

def plot_comparison(
    dqn_rewards: List[float],
    dqn_waits: List[float],
    baseline_rewards: List[float],
    baseline_waits: List[float],
) -> str:
    """
    Vẽ 2 biểu đồ so sánh DQN vs Baseline:
        1. Tổng reward mỗi episode.
        2. Tổng thời gian chờ mỗi episode.

    Returns:
        Đường dẫn file ảnh đã lưu.
    """
    os.makedirs(PLOTS_DIR, exist_ok=True)
    plot_path = os.path.join(PLOTS_DIR, "dqn_vs_baseline.png")

    sns.set_theme(style="darkgrid")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    episodes = list(range(1, len(dqn_rewards) + 1))

    # --- Biểu đồ 1: Total Reward ---
    axes[0].plot(episodes, dqn_rewards,      label="DQN",      color="#4CAF50", linewidth=2)
    axes[0].plot(episodes, baseline_rewards, label="Baseline", color="#F44336", linewidth=2, linestyle="--")
    axes[0].set_title("Tổng Reward mỗi Episode", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Total Reward")
    axes[0].legend()

    # --- Biểu đồ 2: Total Waiting Time ---
    axes[1].plot(episodes, dqn_waits,      label="DQN",      color="#2196F3", linewidth=2)
    axes[1].plot(episodes, baseline_waits, label="Baseline", color="#FF9800", linewidth=2, linestyle="--")
    axes[1].set_title("Tổng Thời Gian Chờ mỗi Episode (giây)", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Total Waiting Time (s)")
    axes[1].legend()

    plt.suptitle("DQN vs Fixed-Time Baseline — Đánh giá hiệu năng", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"[Evaluate] Da luu bieu do → {plot_path}")
    return plot_path


# --- Print Summary Table ---

def print_summary(
    dqn_rewards: List[float],
    dqn_waits: List[float],
    baseline_rewards: List[float],
    baseline_waits: List[float],
) -> None:
    """In bảng tổng kết so sánh ra console."""
    dqn_avg_r  = sum(dqn_rewards)  / len(dqn_rewards)
    base_avg_r = sum(baseline_rewards) / len(baseline_rewards)
    dqn_avg_w  = sum(dqn_waits)    / len(dqn_waits)
    base_avg_w = sum(baseline_waits) / len(baseline_waits)

    improvement_r = ((dqn_avg_r - base_avg_r) / abs(base_avg_r)) * 100
    improvement_w = ((base_avg_w - dqn_avg_w) / base_avg_w) * 100

    print(f"\n{'='*55}")
    print(f"  KET QUA SO SANH ({EVAL_EPISODES} episodes)")
    print(f"{'='*55}")
    print(f"  {'Metric':<25} {'DQN':>10} {'Baseline':>10}")
    print(f"  {'-'*45}")
    print(f"  {'Avg Total Reward':<25} {dqn_avg_r:>10.2f} {base_avg_r:>10.2f}")
    print(f"  {'Avg Waiting Time (s)':<25} {dqn_avg_w:>10.1f} {base_avg_w:>10.1f}")
    print(f"  {'-'*45}")
    print(f"  Reward improvement : {improvement_r:+.1f}%")
    print(f"  Wait time reduction: {improvement_w:+.1f}%")
    print(f"{'='*55}\n")


# --- Main ---

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Danh gia DQN vs Fixed-Time Baseline")
    parser.add_argument("--sumo",  action="store_true", help="Dung SUMO thuc (mac dinh: DummyEnv)")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="Duong dan model .pth")
    parser.add_argument("--episodes", type=int, default=EVAL_EPISODES, help="So episode danh gia")
    return parser.parse_args()


def evaluate(use_sumo: bool = False, model_path: str = DEFAULT_MODEL, num_episodes: int = EVAL_EPISODES) -> None:
    """Hàm đánh giá chính."""
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # --- Khởi tạo môi trường ---
    env = load_env(use_sumo=use_sumo)

    # --- Khởi tạo DQN Agent (phải khớp kiến trúc với model đã train) ---
    agent = DQNAgent(
        state_dim=STATE_DIM,
        num_actions=NUM_ACTIONS,
        use_dueling=USE_DUELING,  # phải khớp với model đã save
        log_dir="runs/eval",
    )

    # Load model đã train (nếu tồn tại)
    if os.path.exists(model_path):
        agent.load(model_path)
    else:
        print(f"[Evaluate] Canh bao: Khong tim thay model tai '{model_path}'.")
        print(f"           Danh gia voi model chua train (ngau nhien).")

    # --- Khởi tạo Baseline ---
    baseline = FixedTimeBaseline(
        num_actions=NUM_ACTIONS,
        action_steps=getattr(env, "action_steps", 10),
    )

    # --- Chạy đánh giá ---
    dqn_rewards, dqn_waits         = run_evaluation(agent,    env, num_episodes, label="DQN")
    baseline_rewards, baseline_waits = run_evaluation(baseline, env, num_episodes, label="Baseline")

    # --- Tổng kết & Lưu kết quả ---
    print_summary(dqn_rewards, dqn_waits, baseline_rewards, baseline_waits)
    save_results_csv(dqn_rewards, dqn_waits, baseline_rewards, baseline_waits)
    plot_comparison(dqn_rewards, dqn_waits, baseline_rewards, baseline_waits)

    env.close()
    agent.writer.close()


if __name__ == "__main__":
    args = parse_args()
    evaluate(use_sumo=args.sumo, model_path=args.model, num_episodes=args.episodes)
