"""
Module: train.py
Mô tả: Training loop tích hợp DQN Agent với môi trường SUMO (TrafficEnv).
       Chạy nhiều episode, ghi log TensorBoard, lưu checkpoint model.

Yêu cầu: env/traffic_env.py (Member 3) phải được implement trước khi
          chạy với SUMO thực. Hiện tại có thể test với DummyEnv trong config.py.

Cách chạy:
    .\\venv\\Scripts\\activate

    # Chạy training với DummyEnv (test không cần SUMO)
    python train.py

    # Chạy training với SUMO thực
    python train.py --sumo

    # Theo dõi trực tiếp
    tensorboard --logdir=runs/
"""

# --- Imports ---
import os
import time
import argparse

import numpy as np
import matplotlib.pyplot as plt

from agent.dqn_agent import DQNAgent
from config import (
    load_env,
    NUM_EPISODES, MAX_STEPS, SAVE_EVERY, PRINT_EVERY,
    MODEL_SAVE_DIR, LOG_DIR,
    STATE_DIM, NUM_ACTIONS, USE_DUELING,
)


# --- Training Loop ---

def train(use_sumo: bool = False) -> None:
    """
    Vòng lặp training DQN chính.

    Quy trình mỗi episode:
        1. Reset môi trường → state ban đầu.
        2. Loop mỗi step:
            a. Agent chọn action (epsilon-greedy).
            b. Môi trường trả về (next_state, reward, done).
            c. Lưu transition vào ReplayBuffer.
            d. Agent learn() nếu buffer đủ dữ liệu.
        3. Cuối episode: decay ε, cập nhật target network nếu đến lượt.
        4. Log metrics, lưu checkpoint định kỳ.

    Args:
        use_sumo: True → chạy với SUMO thực, False → DummyEnv.
    """
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

    env   = load_env(use_sumo=use_sumo)
    agent = DQNAgent(
        state_dim=STATE_DIM,
        num_actions=NUM_ACTIONS,
        use_dueling=USE_DUELING,
        log_dir=LOG_DIR,
    )

    print(f"\n{'='*55}")
    print(f"  BAT DAU TRAINING: {NUM_EPISODES} episodes")
    print(f"  Max steps/episode: {MAX_STEPS}")
    print(f"  Luu checkpoint moi: {SAVE_EVERY} episodes")
    print(f"{'='*55}\n")

    best_reward: float = float("-inf")
    start_time = time.time()

    # Thu thập metrics để vẽ biểu đồ
    history_rewards  = []
    history_losses   = []
    history_epsilons = []

    for episode in range(NUM_EPISODES):
        state        = env.reset()
        total_reward = 0.0
        total_wait   = 0.0
        losses       = []

        for _ in range(MAX_STEPS):
            # 1. Chọn action
            action = agent.select_action(state)

            # 2. Thực thi trong môi trường
            next_state, reward, done = env.step(action)

            # 3. Lưu transition
            agent.store(state, action, reward, next_state, done)

            # 4. Learn — trả dict {"loss":..., "q_mean":...} hoặc None
            metrics = agent.learn()
            if metrics is not None:
                losses.append(metrics["loss"])

            total_reward += reward
            total_wait   += abs(reward)  # reward = -waiting_time
            state = next_state

            if done:
                break

        # --- Cuối episode ---
        avg_loss = sum(losses) / len(losses) if losses else 0.0
        agent.decay_epsilon()
        agent.update_target_network_if_needed(episode)
        agent.log_episode(episode, total_reward, total_wait)

        # Lưu metrics
        history_rewards.append(total_reward)
        history_losses.append(avg_loss)
        history_epsilons.append(agent.epsilon)

        # Lưu model tốt nhất
        if total_reward > best_reward:
            best_reward = total_reward
            agent.save(os.path.join(MODEL_SAVE_DIR, "best_model.pth"))

        # Lưu checkpoint định kỳ
        if (episode + 1) % SAVE_EVERY == 0:
            ckpt_path = os.path.join(MODEL_SAVE_DIR, f"checkpoint_ep{episode+1}.pth")
            agent.save(ckpt_path)

        # In log ra console
        if (episode + 1) % PRINT_EVERY == 0:
            elapsed  = time.time() - start_time
            print(
                f"Ep {episode+1:>4}/{NUM_EPISODES} | "
                f"Reward: {total_reward:>9.2f} | "
                f"Eps: {agent.epsilon:.4f} | "
                f"Loss: {avg_loss:.5f} | "
                f"Mem: {len(agent.memory):>6} | "
                f"Time: {elapsed:.1f}s"
            )

    env.close()
    agent.writer.close()

    print(f"\n{'='*55}")
    print(f"  TRAINING HOAN THANH!")
    print(f"  Best reward: {best_reward:.2f}")
    print(f"  Model tot nhat: {MODEL_SAVE_DIR}/best_model.pth")
    print(f"  Xem TensorBoard: tensorboard --logdir={LOG_DIR}")
    print(f"{'='*55}\n")

    # Vẽ biểu đồ training
    plot_training_curves(history_rewards, history_losses, history_epsilons)


def plot_training_curves(
    rewards: list, losses: list, epsilons: list, window: int = 10
) -> None:
    """
    Vẽ 3 biểu đồ: Reward, Loss, Epsilon theo episode.
    Mỗi biểu đồ có đường raw (mờ) và Moving Average (đậm).

    Args:
        rewards:  Tổng reward mỗi episode.
        losses:   Trung bình loss mỗi episode.
        epsilons: Giá trị epsilon mỗi episode.
        window:   Kích thước cửa sổ Moving Average (mặc định 10).
    """
    episodes = np.arange(1, len(rewards) + 1)

    def moving_avg(data, w):
        """Tính moving average với cửa sổ w."""
        return np.convolve(data, np.ones(w) / w, mode='valid')

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    fig.suptitle('DQN Training — Traffic Signal Control', fontsize=14, fontweight='bold')

    # --- Reward ---
    ax = axes[0]
    ax.plot(episodes, rewards, alpha=0.3, color='tab:blue', label='Raw')
    if len(rewards) >= window:
        ma = moving_avg(rewards, window)
        ax.plot(episodes[window-1:], ma, color='tab:blue', linewidth=2,
                label=f'MA-{window}')
    ax.set_ylabel('Total Reward')
    ax.set_title('Reward per Episode')
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)

    # --- Loss ---
    ax = axes[1]
    ax.plot(episodes, losses, alpha=0.3, color='tab:orange', label='Raw')
    if len(losses) >= window:
        ma = moving_avg(losses, window)
        ax.plot(episodes[window-1:], ma, color='tab:orange', linewidth=2,
                label=f'MA-{window}')
    ax.set_ylabel('Avg Loss')
    ax.set_title('Loss per Episode')
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)

    # --- Epsilon ---
    ax = axes[2]
    ax.plot(episodes, epsilons, color='tab:green', linewidth=2)
    ax.set_ylabel('Epsilon')
    ax.set_xlabel('Episode')
    ax.set_title('Epsilon Decay')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    # Lưu file ảnh
    plot_dir = "outputs/plots"
    os.makedirs(plot_dir, exist_ok=True)
    plot_path = os.path.join(plot_dir, "training_curves.pdf")
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Plot] Da luu bieu do -> {plot_path}")


# --- Argument Parser ---

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train DQN agent cho bai toan den giao thong")
    parser.add_argument(
        "--sumo",
        action="store_true",
        help="Chay voi SUMO thuc (mac dinh: DummyEnv de test)",
    )
    return parser.parse_args()


# --- Main ---
if __name__ == "__main__":
    args = parse_args()
    train(use_sumo=args.sumo)
