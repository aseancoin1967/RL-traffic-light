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
        agent.decay_epsilon()
        agent.update_target_network_if_needed(episode)
        agent.log_episode(episode, total_reward, total_wait)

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
            avg_loss = sum(losses) / len(losses) if losses else 0.0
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
