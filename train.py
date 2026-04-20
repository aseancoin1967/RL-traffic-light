"""
train.py — Script chính để huấn luyện DQN Agent.

Chạy: python train.py
      python train.py --episodes 100
      python train.py --gui     (mở SUMO GUI khi training — chậm)

Owner: Member 3
"""

# --- Imports ---
import argparse
import sys
import os

# Đảm bảo import được từ thư mục root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import SUMO_CONFIG, AGENT_CONFIG, TRAIN_CONFIG, PLOT_DIR
from env.traffic_env import TrafficEnv
from trainer.trainer import Trainer, MockAgent
from utils.visualizer import plot_learning_curve, plot_epsilon_decay


def main():
    """Entry point cho quá trình training."""

    # --- Parse tham số dòng lệnh ---
    parser = argparse.ArgumentParser(description='Huấn luyện DQN Agent điều khiển đèn giao thông')
    parser.add_argument('--episodes', type=int, default=None,
                        help=f'Số episode training (mặc định: {TRAIN_CONFIG["num_episodes"]})')
    parser.add_argument('--gui', action='store_true',
                        help='Mở SUMO GUI khi training (mặc định: CLI)')
    args = parser.parse_args()

    # --- Khởi tạo Environment ---
    env = TrafficEnv(config=SUMO_CONFIG, use_gui=args.gui)

    # --- Khởi tạo Agent ---
    # TODO: Khi Member 2 hoàn thành, thay MockAgent bằng DQNAgent:
    #   from agent.dqn_agent import DQNAgent
    #   agent = DQNAgent(**AGENT_CONFIG)
    agent = MockAgent(
        state_dim=AGENT_CONFIG['state_dim'],
        action_dim=AGENT_CONFIG['action_dim'],
        **AGENT_CONFIG
    )
    print(f"[AGENT] {agent.__class__.__name__} (state_dim={agent.state_dim}, action_dim={agent.action_dim})")

    # --- Khởi tạo Trainer ---
    trainer = Trainer(env=env, agent=agent, train_config=TRAIN_CONFIG)

    # --- Chạy Training ---
    trainer.run_train(episodes=args.episodes)

    # --- Vẽ biểu đồ sau training ---
    print("\n[PLOT] Dang ve bieu do...")
    log_file = TRAIN_CONFIG['log_file']
    plot_learning_curve(csv_path=log_file, save_dir=PLOT_DIR)
    plot_epsilon_decay(csv_path=log_file, save_dir=PLOT_DIR)

    print("\n>> Hoan tat! Kiem tra thu muc outputs/ de xem ket qua.")


if __name__ == '__main__':
    main()
