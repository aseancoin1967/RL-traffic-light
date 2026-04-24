"""
test_demo.py — Chạy demo trực quan: load model đã train và chạy trên SUMO GUI.

Chạy: python test_demo.py
      python test_demo.py --model outputs/models/dqn_ep50.pth

Owner: Member 3
"""

# --- Imports ---
import argparse
import sys
import os

# Đảm bảo import được từ thư mục root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import SUMO_CONFIG, AGENT_CONFIG, TRAIN_CONFIG
from env.traffic_env import TrafficEnv
from trainer.trainer import MockAgent


def main():
    """Entry point cho demo mode."""

    # --- Parse tham số dòng lệnh ---
    parser = argparse.ArgumentParser(description='Demo: Load model DQN và chạy trên SUMO GUI')
    parser.add_argument('--model', type=str, default=None,
                        help=f'Đường dẫn model .pth (mặc định: {TRAIN_CONFIG["best_model_path"]})')
    args = parser.parse_args()

    model_path = args.model or TRAIN_CONFIG['best_model_path']

    # --- Khởi tạo Environment (luôn dùng GUI cho demo) ---
    env = TrafficEnv(config=SUMO_CONFIG, use_gui=True)

    # --- Khởi tạo Agent ---
    # TODO: Khi Member 2 hoàn thành, thay MockAgent bằng DQNAgent:
    #   from agent.dqn_agent import DQNAgent
    #   agent = DQNAgent(**AGENT_CONFIG)
    #   agent.load(model_path)
    agent = MockAgent(
        state_dim=AGENT_CONFIG['state_dim'],
        action_dim=AGENT_CONFIG['action_dim'],
        **AGENT_CONFIG
    )

    # Tắt exploration khi demo (chỉ khai thác — greedy)
    agent.epsilon = 0.0

    # Load model nếu tồn tại
    if os.path.exists(model_path):
        agent.load(model_path)
        print(f"[OK] Da load model tu: {model_path}")
    else:
        print(f"[WARN] Khong tim thay model tai: {model_path}")
        print("   Se chay demo voi agent ngau nhien (MockAgent).")

    # --- Chạy 1 episode demo ---
    print("=" * 60)
    print(">> BAT DAU DEMO -- Theo doi tren SUMO GUI")
    print("=" * 60)

    state = env.reset()
    done = False
    total_reward = 0.0
    step_count = 0

    try:
        while not done:
            action = agent.select_action(state)
            next_state, reward, done, info = env.step(action)

            state = next_state
            total_reward += reward
            step_count += 1

            # In thông tin mỗi 10 steps
            if step_count % 10 == 0:
                phase_str = 'NS_green' if info['current_phase'] == 0 else 'EW_green'
                print(
                    f"  [STEP] {step_count:>4} | "
                    f"Phase: {phase_str} | "
                    f"Queue: {info['total_queue']:>5.0f} | "
                    f"Avg Wait: {info['avg_waiting_time']:>6.2f}s | "
                    f"Reward: {reward:>8.2f}"
                )

    except KeyboardInterrupt:
        print("\n[WARN] Demo bi ngat boi nguoi dung.")
    finally:
        env.close()

    print("=" * 60)
    print(f">> KET THUC DEMO")
    print(f"   Total Steps:  {step_count}")
    print(f"   Total Reward: {total_reward:.2f}")
    print("=" * 60)


if __name__ == '__main__':
    main()
