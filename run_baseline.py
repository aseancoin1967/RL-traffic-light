"""
run_baseline.py — Chạy kịch bản Fixed-Time baseline và thu thập metrics.

Chạy: python run_baseline.py
      python run_baseline.py --gui          (mở SUMO GUI)
      python run_baseline.py --steps 7200
      python run_baseline.py --scenario high

Owner: Member 3
"""

# --- Imports ---
import argparse
import sys
import os

# Đảm bảo import được từ thư mục root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import SUMO_CONFIG, TRAIN_CONFIG, DEFAULT_SCENARIO
from env.traffic_env import TrafficEnv
from trainer.trainer import Trainer


def main():
    """Entry point cho baseline fixed-time."""

    # --- Parse tham số dòng lệnh ---
    parser = argparse.ArgumentParser(description='Chay baseline Fixed-Time cho den giao thong')
    parser.add_argument('--steps', type=int, default=None,
                        help=f'So simulation steps (mac dinh: {SUMO_CONFIG["max_steps"]})')
    parser.add_argument('--gui', action='store_true',
                        help='Mo SUMO GUI (mac dinh: CLI)')
    parser.add_argument('--scenario', type=str, default=DEFAULT_SCENARIO,
                        choices=['low', 'med', 'high'],
                        help='Kich ban luu luong xe (mac dinh: med)')
    args = parser.parse_args()

    # --- Khởi tạo Environment ---
    env = TrafficEnv(scenario=args.scenario, use_gui=args.gui)

    # --- Khởi tạo Trainer (không cần agent cho baseline) ---
    trainer = Trainer(env=env, agent=None, train_config=TRAIN_CONFIG)

    # --- Chạy Baseline ---
    trainer.run_baseline(max_steps=args.steps)

    print("\n>> Hoan tat! Kiem tra outputs/logs/baseline_log.csv de xem ket qua.")


if __name__ == '__main__':
    main()
