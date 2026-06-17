"""
trainer.py — Điều phối vòng lặp huấn luyện và kịch bản baseline.

Kết nối Agent (Member 2) với Environment (Member 3),
quản lý logging, checkpoint, và metrics collection.
Owner: Member 3
"""

# --- Imports ---
import os
import sys
import random
import numpy as np
from typing import Optional
import time

# Đảm bảo có thể import từ thư mục root
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import traci
from env.traffic_env import TrafficEnv
from utils.logger import CSVLogger
from config import SUMO_CONFIG, TRAIN_CONFIG, AGENT_CONFIG


# MockAgent đã được xóa. Lớp Trainer giờ yêu cầu truyền trực tiếp DQNAgent.


class Trainer:
    """
    Quản lý quá trình huấn luyện DQN agent và chạy baseline.

    Phương thức chính:
        run_train(episodes)   — Vòng lặp huấn luyện với logging.
        run_baseline()        — Chạy Fixed-time và thu metric.
    """

    def __init__(self, env: TrafficEnv, agent=None, train_config: dict = None):
        """
        Khởi tạo Trainer.

        Tham số:
            env (TrafficEnv): Đối tượng môi trường SUMO.
            agent: Đối tượng agent (DQNAgent hoặc MockAgent).
            train_config (dict): Cấu hình training từ config.py.
        """
        self.env = env
        self.agent = agent
        self.config = train_config or TRAIN_CONFIG

    def run_train(self, episodes: Optional[int] = None):
        """
        Chạy vòng lặp huấn luyện qua nhiều episodes.

        Tham số:
            episodes (int, optional): Số episode. Mặc định lấy từ config.
        """
        episodes = episodes or self.config.get('num_episodes', 50)
        log_file = self.config.get('log_file')
        save_interval = self.config.get('save_interval', 10)
        best_model_path = self.config.get('best_model_path')
        print_every = self.config.get('print_every', 10)  # In log mỗi N episode

        # Khởi tạo logger
        logger = CSVLogger(log_path=log_file, mode='train')

        best_reward = float('-inf')

        print("=" * 60)
        print(f">> BAT DAU TRAINING -- {episodes} episodes")
        print(f"   Log file  : {log_file}")
        print(f"   Model dir : {os.path.dirname(best_model_path)}")
        print("=" * 60)

        start_time = time.time()

        try:
            for episode in range(1, episodes + 1):
                state = self.env.reset()
                done = False
                total_reward = 0.0
                total_loss = 0.0
                loss_count = 0
                step_in_episode = 0
                last_avg_wait = 0.0

                while not done:
                    # Agent chọn action
                    action = self.agent.select_action(state)

                    # Thực thi action trong environment (3 giá trị)
                    next_state, reward, done = self.env.step(action)

                    # Lấy thông tin bổ sung từ env
                    info = self.env.last_info

                    # Lưu transition vào replay buffer
                    if hasattr(self.agent, 'store'):
                        self.agent.store(state, action, reward, next_state, done)
                    elif hasattr(self.agent, 'store_transition'):
                        self.agent.store_transition(state, action, reward, next_state, done)

                    # Agent học (cập nhật trọng số)
                    metrics = self.agent.learn()
                    if isinstance(metrics, dict) and "loss" in metrics:
                        total_loss += metrics["loss"]
                        loss_count += 1
                    elif isinstance(metrics, (float, int)) and metrics > 0:
                        total_loss += metrics
                        loss_count += 1

                    state = next_state
                    total_reward += reward
                    step_in_episode += 1
                    last_avg_wait = info.get('avg_waiting_time', 0.0)

                # Cập nhật target network
                if hasattr(self.agent, 'update_target_network_if_needed'):
                    self.agent.update_target_network_if_needed(episode)

                # Giảm epsilon sau mỗi episode
                if hasattr(self.agent, 'decay_epsilon'):
                    self.agent.decay_epsilon()
                
                # TensorBoard logging nội bộ của agent
                if hasattr(self.agent, 'log_episode'):
                    self.agent.log_episode(episode, total_reward, abs(total_reward))

                avg_loss = total_loss / max(loss_count, 1)

                # Ghi log
                logger.log(
                    Episode=episode,
                    Total_Reward=round(total_reward, 2),
                    Average_Waiting_Time=round(last_avg_wait, 2),
                    Epsilon=round(self.agent.epsilon, 4),
                    Loss=round(avg_loss, 6),
                    Steps=step_in_episode
                )

                # Lưu best model
                if total_reward > best_reward:
                    best_reward = total_reward
                    if best_model_path:
                        self.agent.save(best_model_path)

                # Lưu checkpoint định kỳ
                if episode % save_interval == 0:
                    ckpt_path = best_model_path.replace(
                        'dqn_best.pth', f'dqn_ep{episode}.pth'
                    )
                    self.agent.save(ckpt_path)

                # TensorBoard logging đã được agent.log_episode đảm nhận

                # In console
                    elapsed = time.time() - start_time
                    print(
                        f"Ep {episode:>4}/{episodes} | "
                        f"Reward: {total_reward:>8.2f} | "
                        f"Avg Wait: {last_avg_wait:>6.2f}s | "
                        f"Eps: {self.agent.epsilon:.4f} | "
                        f"Loss: {avg_loss:.5f} | "
                        f"Time: {elapsed:.1f}s"
                    )

        except KeyboardInterrupt:
            print("\n[WARN] Training bi ngat boi nguoi dung.")
        finally:
            self.env.close()
            logger.close()

        print("=" * 60)
        print(f">> HOAN THANH TRAINING -- Best Reward: {best_reward:.2f}")
        print(f"   Log da luu tai: {log_file}")
        print("=" * 60)

    def run_baseline(self, max_steps: Optional[int] = None):
        """
        Chạy kịch bản Fixed-Time truyền thống (không can thiệp pha đèn).
        SUMO tự chạy theo chương trình baseline trong additional.add.xml.

        Tham số:
            max_steps (int, optional): Số step mô phỏng. Mặc định từ SUMO_CONFIG.
        """
        max_steps = max_steps or SUMO_CONFIG.get('max_steps', 3600)
        log_file = self.config.get('baseline_log')

        logger = CSVLogger(log_path=log_file, mode='baseline')

        print("=" * 60)
        print(f">> CHAY BASELINE FIXED-TIME -- {max_steps} steps")
        print(f"   Log file: {log_file}")
        print("=" * 60)

        try:
            # Guard: run_baseline() yêu cầu TrafficEnv thật, không dùng được với DummyEnv
            if not hasattr(self.env, 'sumocfg'):
                raise RuntimeError(
                    "[Trainer] run_baseline() can chi chay voi TrafficEnv (SUMO thuc).\n"
                    "           Khoi tao Trainer voi load_env(use_sumo=True) truoc khi goi run_baseline()."
                )
            # Khởi động SUMO — KHÔNG can thiệp đèn (để chương trình baseline tự chạy)
            try:
                if traci.isLoaded():
                    traci.close()
            except traci.exceptions.FatalTraCIError:
                pass

            sumo_binary = "sumo-gui" if self.env.use_gui else "sumo"
            sumo_cfg = self.env.sumocfg
            traci.start([sumo_binary, "-c", sumo_cfg])

            total_wait_sum = 0.0
            total_queue_sum = 0.0
            log_interval = 100  # Ghi log mỗi 100 steps
            sample_count = 0

            for step in range(1, max_steps + 1):
                traci.simulationStep()

                # Thu thập metrics từ tất cả các làn
                step_queue = 0.0
                step_wait = 0.0
                for lane_id in self.env.in_lanes:
                    step_queue += traci.lane.getLastStepHaltingNumber(lane_id)
                    step_wait += traci.lane.getWaitingTime(lane_id)

                total_queue_sum += step_queue
                total_wait_sum += step_wait
                sample_count += 1

                # Ghi log theo interval
                if step % log_interval == 0:
                    num_lanes = len(self.env.in_lanes)
                    avg_wait = (total_wait_sum / sample_count) / max(num_lanes, 1)

                    logger.log(
                        Step=step,
                        Total_Queue=round(total_queue_sum / sample_count, 2),
                        Total_Wait=round(total_wait_sum / sample_count, 2),
                        Average_Waiting_Time=round(avg_wait, 2)
                    )

                    if step % (log_interval * 5) == 0:
                        print(
                            f"  [INFO] Step {step:>5}/{max_steps} | "
                            f"Avg Queue: {total_queue_sum / sample_count:.1f} | "
                            f"Avg Wait: {avg_wait:.2f}s"
                        )

        except KeyboardInterrupt:
            print("\n[WARN] Baseline bi ngat boi nguoi dung.")
        finally:
            try:
                if traci.isLoaded():
                    traci.close()
            except traci.exceptions.FatalTraCIError:
                pass
            logger.close()

        print("=" * 60)
        print(f">> HOAN THANH BASELINE")
        print(f"   Log da luu tai: {log_file}")
        print("=" * 60)


# --- Argument Parser & Entry Point ---
import argparse
from config import (
    load_env,
    NUM_EPISODES, PRINT_EVERY,
    MODEL_SAVE_DIR, LOG_DIR,
    STATE_DIM, NUM_ACTIONS, USE_DUELING,
)
from agent.dqn_agent import DQNAgent

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train DQN agent cho bai toan den giao thong")
    parser.add_argument(
        "--sumo",
        action="store_true",
        help="Chay voi SUMO thuc (mac dinh)",
    )
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

    # 1. Khởi tạo môi trường
    env = load_env(use_sumo=args.sumo)

    # 2. Khởi tạo Agent
    agent = DQNAgent(
        state_dim=STATE_DIM,
        num_actions=NUM_ACTIONS,
        use_dueling=USE_DUELING,
        log_dir=LOG_DIR,
    )

    # 3. Khởi tạo Động cơ Huấn luyện (Trainer)
    trainer = Trainer(env=env, agent=agent)

    # 4. Chạy vòng lặp
    trainer.run_train(episodes=NUM_EPISODES)
