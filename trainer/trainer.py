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

# Đảm bảo có thể import từ thư mục root
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import traci
from env.traffic_env import TrafficEnv
from utils.logger import CSVLogger
from config import SUMO_CONFIG, TRAIN_CONFIG, AGENT_CONFIG


class MockAgent:
    """
    Agent giả (random) dùng để test pipeline end-to-end.
    Khi Member 2 hoàn thành DQNAgent, thay thế class này.

    Interface chuẩn mà Member 2 cần triển khai:
        - select_action(state) → int
        - store_transition(state, action, reward, next_state, done)
        - learn() → float (loss)
        - save(path) / load(path)
        - epsilon (property)
    """

    def __init__(self, state_dim: int, action_dim: int, **kwargs):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.epsilon = kwargs.get('epsilon_start', 1.0)
        self._epsilon_min = kwargs.get('epsilon_min', 0.01)
        self._epsilon_decay = kwargs.get('epsilon_decay', 0.995)

    def select_action(self, state: np.ndarray) -> int:
        """Chọn action ngẫu nhiên (mock)."""
        return random.randint(0, self.action_dim - 1)

    def store_transition(self, state, action, reward, next_state, done):
        """Lưu transition vào replay buffer (mock — không làm gì)."""
        pass

    def learn(self) -> float:
        """Cập nhật trọng số mạng (mock — trả về loss giả)."""
        return 0.0

    def save(self, path: str):
        """Lưu trọng số model (mock)."""
        print(f"  [SAVE] MockAgent - Gia lap luu model tai: {path}")

    def load(self, path: str):
        """Tải trọng số model (mock)."""
        print(f"  [LOAD] MockAgent - Gia lap tai model tu: {path}")

    def decay_epsilon(self):
        """Giảm epsilon sau mỗi episode."""
        self.epsilon = max(self._epsilon_min, self.epsilon * self._epsilon_decay)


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

        # Khởi tạo logger
        logger = CSVLogger(log_path=log_file, mode='train')

        best_reward = float('-inf')

        print("=" * 60)
        print(f">> BAT DAU TRAINING -- {episodes} episodes")
        print(f"   Log file  : {log_file}")
        print(f"   Model dir : {os.path.dirname(best_model_path)}")
        print("=" * 60)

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
                    self.agent.store_transition(state, action, reward, next_state, done)

                    # Agent học (cập nhật trọng số)
                    loss = self.agent.learn()
                    if loss > 0:
                        total_loss += loss
                        loss_count += 1

                    state = next_state
                    total_reward += reward
                    step_in_episode += 1
                    last_avg_wait = info.get('avg_waiting_time', 0.0)

                # Giảm epsilon sau mỗi episode
                if hasattr(self.agent, 'decay_epsilon'):
                    self.agent.decay_epsilon()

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

                print(
                    f"  [OK] Episode {episode:>3}/{episodes} | "
                    f"Reward: {total_reward:>8.2f} | "
                    f"Avg Wait: {last_avg_wait:>6.2f}s | "
                    f"eps: {self.agent.epsilon:.4f} | "
                    f"Steps: {step_in_episode}"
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


# --- Main (test nhanh) ---
if __name__ == "__main__":
    env = TrafficEnv(scenario='med', use_gui=False)

    # Tạo MockAgent để test
    agent = MockAgent(
        state_dim=AGENT_CONFIG['state_dim'],
        action_dim=AGENT_CONFIG['action_dim'],
        **AGENT_CONFIG
    )

    trainer = Trainer(env, agent)

    # Test training 2 episodes
    trainer.run_train(episodes=2)
