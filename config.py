"""
Module: config.py
Mô tả: Các hằng số và helper dùng chung cho train.py và evaluate.py.
"""

# --- Imports ---
import os
from typing import Protocol, Tuple
import numpy as np


# ---------------------------------------------------------------
# Hyperparameters Training
# ---------------------------------------------------------------
NUM_EPISODES: int    = 200
MAX_STEPS: int       = 3600
SAVE_EVERY: int      = 20
PRINT_EVERY: int     = 10
MODEL_SAVE_DIR: str  = "outputs/models"
LOG_DIR: str         = "runs/dqn_traffic"

# Tham số DQN — phải khớp với output của traffic_env.py (Member 3)
STATE_DIM: int       = 8      # 4 lane queue + 4 lane waiting time
NUM_ACTIONS: int     = 4      # Số pha đèn giao thông
USE_DUELING: bool    = False  # True để thử DuelingQNetwork


# ---------------------------------------------------------------
# Environment Protocol
# ---------------------------------------------------------------

class EnvProtocol(Protocol):
    """Interface chuẩn mà TrafficEnv (Member 3) phải implement."""

    def reset(self) -> np.ndarray:
        """Khởi động SUMO, reset. Trả về state ban đầu."""
        ...

    def step(self, action: int) -> Tuple[np.ndarray, float, bool]:
        """
        Thực hiện action, chạy mô phỏng 1 bước.

        Returns:
            next_state, reward, done
        """
        ...

    def close(self) -> None:
        """Đóng kết nối SUMO."""
        ...


# ---------------------------------------------------------------
# Dummy Environment (test khi chưa có SUMO)
# ---------------------------------------------------------------

class DummyEnv:
    """
    Môi trường giả lập để test khi chưa có SUMO + traffic_env.py.
    Xoá/thay thế bằng TrafficEnv khi Member 3 hoàn thành.
    """

    def __init__(self, state_dim: int = STATE_DIM, num_actions: int = NUM_ACTIONS) -> None:
        self.state_dim   = state_dim
        self.num_actions = num_actions
        self._step_count = 0

    def reset(self) -> np.ndarray:
        self._step_count = 0
        return np.random.rand(self.state_dim).astype(np.float32)

    def step(self, action: int) -> Tuple[np.ndarray, float, bool]:
        self._step_count += 1
        next_state = np.random.rand(self.state_dim).astype(np.float32)
        reward     = -float(np.random.uniform(0, 10))
        done       = self._step_count >= MAX_STEPS
        return next_state, reward, done

    def close(self) -> None:
        pass


# ---------------------------------------------------------------
# load_env helper
# ---------------------------------------------------------------

def load_env(use_sumo: bool = False) -> EnvProtocol:
    """
    Tải môi trường phù hợp.

    Args:
        use_sumo: True → TrafficEnv thật (cần SUMO + env/traffic_env.py).
                  False → DummyEnv để test (mặc định).
    """
    if use_sumo:
        from env.traffic_env import TrafficEnv  # type: ignore
        print("[Config] Dung TrafficEnv (SUMO thuc)")
        return TrafficEnv()
    else:
        print("[Config] Dung DummyEnv (khong can SUMO)")
        return DummyEnv()
