"""
Module: memory.py
Mô tả: Replay Buffer cho DQN agent.
       Lưu trữ các transition (s, a, r, s', done) và sample ngẫu nhiên
       batch để huấn luyện — kỹ thuật "experience replay" giúp phá vỡ
       tương quan giữa các bước liên tiếp, ổn định quá trình training.
"""

# --- Imports ---
import random
import numpy as np
from collections import deque
from typing import Tuple

import torch


# --- Constants ---
DEFAULT_CAPACITY: int = 50_000   # Số lượng transition tối đa lưu trữ
DEFAULT_BATCH_SIZE: int = 64     # Số transition mỗi lần sample để train


# --- Transition type alias ---
# Một transition gồm: (state, action, reward, next_state, done)
Transition = Tuple[np.ndarray, int, float, np.ndarray, bool]


# --- Class ---

class ReplayBuffer:
    """
    Experience Replay Buffer cho DQN.

    Lưu các transition theo cơ chế FIFO (First-In First-Out):
    khi đầy, transition cũ nhất bị ghi đè bởi transition mới.

    Cách dùng:
        memory = ReplayBuffer(capacity=50_000)
        memory.add(state, action, reward, next_state, done)

        if len(memory) >= batch_size:
            states, actions, rewards, next_states, dones = memory.sample(batch_size)
    """

    def __init__(self, capacity: int = DEFAULT_CAPACITY) -> None:
        """
        Khởi tạo ReplayBuffer.

        Args:
            capacity: Số transition tối đa lưu trữ. Khi vượt quá,
                      transition cũ nhất sẽ bị xoá tự động (deque FIFO).
        """
        self.capacity = capacity
        # deque với maxlen tự động xoá phần tử cũ khi đầy
        self.buffer: deque[Transition] = deque(maxlen=capacity)

    def add(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """
        Lưu một transition vào buffer.

        Args:
            state:      Trạng thái hiện tại (observation từ TraCI).
            action:     Action đã thực hiện (index pha đèn giao thông).
            reward:     Phần thưởng nhận được (âm tổng thời gian chờ).
            next_state: Trạng thái tiếp theo sau khi thực hiện action.
            done:       True nếu episode kết thúc, False nếu chưa.
        """
        transition: Transition = (state, action, reward, next_state, done)
        self.buffer.append(transition)

    def sample(self, batch_size: int = DEFAULT_BATCH_SIZE) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """
        Sample ngẫu nhiên một batch transition từ buffer.

        Trả về tensor đã sẵn sàng đưa vào mạng PyTorch.
        Sampling ngẫu nhiên giúp phá vỡ tương quan thời gian giữa
        các bước liên tiếp — điều kiện cần cho DQN hội tụ.

        Args:
            batch_size: Số transition muốn lấy ra.

        Returns:
            Tuple gồm 5 Tensor:
                states:      (batch_size, state_dim)   — float32
                actions:     (batch_size,)              — int64
                rewards:     (batch_size,)              — float32
                next_states: (batch_size, state_dim)   — float32
                dones:       (batch_size,)              — float32 (0.0 / 1.0)

        Raises:
            ValueError: Nếu buffer chưa đủ batch_size transition.
        """
        if len(self.buffer) < batch_size:
            raise ValueError(
                f"Buffer chỉ có {len(self.buffer)} transition, "
                f"cần ít nhất {batch_size} để sample."
            )

        # Lấy ngẫu nhiên batch_size transition từ buffer
        batch: list[Transition] = random.sample(self.buffer, batch_size)

        # Unpack và chuyển về numpy trước khi sang tensor (nhanh hơn)
        states, actions, rewards, next_states, dones = zip(*batch)

        states_tensor      = torch.tensor(np.array(states),      dtype=torch.float32)
        actions_tensor     = torch.tensor(np.array(actions),     dtype=torch.int64)
        rewards_tensor     = torch.tensor(np.array(rewards),     dtype=torch.float32)
        next_states_tensor = torch.tensor(np.array(next_states), dtype=torch.float32)
        # done = True (1.0) → phần tử (1 - done) trong Bellman sẽ = 0
        dones_tensor       = torch.tensor(np.array(dones),       dtype=torch.float32)

        return states_tensor, actions_tensor, rewards_tensor, next_states_tensor, dones_tensor

    def __len__(self) -> int:
        """Trả về số lượng transition hiện đang có trong buffer."""
        return len(self.buffer)

    def is_ready(self, batch_size: int = DEFAULT_BATCH_SIZE) -> bool:
        """
        Kiểm tra buffer đã đủ dữ liệu để bắt đầu training chưa.
        Args:
            batch_size: Số transition tối thiểu cần có.
        Returns:
            True nếu len(buffer) >= batch_size.
        """
        return len(self.buffer) >= batch_size

    def __repr__(self) -> str:
        return (
            f"ReplayBuffer("
            f"size={len(self.buffer)}/{self.capacity})"
        )


# --- Main: test nhanh module ---
if __name__ == "__main__":
    STATE_DIM   = 10   # 4 queue_norm + 4 wait_norm + 2 phase_one_hot
    NUM_ACTIONS = 2    # 0=NS_green, 1=EW_green
    BATCH_SIZE  = 32
    CAPACITY    = 1_000

    memory = ReplayBuffer(capacity=CAPACITY)
    print(f"Khởi tạo: {memory}")

    # Giả lập thu thập transition từ môi trường
    for step in range(100):
        state      = np.random.rand(STATE_DIM).astype(np.float32)
        action     = random.randint(0, NUM_ACTIONS - 1)
        reward     = -random.uniform(0, 10)   # Phần thưởng âm (tổng thời gian chờ)
        next_state = np.random.rand(STATE_DIM).astype(np.float32)
        done       = step == 99               # Episode kết thúc ở bước cuối

        memory.add(state, action, reward, next_state, done)

    print(f"Sau 100 bước: {memory}")
    print(f"Sẵn sàng train (batch={BATCH_SIZE}): {memory.is_ready(BATCH_SIZE)}")

    # Thử sample một batch
    states, actions, rewards, next_states, dones = memory.sample(BATCH_SIZE)
    print("\n--- Sample batch ---")
    print(f"states      shape: {states.shape}       dtype: {states.dtype}")
    print(f"actions     shape: {actions.shape}      dtype: {actions.dtype}")
    print(f"rewards     shape: {rewards.shape}      dtype: {rewards.dtype}")
    print(f"next_states shape: {next_states.shape}  dtype: {next_states.dtype}")
    print(f"dones       shape: {dones.shape}        dtype: {dones.dtype}")
