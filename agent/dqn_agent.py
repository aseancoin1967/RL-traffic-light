"""
Module: dqn_agent.py
Mô tả: DQN Agent cho bài toán điều khiển đèn giao thông thông minh.
       Kết hợp QNetwork/DuelingQNetwork + ReplayBuffer để học chính sách
       tối ưu tối thiểu hoá tổng thời gian chờ tại ngã tư.

Thuật toán: Deep Q-Network (DQN) với:
    - Experience Replay (phá vỡ tương quan time-step liên tiếp)
    - Target Network    (ổn định Bellman target, tránh moving target)
    - Epsilon-Greedy    (cân bằng exploration vs exploitation)
    - Gradient Clipping (tránh exploding gradient)
"""

# --- Imports ---
import os
import random
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

from agent.network import QNetwork, DuelingQNetwork
from agent.memory import ReplayBuffer, DEFAULT_BATCH_SIZE


# --- Hyperparameters mặc định ---
LEARNING_RATE: float    = 1e-4      # Tốc độ học của optimizer Adam
GAMMA: float            = 0.99      # Hệ số chiết khấu phần thưởng tương lai
EPSILON_START: float    = 1.0       # Xác suất khám phá ban đầu (100%)
EPSILON_END: float      = 0.01      # Xác suất khám phá tối thiểu (1%)
EPSILON_DECAY: float    = 0.995     # Hệ số giảm epsilon mỗi episode
TARGET_UPDATE_FREQ: int = 10        # Cập nhật target network mỗi N episode
MEMORY_CAPACITY: int    = 50_000    # Dung lượng Replay Buffer


# --- Class ---

class DQNAgent:
    """
    Deep Q-Network Agent cho bài toán điều khiển đèn giao thông.

    Agent duy trì 2 mạng:
        - q_network:      Mạng chính, cập nhật mỗi bước learn().
        - target_network: Bản sao của q_network, cập nhật định kỳ
                          để tạo Bellman target ổn định.

    Quy trình sử dụng:
        agent = DQNAgent(state_dim=10, num_actions=2)

        # Trong mỗi step của episode:
        action = agent.select_action(state)
        agent.store(state, action, reward, next_state, done)
        metrics = agent.learn()   # → dict {"loss":..., "q_mean":...} hoặc None

        # Cuối mỗi episode:
        agent.decay_epsilon()
        agent.update_target_network_if_needed(episode)
    """

    def __init__(
        self,
        state_dim: int,
        num_actions: int,
        hidden_dim: int           = 128,
        learning_rate: float      = LEARNING_RATE,
        gamma: float              = GAMMA,
        epsilon_start: float      = EPSILON_START,
        epsilon_end: float        = EPSILON_END,
        epsilon_decay: float      = EPSILON_DECAY,
        batch_size: int           = DEFAULT_BATCH_SIZE,
        memory_capacity: int      = MEMORY_CAPACITY,
        target_update_freq: int   = TARGET_UPDATE_FREQ,
        use_dueling: bool         = False,
        seed: int                 = 42,
        log_dir: str              = "runs/dqn_traffic",
    ) -> None:
        """
        Khởi tạo DQN Agent.

        Args:
            state_dim:          Số chiều observation (từ TraCI).
            num_actions:        Số pha đèn giao thông có thể chọn.
            hidden_dim:         Số neuron trong hidden layers (mặc định 128).
            learning_rate:      Tốc độ học Adam optimizer.
            gamma:              Hệ số chiết khấu phần thưởng (0 < γ ≤ 1).
            epsilon_start:      Giá trị ε ban đầu (exploration).
            epsilon_end:        Giá trị ε tối thiểu.
            epsilon_decay:      Hệ số nhân ε mỗi episode (< 1.0).
            batch_size:         Số transition mỗi lần learn().
            memory_capacity:    Dung lượng Replay Buffer.
            target_update_freq: Cập nhật target network mỗi N episode.
            use_dueling:        True → dùng DuelingQNetwork thay QNetwork.
            seed:               Random seed để tái lập kết quả (mặc định 42).
            log_dir:            Thư mục lưu log TensorBoard.
        """
        # --- Set seed để tái lập kết quả ---
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)

        self.state_dim          = state_dim
        self.num_actions        = num_actions
        self.gamma              = gamma
        self.epsilon            = epsilon_start
        self.epsilon_end        = epsilon_end
        self.epsilon_decay      = epsilon_decay
        self.batch_size         = batch_size
        self.target_update_freq = target_update_freq
       
        # Tự động chọn GPU nếu có, fallback CPU
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Khởi tạo Q-Network và Target Network (cùng kiến trúc)
        NetworkClass = DuelingQNetwork if use_dueling else QNetwork
        self.q_network      = NetworkClass(state_dim, num_actions, hidden_dim).to(self.device)
        self.target_network = NetworkClass(state_dim, num_actions, hidden_dim).to(self.device)

        # Đồng bộ target_network với q_network ngay từ đầu
        self._sync_target_network()
        self.target_network.eval()  # Target network chỉ dùng để inference

        # Optimizer và Loss function
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)
        self.loss_fn   = nn.SmoothL1Loss()  # Huber loss — ổn định hơn MSE khi reward có outlier

        # Replay Buffer
        self.memory = ReplayBuffer(capacity=memory_capacity)

        # TensorBoard writer để theo dõi training
        self.writer     = SummaryWriter(log_dir=log_dir)
        self.learn_step = 0  # Đếm tổng số lần gọi learn()

        print(
            f"[DQNAgent] Khoi tao thanh cong | device={self.device} | "
            f"network={'Dueling' if use_dueling else 'Standard'} DQN | seed={seed}"
        )

    # ---------------------------------------------------------------
    # ACTION SELECTION
    # ---------------------------------------------------------------

    def select_action(
        self,
        state: np.ndarray,
        evaluate: bool = False,
        action_mask: Optional[np.ndarray] = None,
    ) -> int:
        """
        Chọn action theo chiến lược Epsilon-Greedy (hoặc Greedy khi evaluate).

        Args:
            state:    Observation hiện tại từ môi trường, shape (state_dim,).
            evaluate: False (mặc định) → epsilon-greedy (dùng khi training).
                      True             → greedy thuần (dùng khi đánh giá/demo).
            action_mask: Mask các action HỢP LỆ, shape (num_actions,) kiểu bool.
                      None (mặc định) → mọi action hợp lệ (backward-compatible).
                      Dùng để enforce Min-Green (env.get_action_mask()).

        Returns:
            action: Index của pha đèn giao thông được chọn [0, num_actions-1].
        """
        # Danh sách action được phép theo mask
        if action_mask is not None:
            allowed = np.flatnonzero(action_mask)
            if allowed.size == 0:  # an toàn: mask rỗng → coi như cho phép tất cả
                allowed = np.arange(self.num_actions)
        else:
            allowed = np.arange(self.num_actions)

        # Evaluate mode: luôn chọn action tốt nhất, không exploration
        if evaluate or random.random() >= self.epsilon:
            state_tensor = (
                torch.tensor(state, dtype=torch.float32)
                .unsqueeze(0)
                .to(self.device)
            )
            with torch.no_grad():  # Không cần gradient khi inference
                q_values = self.q_network(state_tensor).squeeze(0)
            # Mask: gán -inf cho action không hợp lệ trước khi argmax
            if action_mask is not None and allowed.size < self.num_actions:
                masked = torch.full_like(q_values, float("-inf"))
                idx = torch.as_tensor(allowed, dtype=torch.long, device=self.device)
                masked[idx] = q_values[idx]
                q_values = masked
            return int(q_values.argmax().item())

        # Training mode + exploration: chọn ngẫu nhiên trong các action hợp lệ
        return int(random.choice(allowed))

    # ---------------------------------------------------------------
    # STORE TRANSITION
    # ---------------------------------------------------------------

    def store(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """
        Lưu một transition vào Replay Buffer.

        Wrapper của memory.add() — dùng API này thay vì gọi memory.add() trực tiếp
        để đảm bảo interface thống nhất với Env/Trainer.

        Args:
            state:      Trạng thái hiện tại (observation từ TraCI).
            action:     Action đã thực hiện (index pha đèn).
            reward:     Phần thưởng nhận được (âm tổng thời gian chờ).
            next_state: Trạng thái tiếp theo.
            done:       True nếu episode kết thúc.
        """
        self.memory.add(state, action, reward, next_state, done)

    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """
        Alias của store() — dùng để tương thích với trainer.py (Member 3).
        Gọi store_transition() hay store() đều cho kết quả như nhau.
        """
        self.memory.add(state, action, reward, next_state, done)

    # ---------------------------------------------------------------
    # LEARNING (BELLMAN UPDATE)
    # ---------------------------------------------------------------

    def learn(self) -> Optional[dict]:
        """
        Sample một batch từ ReplayBuffer và cập nhật Q-network.

        Thuật toán:
            1. Sample batch (s, a, r, s', done) từ memory.
            2. Tính target: y = r + γ * max_a'[Q_target(s', a')] * (1 - done)
            3. Tính loss:   L = Huber(Q(s, a), y)  ← SmoothL1Loss, ổn định hơn MSE
            4. Backprop + clip gradient + update weights.
            5. Log metrics vào TensorBoard.

        Returns:
            dict với các metrics: {"loss": float, "q_mean": float, "grad_norm": float}
            hoặc None nếu buffer chưa đủ dữ liệu (< batch_size).
        """
        # Chưa đủ data để train
        if not self.memory.is_ready(self.batch_size):
            return None

        # --- Lấy batch từ Replay Buffer ---
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)

        states      = states.to(self.device)
        actions     = actions.to(self.device)
        rewards     = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones       = dones.to(self.device)

        # --- Tính Q-values hiện tại: Q(s, a) ---
        q_all     = self.q_network(states)
        q_current = q_all.gather(1, actions.unsqueeze(1)).squeeze(1)
        q_mean    = q_all.mean().item()  # Trung bình Q-value của toàn batch

        # --- Tính Bellman target: y = r + γ * max Q_target(s', a') * (1 - done) ---
        with torch.no_grad():
            q_next   = self.target_network(next_states).max(dim=1).values
            q_target = rewards + self.gamma * q_next * (1.0 - dones)

        # --- Tính loss và cập nhật ---
        loss = self.loss_fn(q_current, q_target)

        self.optimizer.zero_grad()
        loss.backward()

        # Gradient clipping — tránh exploding gradient
        grad_norm = nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=10.0)

        self.optimizer.step()

        # --- Ghi log TensorBoard ---
        self.learn_step += 1
        self.writer.add_scalar("Train/Loss",     loss.item(), self.learn_step)
        self.writer.add_scalar("Train/Q_mean",   q_mean,      self.learn_step)
        self.writer.add_scalar("Train/GradNorm", grad_norm,   self.learn_step)

        return {
            "loss":      loss.item(),
            "q_mean":    q_mean,
            "grad_norm": float(grad_norm),
        }

    # ---------------------------------------------------------------
    # EPSILON & TARGET NETWORK
    # ---------------------------------------------------------------

    def decay_epsilon(self) -> None:
        """
        Giảm epsilon sau mỗi episode theo hệ số epsilon_decay.
        Đảm bảo epsilon không xuống dưới epsilon_end.
        """
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def update_target_network_if_needed(self, episode: int) -> None:
        """
        Sao chép trọng số từ q_network sang target_network nếu đã
        đủ target_update_freq episodes.

        Args:
            episode: Episode hiện tại (tính từ 0).
        """
        if episode % self.target_update_freq == 0:
            self._sync_target_network()

    def _sync_target_network(self) -> None:
        """Sao chép toàn bộ trọng số từ q_network sang target_network (hard update)."""
        self.target_network.load_state_dict(self.q_network.state_dict())

    # ---------------------------------------------------------------
    # LOGGING
    # ---------------------------------------------------------------

    def log_episode(self, episode: int, total_reward: float, total_wait: float) -> None:
        """
        Ghi các metric sau mỗi episode lên TensorBoard.

        Args:
            episode:      Số thứ tự episode.
            total_reward: Tổng reward nhận được trong episode.
            total_wait:   Tổng thời gian chờ của tất cả xe (giây).
        """
        self.writer.add_scalar("Episode/TotalReward",  total_reward, episode)
        self.writer.add_scalar("Episode/TotalWaiting", total_wait,   episode)
        self.writer.add_scalar("Episode/Epsilon",      self.epsilon,  episode)

    # ---------------------------------------------------------------
    # SAVE / LOAD
    # ---------------------------------------------------------------

    def save(self, path: str) -> None:
        """
        Lưu trọng số q_network ra file .pth.

        Args:
            path: Đường dẫn file lưu (ví dụ: 'outputs/models/dqn_ep100.pth').
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self.q_network.state_dict(), path)
        print(f"[DQNAgent] Da luu model -> {path}")

    def load(self, path: str, map_location: Optional[str] = None) -> None:
        """
        Load trọng số vào q_network từ file .pth.

        Args:
            path:         Đường dẫn file đã lưu.
            map_location: Device đích khi load (ví dụ: 'cpu', 'cuda:0').
                          None → tự động dùng self.device.
        """
        device = map_location if map_location else self.device
        state_dict = torch.load(path, map_location=device)
        current_state = self.q_network.state_dict()

        adapted = []
        for key, loaded_tensor in list(state_dict.items()):
            if key not in current_state:
                continue

            target_tensor = current_state[key]
            if loaded_tensor.shape == target_tensor.shape:
                continue

            # Compatibility for checkpoints trained with STATE_DIM=14.
            # The new state removed the final 2 emergency features, so the first
            # linear layer can be truncated from 14 inputs to 12.
            if (
                loaded_tensor.ndim == 2
                and target_tensor.ndim == 2
                and loaded_tensor.shape[0] == target_tensor.shape[0]
            ):
                old_in = loaded_tensor.shape[1]
                new_in = target_tensor.shape[1]
                if old_in > new_in:
                    state_dict[key] = loaded_tensor[:, :new_in]
                    adapted.append(f"{key}: {old_in}->{new_in}")
                    continue
                if old_in < new_in:
                    padded = target_tensor.clone()
                    padded[:, :old_in] = loaded_tensor
                    state_dict[key] = padded
                    adapted.append(f"{key}: {old_in}->{new_in}")
                    continue

        self.q_network.load_state_dict(state_dict)
        self._sync_target_network()
        if adapted:
            print(
                "[DQNAgent] Adapted checkpoint input dimension(s): "
                + ", ".join(adapted)
            )
        print(f"[DQNAgent] Da load model <- {path}")


# --- Main: test nhanh module (không cần SUMO) ---
if __name__ == "__main__":
    STATE_DIM        = 10   # 4 queue_norm + 4 wait_norm + 2 phase_one_hot
    NUM_ACTIONS      = 2    # 0=NS_green, 1=EW_green
    NUM_EPISODES     = 5
    STEPS_PER_EP     = 50

    agent = DQNAgent(
        state_dim=STATE_DIM,
        num_actions=NUM_ACTIONS,
        log_dir="runs/test_run",
        seed=42,
    )

    print(f"\nBat dau gia lap {NUM_EPISODES} episode...\n")

    for episode in range(NUM_EPISODES):
        state        = np.random.rand(STATE_DIM).astype(np.float32)
        total_reward = 0.0
        losses       = []

        for step in range(STEPS_PER_EP):
            # Dùng API mới: select_action + store
            action     = agent.select_action(state)
            next_state = np.random.rand(STATE_DIM).astype(np.float32)
            reward     = -float(np.random.uniform(0, 10))
            done       = step == STEPS_PER_EP - 1

            agent.store(state, action, reward, next_state, done)

            # learn() trả dict hoặc None
            metrics = agent.learn()
            if metrics is not None:
                losses.append(metrics["loss"])

            total_reward += reward
            state = next_state

        agent.decay_epsilon()
        agent.update_target_network_if_needed(episode)
        agent.log_episode(episode, total_reward, abs(total_reward))

        avg_loss = sum(losses) / len(losses) if losses else 0.0
        print(
            f"Episode {episode+1:>3} | "
            f"Reward: {total_reward:>8.2f} | "
            f"Epsilon: {agent.epsilon:.4f} | "
            f"Avg Loss: {avg_loss:.6f} | "
            f"Memory: {len(agent.memory)}"
        )

    agent.writer.close()
    print("\nTest hoan thanh!")
