"""
Module: network.py
Mô tả: Định nghĩa kiến trúc Neural Network cho DQN agent.
       Bao gồm QNetwork cơ bản và DuelingQNetwork nâng cao.
       Cả hai đều dùng chung interface, có thể hoán đổi trong DQNAgent.
"""

# --- Imports ---
import torch
import torch.nn as nn
import torch.nn.functional as F

# --- Constants ---
DEFAULT_HIDDEN_DIM: int = 128  # Số neuron mặc định cho mỗi hidden layer


# --- Classes ---

class QNetwork(nn.Module):
    """
    Mạng Q-Network cơ bản cho DQN.

    Kiến trúc: Input → FC(128, ReLU) → FC(128, ReLU) → Output(num_actions)

    Đầu ra là Q(s, a) cho tất cả actions, không dùng activation ở output
    vì Q-value có thể âm hoặc dương tuỳ ý.
    """

    def __init__(
        self,
        state_dim: int,
        num_actions: int,
        hidden_dim: int = DEFAULT_HIDDEN_DIM,
    ) -> None:
        """
        Khởi tạo QNetwork.

        Args:
            state_dim:   Số chiều của state (observation space từ TraCI).
            num_actions: Số lượng action (số pha đèn giao thông).
            hidden_dim:  Số neuron trong mỗi hidden layer (mặc định 128).
        """
        super(QNetwork, self).__init__()

        # Xây dựng các fully connected layers
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, num_actions)

        # Khởi tạo trọng số He initialization — phù hợp với ReLU
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """
        Khởi tạo trọng số bằng He (Kaiming) initialization.
        Giúp giữ variance ổn định qua các layer, tránh vanishing/exploding gradient.
        """
        for layer in [self.fc1, self.fc2, self.fc_out]:
            nn.init.kaiming_uniform_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: tính Q(s, a) cho tất cả actions.

        Args:
            state: Tensor shape (batch_size, state_dim) hoặc (state_dim,).

        Returns:
            Tensor shape (batch_size, num_actions) — Q-value cho mọi action.
        """
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        return self.fc_out(x)  # Không dùng activation ở output layer


class DuelingQNetwork(nn.Module):
    """
    Dueling Q-Network — biến thể nâng cao của QNetwork.

    Tách luồng tính toán thành 2 nhánh độc lập:
        - Value stream    V(s):    giá trị của state, bất kể action nào.
        - Advantage stream A(s,a): lợi thế tương đối của từng action.

    Công thức kết hợp:
        Q(s, a) = V(s) + [A(s, a) - mean_a(A(s, a))]

    Trừ mean(A) để đảm bảo identifiability: buộc advantage trung bình = 0.

    Ưu điểm so với QNetwork cơ bản:
        - Học được giá trị state ngay cả khi action không ảnh hưởng nhiều.
        - Hội tụ nhanh hơn trong bài toán điều khiển đèn giao thông
          (nhiều trạng thái có cùng optimal action).
    """

    def __init__(
        self,
        state_dim: int,
        num_actions: int,
        hidden_dim: int = DEFAULT_HIDDEN_DIM,
    ) -> None:
        """
        Khởi tạo DuelingQNetwork.

        Args:
            state_dim:   Số chiều của state.
            num_actions: Số lượng action (số pha đèn giao thông).
            hidden_dim:  Số neuron trong hidden layers (mặc định 128).
        """
        super(DuelingQNetwork, self).__init__()

        # Lớp chia sẻ: trích xuất đặc trưng chung từ state
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
        )

        # Nhánh Value: V(s) — scalar, đánh giá state tốt/xấu tổng thể
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        # Nhánh Advantage: A(s, a) — vector num_actions chiều
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_actions),
        )

        # Khởi tạo trọng số He initialization
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """Khởi tạo trọng số bằng He (Kaiming) initialization cho mọi Linear layer."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_uniform_(module.weight, nonlinearity="relu")
                nn.init.zeros_(module.bias)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Forward pass theo công thức Dueling DQN.

        Args:
            state: Tensor shape (batch_size, state_dim).

        Returns:
            Tensor shape (batch_size, num_actions) — Q-values cho mọi action.
        """
        # Trích xuất đặc trưng chung
        features = self.shared(state)

        # Tính value và advantage riêng biệt
        value = self.value_stream(features)          # shape: (batch, 1)
        advantage = self.advantage_stream(features)  # shape: (batch, num_actions)

        # Kết hợp: trừ mean(A) để tránh identifiability problem
        q_values = value + (advantage - advantage.mean(dim=1, keepdim=True))
        return q_values


# --- Main: test nhanh module không cần chạy training ---
if __name__ == "__main__":
    # Tham số thử nghiệm cho bài toán đèn giao thông 1 ngã tư 4 hướng
    STATE_DIM = 8    # 4 lane queue length + 4 lane waiting time (chuẩn hoá)
    NUM_ACTIONS = 4  # 4 pha đèn giao thông
    BATCH_SIZE = 32

    print("=" * 50)
    print("Test QNetwork")
    print("=" * 50)
    q_net = QNetwork(state_dim=STATE_DIM, num_actions=NUM_ACTIONS)
    dummy_state = torch.randn(BATCH_SIZE, STATE_DIM)
    output = q_net(dummy_state)
    print(f"Input shape  : {dummy_state.shape}")   # (32, 8)
    print(f"Output shape : {output.shape}")         # (32, 4)
    print(f"Model:\n{q_net}\n")

    print("=" * 50)
    print("Test DuelingQNetwork")
    print("=" * 50)
    dueling_net = DuelingQNetwork(state_dim=STATE_DIM, num_actions=NUM_ACTIONS)
    output_dueling = dueling_net(dummy_state)
    print(f"Input shape  : {dummy_state.shape}")   # (32, 8)
    print(f"Output shape : {output_dueling.shape}")  # (32, 4)
    print(f"Model:\n{dueling_net}")
