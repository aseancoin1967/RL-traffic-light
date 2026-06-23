"""
Module: config.py
Mô tả: Các hằng số và helper dùng chung cho toàn bộ dự án.
       Tập trung tất cả tham số ở đây để dễ điều chỉnh.
Owner: Member 2
"""

# --- Imports ---
import os
from typing import Protocol, Tuple
import numpy as np


# ---------------------------------------------------------------
# SUMO Configuration (Member 1's network info)
# ---------------------------------------------------------------

# ID nút đèn giao thông tại ngã tư trung tâm
TLS_ID: str = "J_center"

# Các edge đầu vào (4 hướng), mỗi edge có 3 làn (_0, _1, _2)
IN_EDGES: list = ["north_in", "east_in", "south_in", "west_in"]
NUM_LANES_PER_EDGE: int = 3

# Tất cả 12 làn vào ngã tư (dùng cho reward tính chính xác)
IN_LANES: list = [
    f"{edge}_{i}"
    for edge in IN_EDGES
    for i in range(NUM_LANES_PER_EDGE)
]

# Ánh xạ phase index → ý nghĩa
PHASES: dict = {
    0: "NS_green",   # Bắc-Nam xanh, Đông-Tây đỏ
    1: "NS_yellow",  # Bắc-Nam vàng
    2: "EW_green",   # Đông-Tây xanh, Bắc-Nam đỏ
    3: "EW_yellow",  # Đông-Tây vàng
}

# Đường dẫn file SUMO config theo kịch bản lưu lượng
SUMO_SCENARIO_CONFIGS: dict = {
    "low":     "sumo/config_low.sumocfg",
    "med":     "sumo/config_med.sumocfg",
    "high":    "sumo/config_high.sumocfg",
    "asym_ns": "sumo/config_asym_ns.sumocfg",  # Bắc-Nam nặng >> Đông-Tây nhẹ (adaptivity)
    "asym_ew": "sumo/config_asym_ew.sumocfg",  # Đông-Tây nặng >> Bắc-Nam nhẹ (mirror)
}

# Tự động đăng ký scenario sinh bởi tools/gen_scenarios.py (sumo/generated/*.sumocfg).
# name = tên file (vd 'test_reversal', 'train_rand_00'). Không phải sửa tay dict này.
import glob as _glob
_GEN_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sumo", "generated")
for _cfg in sorted(_glob.glob(os.path.join(_GEN_DIR, "*.sumocfg"))):
    _name = os.path.splitext(os.path.basename(_cfg))[0]
    SUMO_SCENARIO_CONFIGS.setdefault(_name, "sumo/generated/" + os.path.basename(_cfg))

DEFAULT_SCENARIO: str = "high"

# Dict tổng hợp cho SUMO — trainer.py, run_baseline.py, test_demo.py dùng
SUMO_CONFIG: dict = {
    "tls_id":         TLS_ID,
    "in_edges":       IN_EDGES,
    "in_lanes":       IN_LANES,
    "num_lanes":      NUM_LANES_PER_EDGE,
    "phases":         PHASES,
    "scenario_cfgs":  SUMO_SCENARIO_CONFIGS,
    "default_scenario": DEFAULT_SCENARIO,
    "max_steps":      3600,
}


# ---------------------------------------------------------------
# Hyperparameters Training
# ---------------------------------------------------------------
NUM_EPISODES: int    = 500   
MAX_STEPS: int       = 3600
SAVE_EVERY: int      = 20
PRINT_EVERY: int     = 10
MODEL_SAVE_DIR: str  = "outputs/models"
LOG_DIR: str         = "runs/dqn_traffic"

# Dict tổng hợp cho training — trainer.py dùng
TRAIN_CONFIG: dict = {
    "num_episodes":    NUM_EPISODES,
    "max_steps":       MAX_STEPS,
    "save_interval":   SAVE_EVERY,
    "print_every":     PRINT_EVERY,
    "log_file":        "outputs/logs/train_log.csv",
    "baseline_log":    "outputs/logs/baseline_log.csv",
    "best_model_path": os.path.join(MODEL_SAVE_DIR, "dqn_best.pth"),
}


# ---------------------------------------------------------------
# Agent Parameters  (state/action dims phải khớp với traffic_env.py)
# ---------------------------------------------------------------
#
# State: 4 queue_norm + 4 wait_norm + 2 phase_one_hot + 1 duration_norm + 1 max_wait_norm = 12
STATE_DIM: int       = 12
NUM_ACTIONS: int     = 2       # 0 = NS_green, 1 = EW_green (env tự chèn yellow)
USE_DUELING: bool    = True    # Dueling DQN — tách V(s) + A(s,a), tốt hơn cho traffic

# Dict tổng hợp cho agent — trainer.py, test_demo.py dùng
AGENT_CONFIG: dict = {
    "state_dim":      STATE_DIM,
    "action_dim":     NUM_ACTIONS,
    "epsilon_start":  1.0,
    "epsilon_min":    0.01,
    "epsilon_decay":  0.995,
}


# ---------------------------------------------------------------
# Min-Green Time (Action Masking)
# ---------------------------------------------------------------
# Thời gian xanh tối thiểu (giây). Min-green được enforce bằng ACTION MASKING
# trong agent.select_action() — KHÔNG còn nhét vào reward (tránh vách đứng).
# Lưu ý: current_phase_duration tăng theo bội số ACTION_STEPS (=10s), nên
# MIN_GREEN_TIME=20 ⇒ phải giữ pha ít nhất 2 action block trước khi được đổi.
MIN_GREEN_TIME: int = 20


# ---------------------------------------------------------------
# Reward Configuration (lean, bounded — xem env/reward.py)
# ---------------------------------------------------------------
# Tất cả trọng số/normalizer tập trung tại đây để dễ tinh chỉnh.
# Biên reward xác định ≈ [-3.25, +0.5] với cấu hình mặc định dưới đây:
#   base ∈ [-(W_QUEUE+W_QUEUE_SQ+W_WAIT+W_FAIR), 0] = [-2.75, 0]
#   shaping ∈ [-W_SHAPE*GAMMA, +W_SHAPE] ≈ [-0.495, +0.5]
REWARD_CONFIG: dict = {
    "W_QUEUE":    1.0,    # phạt tuyến tính hàng đợi (queue_norm đã cap ≤ 1)
    "W_QUEUE_SQ": 0.25,   # giảm phạt bậc 2 để bớt ép agent đảo pha kiểu fixed-timer
    "W_WAIT":     1.0,    # tăng phạt thời gian chờ để vẫn chống starvation/gridlock
    "W_FAIR":     0.5,    # phạt fairness (xe chờ lâu nhất)
    "W_SHAPE":    0.5,    # hệ số potential-based shaping
    "GAMMA":      0.99,   # discount cho shaping — khớp gamma của agent
    "FAIR_NORM":  200.0,  # ngưỡng max_wait → 1.0 (cao hơn 100 để 'đói' vẫn báo)
    # Phạt đổi pha (lost-time). Mặc định 0.0 (không đổi hành vi cũ). Sweep qua biến
    # môi trường: DQN_W_SWITCH=0.1 python trainer/trainer.py ...
    "W_SWITCH":   float(os.environ.get("DQN_W_SWITCH", "0.0")),
}


# ---------------------------------------------------------------
# Environment Protocol
# ---------------------------------------------------------------

class EnvProtocol(Protocol):
    """Interface chuẩn mà TrafficEnv (Member 3) phải implement."""

    def reset(self) -> np.ndarray:
        """Khởi động SUMO, reset. Trả về state ban đầu."""
        raise NotImplementedError

    def step(self, action: int) -> Tuple[np.ndarray, float, bool]:
        """
        Thực hiện action, chạy mô phỏng 1 bước.

        Returns:
            next_state, reward, done
        """
        raise NotImplementedError

    def close(self) -> None:
        """Đóng kết nối SUMO."""
        raise NotImplementedError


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
        # last_info: tương thích với TrafficEnv để trainer.py không crash
        self.last_info: dict = {"avg_waiting_time": 0.0, "queue_length": 0.0}

    def reset(self) -> np.ndarray:
        self._step_count = 0
        self.last_info = {"avg_waiting_time": 0.0, "queue_length": 0.0}
        return np.random.rand(self.state_dim).astype(np.float32)

    def step(self, action: int) -> Tuple[np.ndarray, float, bool]:
        self._step_count += 1
        next_state = np.random.rand(self.state_dim).astype(np.float32)
        reward     = -float(np.random.uniform(0, 10))
        done       = self._step_count >= MAX_STEPS
        # Cập nhật last_info sau mỗi bước (giả lập thông tin môi trường)
        self.last_info = {
            "avg_waiting_time": abs(reward),
            "queue_length": float(np.random.randint(0, 10)),
        }
        return next_state, reward, done

    def close(self) -> None:
        pass


# ---------------------------------------------------------------
# load_env helper
# ---------------------------------------------------------------

def load_env(use_sumo: bool = False, scenario: str = DEFAULT_SCENARIO,
             use_gui: bool = False) -> EnvProtocol:
    """
    Tải môi trường phù hợp.

    Args:
        use_sumo:  True → TrafficEnv thật (cần SUMO + env/traffic_env.py).
                   False → DummyEnv để test (mặc định).
        scenario:  'low', 'med', 'high' — kịch bản lưu lượng xe.
        use_gui:   True → mở SUMO GUI (chỉ khi use_sumo=True).
    """
    if use_sumo:
        from env.traffic_env import TrafficEnv  # type: ignore
        print(f"[Config] Dung TrafficEnv (SUMO thuc, scenario={scenario})")
        return TrafficEnv(scenario=scenario, use_gui=use_gui)
    else:
        print("[Config] Dung DummyEnv (khong can SUMO)")
        return DummyEnv()
