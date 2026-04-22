"""
traffic_env.py — Gym-like Environment kết nối SUMO qua TraCI.

Module này đóng gói mô phỏng SUMO thành một môi trường chuẩn API,
cho phép Agent tương tác qua các phương thức reset() và step().
Owner: Member 3
"""

# --- Imports ---
import os
import sys
import numpy as np
from typing import Tuple

# Thêm SUMO_HOME vào path để import traci
if 'SUMO_HOME' in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
    if tools not in sys.path:
        sys.path.append(tools)
else:
    sys.exit("[ERROR] Vui long cau hinh bien moi truong 'SUMO_HOME'.")

import traci

# Đảm bảo có thể import từ thư mục root
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from env.reward import calculate_reward

# === COPY VÀO traffic_env.py ===
SUMOCFG      = "sumo/config.sumocfg"

TLS_ID       = "J_center"

# Các làn vào ngã tư (theo thứ tự incLanes trong map.net.xml)
IN_LANES     = ["north_in_0", "east_in_0", "south_in_0", "west_in_0"]

# Ánh xạ phase index → ý nghĩa (programID="baseline" trong additional.add.xml)
PHASES = {
    0: "NS_green",   # Bắc-Nam xanh, Đông-Tây đỏ  (93s)
    1: "NS_yellow",  # Bắc-Nam vàng               (12s)
    2: "EW_green",   # Đông-Tây xanh, Bắc-Nam đỏ  (93s)
    3: "EW_yellow",  # Đông-Tây vàng              (12s)
}

# Kịch bản lưu lượng (chỉnh vehsPerHour trong routes.rou.xml)
ROUTE_SCENARIOS = {
    "low":  60,   # xe/giờ mỗi hướng
    "med":  150,  # xe/giờ mỗi hướng (mặc định)
    "high": 450,  # xe/giờ mỗi hướng
}
# ==================================

class TrafficEnv:
    """
    Wrapper Gym-like cho môi trường giao thông SUMO giao tiếp qua TraCI.

    API Interface (EnvProtocol):
        reset()      → state (np.ndarray)
        step(action) → (next_state, reward, done)
        close()      → None
    """

    def __init__(self, use_gui: bool = False, max_steps: int = 3600):
        """
        Khởi tạo môi trường.
        
        Tham số:
            use_gui (bool): True để mở SUMO GUI, False chạy CLI (nhanh hơn).
            max_steps (int): Số bước tối đa cho mỗi episode.
        """
        self.use_gui = use_gui
        self.max_steps = max_steps

        # Chọn binary
        sumo_binary = "sumo-gui" if self.use_gui else "sumo"
        
        # Thêm flag --no-step-log --no-warnings để tăng tốc độ log
        self.sumo_cmd = [
            sumo_binary, 
            "-c", SUMOCFG, 
            "--no-step-log", "true", 
            "--no-warnings", "true",
            "--waiting-time-memory", "1000" # Quan trọng cho getWaitingTime()
        ]

        # Hằng số từ SUMO network
        self.tls_id = TLS_ID
        self.in_lanes = IN_LANES

        # Trạng thái nội bộ
        self.step_cnt = 0
        self.current_phase_idx = 0

        # Tính state_dim và action_dim theo config.py
        self.state_dim = 8  # 4 queue + 4 waiting time
        self.action_dim = 4 # Số pha đèn giao thông

    def reset(self) -> np.ndarray:
        """
        Khởi động lại SUMO, trả về trạng thái ban đầu.

        Returns:
            state (np.ndarray): Vector trạng thái ban đầu (8 phần tử).
        """
        # Đóng kết nối cũ nếu còn
        if traci.isLoaded():
            traci.close()

        traci.start(self.sumo_cmd)
        self.step_cnt = 0
        self.current_phase_idx = 0

        # Ép đèn giao thông tuân theo pha ban đầu
        traci.trafficlight.setPhase(self.tls_id, self.current_phase_idx)

        return self._get_state()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool]:
        """
        Thực thi hành động và chạy 1 bước mô phỏng.

        Tham số:
            action (int): Index của pha đèn (0, 1, 2, hoặc 3).

        Returns:
            next_state (np.ndarray): Trạng thái mới (8 phần tử).
            reward (float): Phần thưởng (càng âm = càng ùn tắc).
            done (bool): True nếu simulation kết thúc (đạt max_steps).
        """
        self.current_phase_idx = action
        traci.trafficlight.setPhase(self.tls_id, self.current_phase_idx)
        
        # Chạy 1 bước mô phỏng (mặc định SUMO step là 1 giây)
        traci.simulationStep()
        self.step_cnt += 1

        # Thu thập trạng thái mới và tính reward
        next_state = self._get_state()
        reward = calculate_reward(self.in_lanes, alpha=0.5)
        
        done = self.step_cnt >= self.max_steps

        return next_state, float(reward), done

    def _get_state(self) -> np.ndarray:
        """
        Trích xuất trạng thái từ SUMO qua TraCI.

        Returns:
            state_vector (np.ndarray): Mảng 1D gồm 8 phần tử
                [queue_lane_0, ..., queue_lane_3, wait_lane_0, ..., wait_lane_3]
        """
        queue_lengths = []
        waiting_times = []

        for lane_id in self.in_lanes:
            # Số xe đang dừng (tốc độ < 0.1 m/s)
            queue_lengths.append(
                traci.lane.getLastStepHaltingNumber(lane_id)
            )
            # Tổng thời gian chờ của các xe trên làn (giây)
            waiting_times.append(
                traci.lane.getWaitingTime(lane_id)
            )

        # Nối thành mảng 1D: 4 queue + 4 wait = 8 phần tử
        state_vector = np.array(queue_lengths + waiting_times, dtype=np.float32)
        return state_vector

    def close(self) -> None:
        """Ngắt kết nối TraCI an toàn."""
        if traci.isLoaded():
            traci.close()
