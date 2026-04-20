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
from typing import Tuple, Dict, Any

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


# --- Constants ---
# Pha đèn xanh (20 ký tự — 5 connections/hướng × 4 hướng)
GREEN_PHASES = [
    'gGGGggrrrrgGGGggrrrr',   # 0: Bắc-Nam Xanh
    'grrrrgGGGggrrrrgGGGg',   # 1: Đông-Tây Xanh
]

# Pha đèn vàng tương ứng
YELLOW_PHASES = [
    'gyyyygrrrrgyyyygrrrr',   # Bắc-Nam Vàng
    'grrrrgyyyygrrrrgyyyy',   # Đông-Tây Vàng
]


class TrafficEnv:
    """
    Wrapper Gym-like cho môi trường giao thông SUMO giao tiếp qua TraCI.

    API Interface:
        reset()      → state (np.array)
        step(action) → (next_state, reward, done, info)
        close()      → None
    """

    def __init__(self, config: dict, use_gui: bool = False):
        """
        Khởi tạo môi trường.

        Tham số:
            config (dict): Dictionary cấu hình từ config.py (SUMO_CONFIG).
            use_gui (bool): True để mở SUMO GUI, False chạy CLI (nhanh hơn).
        """
        self.config = config
        self.use_gui = use_gui
        self.max_steps = config['max_steps']

        # Chọn binary và file cấu hình phù hợp
        sumo_binary = "sumo-gui" if self.use_gui else "sumo"
        sumo_cfg = config['gui_cfg'] if self.use_gui else config['cli_cfg']
        self.sumo_cmd = [sumo_binary, "-c", sumo_cfg]

        # Hằng số từ SUMO network
        self.tls_id = 'J_center'
        self.in_edges = ['north_in', 'south_in', 'east_in', 'west_in']
        self.num_lanes = 3

        # Trạng thái nội bộ
        self.step_cnt = 0
        self.current_phase_idx = 0

        # Tính state_dim và action_dim
        self.state_dim = len(self.in_edges) * self.num_lanes * 2  # queue + wait per lane
        self.action_dim = len(GREEN_PHASES)

    def reset(self) -> np.ndarray:
        """
        Khởi động lại SUMO, trả về trạng thái ban đầu.

        Returns:
            state (np.ndarray): Vector trạng thái ban đầu (24 phần tử).
        """
        # Đóng kết nối cũ nếu còn
        if traci.isLoaded():
            traci.close()

        traci.start(self.sumo_cmd)
        self.step_cnt = 0
        self.current_phase_idx = 0

        # Ép đèn giao thông tuân theo điều khiển từ script
        traci.trafficlight.setRedYellowGreenState(
            self.tls_id, GREEN_PHASES[self.current_phase_idx]
        )

        return self._get_state()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """
        Thực thi hành động và chạy qua N bước mô phỏng.

        Tham số:
            action (int): 0 (Bắc-Nam Xanh) hoặc 1 (Đông-Tây Xanh).

        Returns:
            next_state (np.ndarray): Trạng thái mới.
            reward (float): Phần thưởng (càng âm = càng ùn tắc).
            done (bool): True nếu simulation kết thúc.
            info (dict): Thông tin bổ sung (metrics).
        """
        # Nếu agent muốn chuyển pha đèn → chạy pha VÀNG trước
        if action != self.current_phase_idx:
            traci.trafficlight.setRedYellowGreenState(
                self.tls_id, YELLOW_PHASES[self.current_phase_idx]
            )
            for _ in range(self.config.get('yellow_duration', 3)):
                traci.simulationStep()
                self.step_cnt += 1

            # Cập nhật pha hiện tại
            self.current_phase_idx = action

        # Chạy pha đèn XANH trong N bước mô phỏng
        traci.trafficlight.setRedYellowGreenState(
            self.tls_id, GREEN_PHASES[self.current_phase_idx]
        )
        for _ in range(self.config.get('green_duration', 10)):
            traci.simulationStep()
            self.step_cnt += 1

        # Thu thập kết quả
        next_state = self._get_state()
        reward = calculate_reward(self.in_edges, self.num_lanes, alpha=0.5)
        done = self.step_cnt >= self.max_steps

        # Tính metrics cho info dict
        total_queue, total_wait = self._get_metrics()
        num_total_lanes = len(self.in_edges) * self.num_lanes
        avg_waiting_time = total_wait / max(num_total_lanes, 1)

        info = {
            'total_queue':          total_queue,
            'total_wait':           total_wait,
            'avg_waiting_time':     avg_waiting_time,
            'step_count':           self.step_cnt,
            'current_phase':        self.current_phase_idx,
        }

        return next_state, reward, done, info

    def _get_state(self) -> np.ndarray:
        """
        Trích xuất trạng thái từ SUMO qua TraCI.

        Returns:
            state_vector (np.ndarray): Mảng 1D gồm 24 phần tử
                [queue_lane_0, ..., queue_lane_11, wait_lane_0, ..., wait_lane_11]
        """
        queue_lengths = []
        waiting_times = []

        for edge_id in self.in_edges:
            for lane_index in range(self.num_lanes):
                lane_id = f"{edge_id}_{lane_index}"
                # Số xe đang dừng (tốc độ < 0.1 m/s)
                queue_lengths.append(
                    traci.lane.getLastStepHaltingNumber(lane_id)
                )
                # Tổng thời gian chờ trên làn (giây)
                waiting_times.append(
                    traci.lane.getWaitingTime(lane_id)
                )

        # Nối thành mảng 1D: 12 queue + 12 wait = 24 phần tử
        state_vector = np.array(queue_lengths + waiting_times, dtype=np.float32)
        return state_vector

    def _get_metrics(self) -> Tuple[float, float]:
        """
        Tính tổng queue length và waiting time trên toàn bộ ngã tư.

        Returns:
            (total_queue, total_wait): Tuple 2 giá trị float.
        """
        total_queue = 0.0
        total_wait = 0.0

        for edge_id in self.in_edges:
            for lane_index in range(self.num_lanes):
                lane_id = f"{edge_id}_{lane_index}"
                total_queue += traci.lane.getLastStepHaltingNumber(lane_id)
                total_wait += traci.lane.getWaitingTime(lane_id)

        return total_queue, total_wait

    def close(self):
        """Ngắt kết nối TraCI an toàn."""
        if traci.isLoaded():
            traci.close()
