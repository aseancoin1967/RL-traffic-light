"""
traffic_env.py — Gym-like Environment kết nối SUMO qua TraCI.

Module này đóng gói mô phỏng SUMO thành một môi trường chuẩn API,
cho phép Agent tương tác qua các phương thức reset() và step().
Owner: Member 3
"""

# --- Imports ---
import os
import sys
import io
import contextlib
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
from config import (
    TLS_ID, IN_EDGES, IN_LANES, NUM_LANES_PER_EDGE,
    PHASES, SUMO_SCENARIO_CONFIGS, DEFAULT_SCENARIO,
    STATE_DIM, NUM_ACTIONS,
)


# --- Hằng số nội bộ ---
YELLOW_DURATION: int = 3      # Số bước SUMO chạy pha vàng khi chuyển phase
ACTION_STEPS: int    = 10     # Số bước SUMO chạy cho mỗi action (action frequency)


class TrafficEnv:
    """
    Wrapper Gym-like cho môi trường giao thông SUMO giao tiếp qua TraCI.

    API Interface (EnvProtocol):
        reset()      → state (np.ndarray)
        step(action) → (next_state, reward, done)
        close()      → None

    Thuộc tính bổ sung (cho Trainer):
        last_info (dict): Chứa 'avg_waiting_time', 'total_queue', 'current_phase'
        in_lanes (list):  Danh sách 12 lane IDs
        in_edges (list):  Danh sách 4 edge IDs
        num_lanes (int):  Số làn mỗi edge (3)
    """

    def __init__(
        self,
        scenario: str = DEFAULT_SCENARIO,
        use_gui: bool = False,
        max_steps: int = 3600,
        action_steps: int = ACTION_STEPS,
        yellow_duration: int = YELLOW_DURATION,
    ):
        """
        Khởi tạo môi trường.

        Tham số:
            scenario (str): 'low', 'med', hoặc 'high' — kịch bản lưu lượng.
            use_gui (bool): True để mở SUMO GUI, False chạy CLI (nhanh hơn).
            max_steps (int): Số bước tối đa cho mỗi episode.
            action_steps (int): Số bước SUMO chạy cho mỗi action.
            yellow_duration (int): Số bước SUMO chạy pha vàng khi chuyển phase.
        """
        self.use_gui = use_gui
        self.max_steps = max_steps
        self.action_steps = action_steps
        self.yellow_duration = yellow_duration

        # Lấy đường dẫn config SUMO theo scenario
        if scenario not in SUMO_SCENARIO_CONFIGS:
            raise ValueError(
                f"Scenario '{scenario}' khong hop le. "
                f"Chon: {list(SUMO_SCENARIO_CONFIGS.keys())}"
            )
        self.scenario = scenario
        self.sumocfg = SUMO_SCENARIO_CONFIGS[scenario]

        # Chọn binary
        sumo_binary = "sumo-gui" if self.use_gui else "sumo"

        # Lệnh khởi động SUMO
        self.sumo_cmd = [
            sumo_binary,
            "-c", self.sumocfg,
            "--no-step-log", "true",
            "--no-warnings", "true",
            "--duration-log.disable", "true",
            "--log", "nul" if os.name == 'nt' else "/dev/null", # Chặn hoàn toàn log của SUMO
            "--waiting-time-memory", "1000",
        ]

        # Hằng số từ SUMO network
        self.tls_id = TLS_ID
        self.in_lanes = IN_LANES       # 12 làn (4 edges × 3 lanes)
        self.in_edges = IN_EDGES       # 4 edges
        self.num_lanes = NUM_LANES_PER_EDGE  # 3 làn/edge

        # Trạng thái nội bộ
        self.step_cnt = 0
        self.current_phase = 0         # Pha hiện tại (0: NS_green, 2: EW_green)

        # Thông tin bổ sung cho Trainer (cập nhật mỗi step)
        self.last_info: Dict[str, Any] = {}
        self.last_queue_norm: float = 0.0  # Đã normalize (dùng trong reward)

        # State/Action dims
        self.state_dim = STATE_DIM     # 10: 4 queue_norm + 4 wait_norm + 2 phase_one_hot
        self.action_dim = NUM_ACTIONS  # 2 (0=NS_green, 1=EW_green)

        # Global Normalization — dùng giới hạn vật lý thực tế của ngã tư
        # Đảm bảo MDP property: cùng state vật lý → cùng vector state
        # bất kể đang chạy kịch bản nào.
        self.GLOBAL_MAX_QUEUE = 150.0   # xe tổng 4 edges
        self.GLOBAL_MAX_WAIT  = 2000.0  # giây tổng 4 edges

    def reset(self, scenario: str = None) -> np.ndarray:
        """
        Khởi động lại SUMO, trả về trạng thái ban đầu.

        Tham số:
            scenario (str, optional): Nếu truyền vào, sẽ đổi sang kịch bản này.
                Dùng trong Curriculum Training: mỗi episode gọi reset(scenario=chosen)

        Returns:
            state (np.ndarray): Vector trạng thái ban đầu (10 phần tử).
        """
        # Cập nhật kịch bản nếu được yêu cầu
        if scenario is not None and scenario in SUMO_SCENARIO_CONFIGS:
            self.scenario = scenario
            self.sumocfg = SUMO_SCENARIO_CONFIGS[scenario]
            sumo_binary = "sumo-gui" if self.use_gui else "sumo"
            self.sumo_cmd = [
                sumo_binary,
                "-c", self.sumocfg,
                "--no-step-log", "true",
                "--no-warnings", "true",
                "--duration-log.disable", "true",
                "--log", "nul" if os.name == 'nt' else "/dev/null",
                "--waiting-time-memory", "1000",
                "--random", "true",  # Bật random seed để mỗi episode sinh xe khác nhau
            ]
        # Đóng kết nối cũ nếu còn
        try:
            if traci.isLoaded():
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    traci.close()
        except traci.exceptions.FatalTraCIError:
            pass

        # Ép C++ stdout/stderr im lặng hoàn toàn qua OS-level redirection
        fd_out = os.dup(1)
        fd_err = os.dup(2)
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, 1)
        os.dup2(devnull, 2)
        try:
            traci.start(self.sumo_cmd)
        finally:
            os.dup2(fd_out, 1)
            os.dup2(fd_err, 2)
            os.close(devnull)
            os.close(fd_out)
            os.close(fd_err)
            
        self.step_cnt = 0
        self.current_phase = 0

        # Ép đèn giao thông tuân theo pha ban đầu (NS_green)
        traci.trafficlight.setPhase(self.tls_id, self.current_phase)

        self.last_info = {
            'avg_waiting_time': 0.0,
            'total_queue': 0.0,
            'total_wait': 0.0,
            'current_phase': self.current_phase,
        }
        self.last_queue_norm = 0.0  # Reset giá trị normalize của queue

        return self._get_state()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool]:
        """
        Thực thi hành động và chạy nhiều bước mô phỏng.

        Logic chuyển pha:
          - Nếu action khác pha hiện tại → chạy pha vàng trước, rồi chuyển pha.
          - Nếu action = pha hiện tại → giữ nguyên, chạy tiếp.

        Tham số:
            action (int): 0 = NS_green, 1 = EW_green.

        Returns:
            next_state (np.ndarray): Trạng thái mới (10 phần tử).
            reward (float): Phần thưởng.
            done (bool): True nếu simulation kết thúc.
        """
        target_phase = 0 if action == 0 else 2

        # --- Xử lý chuyển pha (thêm pha vàng nếu cần) ---
        is_switched = (target_phase != self.current_phase)
        if is_switched:
            # Chạy pha vàng chuyển tiếp
            yellow_phase = self.current_phase + 1  # Phase 1 = NS_yellow, Phase 3 = EW_yellow
            if yellow_phase >= len(PHASES):
                yellow_phase = 1  # Fallback
            traci.trafficlight.setPhase(self.tls_id, yellow_phase)

            for _ in range(self.yellow_duration):
                if self.step_cnt >= self.max_steps:
                    break
                traci.simulationStep()
                self.step_cnt += 1

            # Chuyển sang pha mới
            self.current_phase = target_phase
            traci.trafficlight.setPhase(self.tls_id, self.current_phase)

        # --- Chạy action_steps bước mô phỏng với pha hiện tại ---
        arrived_vehicles = 0
        for _ in range(self.action_steps):
            if self.step_cnt >= self.max_steps:
                break
            traci.simulationStep()
            arrived_vehicles += traci.simulation.getArrivedNumber()
            self.step_cnt += 1

        # --- Tính thông tin bổ sung (cho Trainer/Demo) ---
        total_queue = 0.0
        total_wait = 0.0
        for lane_id in self.in_lanes:
            total_queue += traci.lane.getLastStepHaltingNumber(lane_id)
            total_wait += traci.lane.getWaitingTime(lane_id)

        # Phạt nặng những xe kẹt ở ngoài bản đồ (Depart Delay) do AI chặn đường
        pending_vehicles = len(traci.simulation.getPendingVehicles())
        total_queue += pending_vehicles

        # --- Normalize theo Global Normalization (Khong cap min=1.0 cho reward de phat gridlock) ---
        queue_norm_total = total_queue / self.GLOBAL_MAX_QUEUE
        wait_norm_total  = total_wait  / self.GLOBAL_MAX_WAIT

        # --- Thu thập trạng thái mới và tính reward từ giá trị đã normalize ---
        next_state = self._get_state()
        reward = calculate_reward(
            queue_norm=queue_norm_total,
            wait_norm=wait_norm_total,
            last_queue_norm=self.last_queue_norm,
            alpha=0.5,
            is_switched=is_switched
        )
        self.last_queue_norm = queue_norm_total

        num_lanes = len(self.in_lanes)
        avg_wait = total_wait / max(num_lanes, 1)

        self.last_info = {
            'avg_waiting_time': avg_wait,
            'total_queue': total_queue,
            'total_wait': total_wait,
            'current_phase': self.current_phase,
            'scenario': self.scenario,
            'step_arrived': arrived_vehicles,
        }

        done = self.step_cnt >= self.max_steps

        return next_state, float(reward), done

    def _get_state(self) -> np.ndarray:
        """
        Trích xuất trạng thái từ SUMO qua TraCI.

        Tổng hợp (sum) queue và waiting time theo edge, normalize về [0, 1].
        Thêm one-hot encoding cho current_phase.
        Giữ state_dim = 10.

        Returns:
            state_vector (np.ndarray): Mảng 1D gồm 10 phần tử
        """
        queue_per_edge = []
        wait_per_edge = []

        for edge in self.in_edges:
            edge_queue = 0.0
            edge_wait = 0.0
            for lane_idx in range(self.num_lanes):
                lane_id = f"{edge}_{lane_idx}"
                # Số xe đang dừng (tốc độ < 0.1 m/s)
                edge_queue += traci.lane.getLastStepHaltingNumber(lane_id)
                # Tổng thời gian chờ của các xe trên làn (giây)
                edge_wait += traci.lane.getWaitingTime(lane_id)
            queue_per_edge.append(edge_queue)
            wait_per_edge.append(edge_wait)

        # Global Normalization — nhất quán mọi kịch bản
        # 30 xe luôn = 30/(150/4) = 0.8 bất kể kịch bản nào
        MAX_QUEUE_PER_EDGE = self.GLOBAL_MAX_QUEUE / len(self.in_edges)  # 150/4 = 37.5
        MAX_WAIT_PER_EDGE  = self.GLOBAL_MAX_WAIT  / len(self.in_edges)  # 2000/4 = 500
        queue_norm = [min(q / MAX_QUEUE_PER_EDGE, 1.0) for q in queue_per_edge]
        wait_norm  = [min(w / MAX_WAIT_PER_EDGE,  1.0) for w in wait_per_edge]

        # One-hot encoding cho pha (0: NS, 2: EW)
        phase_features = [1.0, 0.0] if self.current_phase == 0 else [0.0, 1.0]

        # Nối thành mảng 1D: 4 queue + 4 wait + 2 phase = 10 phần tử
        state_vector = np.array(queue_norm + wait_norm + phase_features, dtype=np.float32)
        return state_vector

    def close(self) -> None:
        """Ngắt kết nối TraCI an toàn."""
        try:
            if traci.isLoaded():
                fd_out = os.dup(1)
                fd_err = os.dup(2)
                devnull = os.open(os.devnull, os.O_WRONLY)
                os.dup2(devnull, 1)
                os.dup2(devnull, 2)
                try:
                    traci.close()
                finally:
                    os.dup2(fd_out, 1)
                    os.dup2(fd_err, 2)
                    os.close(devnull)
                    os.close(fd_out)
                    os.close(fd_err)
        except traci.exceptions.FatalTraCIError:
            pass
