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
    STATE_DIM, NUM_ACTIONS, MIN_GREEN_TIME,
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
        sumo_seed: int = None,
    ):
        """
        Khởi tạo môi trường.

        Tham số:
            scenario (str): 'low', 'med', hoặc 'high' — kịch bản lưu lượng.
            use_gui (bool): True để mở SUMO GUI, False chạy CLI (nhanh hơn).
            max_steps (int): Số bước tối đa cho mỗi episode.
            action_steps (int): Số bước SUMO chạy cho mỗi action.
            yellow_duration (int): Số bước SUMO chạy pha vàng khi chuyển phase.
            sumo_seed (int, optional): Nếu set → SUMO dùng '--seed N' (tái lập, cho eval).
                None → '--random true' (mỗi episode khác nhau, cho training).
        """
        self.use_gui = use_gui
        self.max_steps = max_steps
        self.action_steps = action_steps
        self.yellow_duration = yellow_duration
        self.sumo_seed = sumo_seed

        # Lấy đường dẫn config SUMO theo scenario
        if scenario not in SUMO_SCENARIO_CONFIGS:
            raise ValueError(
                f"Scenario '{scenario}' khong hop le. "
                f"Chon: {list(SUMO_SCENARIO_CONFIGS.keys())}"
            )
        self.scenario = scenario
        self.sumocfg = SUMO_SCENARIO_CONFIGS[scenario]

        # Lệnh khởi động SUMO
        self.sumo_cmd = self._build_sumo_cmd()

        # Hằng số từ SUMO network
        self.tls_id = TLS_ID
        self.in_lanes = IN_LANES       # 12 làn (4 edges × 3 lanes)
        self.in_edges = IN_EDGES       # 4 edges
        self.num_lanes = NUM_LANES_PER_EDGE  # 3 làn/edge

        # Trạng thái nội bộ
        self.step_cnt = 0
        self.current_phase = 0         # Pha hiện tại (0: NS_green, 2: EW_green)
        self.current_phase_duration = 0.0 # Thời gian duy trì pha hiện tại (giây)

        # Thông tin bổ sung cho Trainer (cập nhật mỗi step)
        self.last_info: Dict[str, Any] = {}
        self.last_queue_norm: float = 0.0  # Đã normalize (dùng trong reward)

        # State/Action dims
        self.state_dim = STATE_DIM     # 12: 4 queue + 4 wait + 2 phase + 1 duration + 1 max_wait
        self.action_dim = NUM_ACTIONS  # 2 (0=NS_green, 1=EW_green)

        # Global Normalization — dùng giới hạn vật lý thực tế của ngã tư
        # Đảm bảo MDP property: cùng state vật lý → cùng vector state
        # bất kể đang chạy kịch bản nào.
        self.GLOBAL_MAX_QUEUE = 150.0   # xe tổng 4 edges
        self.GLOBAL_MAX_WAIT  = 2000.0  # giây tổng 4 edges

    def _build_sumo_cmd(self) -> list:
        """Dựng lệnh khởi động SUMO. sumo_seed=None → --random true (training);
        sumo_seed=int → --seed N (eval tái lập)."""
        sumo_binary = "sumo-gui" if self.use_gui else "sumo"
        cmd = [
            sumo_binary,
            "-c", self.sumocfg,
            "--no-step-log", "true",
            "--no-warnings", "true",
            "--duration-log.disable", "true",
            "--log", "nul" if os.name == 'nt' else "/dev/null",  # Chặn hoàn toàn log của SUMO
            "--waiting-time-memory", "1000",
        ]
        if self.use_gui:
            cmd += ["--start", "--delay", "100"]
        if self.sumo_seed is not None:
            cmd += ["--seed", str(int(self.sumo_seed))]
        else:
            cmd += ["--random", "true"]  # mỗi episode sinh xe khác nhau
        return cmd

    def reset(self, scenario: str = None, sumo_seed: int = None) -> np.ndarray:
        """
        Khởi động lại SUMO, trả về trạng thái ban đầu.

        Tham số:
            scenario (str, optional): Nếu truyền vào, sẽ đổi sang kịch bản này.
                Dùng trong Curriculum Training: mỗi episode gọi reset(scenario=chosen)

        Returns:
            state (np.ndarray): Vector trạng thái ban đầu (12 phần tử).
        """
        # Cập nhật kịch bản nếu được yêu cầu
        if scenario is not None and scenario in SUMO_SCENARIO_CONFIGS:
            self.scenario = scenario
            self.sumocfg = SUMO_SCENARIO_CONFIGS[scenario]
        # Eval tái lập: nếu truyền sumo_seed thì cố định seed cho episode này
        if sumo_seed is not None:
            self.sumo_seed = sumo_seed
        # Luôn dựng lại lệnh để áp scenario/seed hiện tại (DRY qua _build_sumo_cmd)
        self.sumo_cmd = self._build_sumo_cmd()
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
        self.current_phase_duration = 0.0

        # Ép đèn giao thông tuân theo pha ban đầu (NS_green)
        traci.trafficlight.setPhase(self.tls_id, self.current_phase)

        self.last_info = {
            'avg_waiting_time': 0.0,
            'total_queue': 0.0,
            'total_wait': 0.0,
            'current_phase': self.current_phase,
        }
        self.last_queue_norm = 0.0  # Reset giá trị normalize của queue

        state, _, _, _ = self._get_state()
        return state

    def step(self, action: int) -> Tuple[np.ndarray, float, bool]:
        """
        Thực thi hành động và chạy nhiều bước mô phỏng.

        Logic chuyển pha:
          - Nếu action khác pha hiện tại → chạy pha vàng trước, rồi chuyển pha.
          - Nếu action = pha hiện tại → giữ nguyên, chạy tiếp.

        Tham số:
            action (int): 0 = NS_green, 1 = EW_green.

        Returns:
            next_state (np.ndarray): Trạng thái mới (12 phần tử).
            reward (float): Phần thưởng.
            done (bool): True nếu simulation kết thúc.
        """
        target_phase = 0 if action == 0 else 2

        # --- Xử lý chuyển pha (thêm pha vàng nếu cần) ---
        is_switched = (target_phase != self.current_phase)

        if is_switched:
            self.current_phase_duration = 0.0 # Reset bộ đếm thời gian pha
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
            
        # LUÔN cộng dồn thời gian cho pha hiện tại cho dù vừa mới chuyển (Phần 2)
        self.current_phase_duration += self.action_steps

        # --- Chạy action_steps bước mô phỏng với pha hiện tại ---
        arrived_vehicles = 0
        for _ in range(self.action_steps):
            if self.step_cnt >= self.max_steps:
                break
            traci.simulationStep()
            arrived_vehicles += traci.simulation.getArrivedNumber()
            self.step_cnt += 1

        # GỌI HÀM LẤY STATE VÀ METRIC CÙNG LÚC (Tiết kiệm 50% thời gian chạy)
        next_state, total_queue, total_wait, max_wait = self._get_state()

        # --- Normalize theo Global Normalization (Khong cap min=1.0 cho reward de phat gridlock) ---
        queue_norm_total = total_queue / self.GLOBAL_MAX_QUEUE
        wait_norm_total  = total_wait  / self.GLOBAL_MAX_WAIT

        # --- Tính reward từ giá trị đã normalize (v3: lean, bounded) ---
        # Min-green enforce bằng action masking; W_SWITCH (mặc định 0) phạt lost-time khi đổi pha.
        reward = calculate_reward(
            queue_norm=queue_norm_total,
            wait_norm=wait_norm_total,
            last_queue_norm=self.last_queue_norm,
            max_wait_time=max_wait,
            is_switched=is_switched,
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
            # --- Diagnostic (Phase 0): lost-time / switch / backlog ---
            'is_switched': is_switched,
            'phase_duration': self.current_phase_duration,
            'yellow_time': self.yellow_duration if is_switched else 0,
            'pending': len(traci.simulation.getPendingVehicles()),
        }

        done = self.step_cnt >= self.max_steps

        return next_state, float(reward), done

    def get_action_mask(self) -> np.ndarray:
        """
        Trả về mask các action HỢP LỆ tại trạng thái hiện tại (enforce Min-Green).

        Nếu pha hiện tại chưa duy trì đủ MIN_GREEN_TIME giây → chỉ cho phép GIỮ
        pha hiện tại (mask hết các action chuyển pha). Khi đã đủ → cho phép cả 2.

        Quy ước action: 0 = NS_green (phase 0), 1 = EW_green (phase 2).

        Returns:
            mask (np.ndarray[bool]) shape (action_dim,): True = action được phép.
        """
        mask = np.ones(self.action_dim, dtype=bool)
        if self.current_phase_duration < MIN_GREEN_TIME:
            current_action = 0 if self.current_phase == 0 else 1
            mask[:] = False
            mask[current_action] = True
        return mask

    def _get_state(self) -> Tuple[np.ndarray, float, float, float]:
        """
        Trích xuất trạng thái từ SUMO qua TraCI. (Tối ưu hóa giảm tải TCP)

        Returns:
            state_vector (np.ndarray): Mảng 1D gồm 12 phần tử
            total_queue (float): Tổng xe kẹt (tính cả pending)
            total_wait (float): Tổng thời gian chờ
            max_wait_time (float): Thời gian chờ lớn nhất
        """
        queue_per_edge = []
        wait_per_edge = []
        max_wait_time = 0.0
        total_wait = 0.0

        # Khắc phục POMDP: chia đều pending_vehicles cho các edge
        pending_vehicles = len(traci.simulation.getPendingVehicles())
        pending_per_edge = pending_vehicles / max(len(self.in_edges), 1)
        total_queue = float(pending_vehicles)

        for edge in self.in_edges:
            edge_queue = pending_per_edge
            edge_wait = 0.0
            for lane_idx in range(self.num_lanes):
                lane_id = f"{edge}_{lane_idx}"
                
                # Truy vấn TraCI ĐÚNG 1 LẦN tại đây
                halting = traci.lane.getLastStepHaltingNumber(lane_id)
                waiting = traci.lane.getWaitingTime(lane_id)
                
                edge_queue += halting
                edge_wait += waiting
                total_queue += halting
                total_wait += waiting
                
                # Tối ưu TCP: thay vì hỏi wait time TẤT CẢ xe (scale xấu khi kẹt),
                # chỉ hỏi xe đầu hàng (sát vạch dừng) làm XẤP XỈ cho max_wait_time.
                # LƯU Ý: đây là xấp xỉ, KHÔNG phải đẳng thức. getWaitingTime() reset
                # về 0 mỗi khi xe nhúc nhích, nên khi lane đang xả đèn xanh, xe đầu
                # hàng (đã lăn bánh) có wait≈0 còn xe đuôi (còn đứng) mới là max thật.
                # => front_car_wait <= max(all_wait): under-estimate có hệ thống, lớn
                # nhất đúng lúc kẹt nặng. Thực tế ít ảnh hưởng vì cap bão hòa ở
                # state (/100) và reward (FAIR_NORM=200) thường nuốt phần lệch này.
                veh_ids = traci.lane.getLastStepVehicleIDs(lane_id)
                if veh_ids:
                    # So vị trí 2 đầu mảng để chọn đúng xe đầu hàng (position lớn hơn
                    # = gần tâm ngã tư hơn), an toàn bất kể SUMO sort xuôi hay ngược.
                    if len(veh_ids) > 1:
                        pos_0 = traci.vehicle.getLanePosition(veh_ids[0])
                        pos_last = traci.vehicle.getLanePosition(veh_ids[-1])
                        front_car = veh_ids[-1] if pos_last > pos_0 else veh_ids[0]
                    else:
                        front_car = veh_ids[0]
                        
                    max_wait_time = max(max_wait_time, traci.vehicle.getWaitingTime(front_car))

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
        
        # Bổ sung 2 tham số bị thiếu (POMDP fix)
        duration_norm = min(self.current_phase_duration / 60.0, 1.0)
        max_wait_norm = min(max_wait_time / 100.0, 1.0)

        # Nối thành mảng 1D: 4 queue + 4 wait + 2 phase + 1 duration + 1 max_wait = 12 phần tử
        state_vector = np.array(queue_norm + wait_norm + phase_features + [duration_norm, max_wait_norm], dtype=np.float32)
        return state_vector, total_queue, total_wait, max_wait_time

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
