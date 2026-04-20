import os
import sys
import numpy as np

# Thêm SUMO_HOME vào path để import traci
if 'SUMO_HOME' in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
    if tools not in sys.path:
        sys.path.append(tools)
else:
    sys.exit("⚠️ Cảnh báo: Vui lòng cấu hình biến môi trường 'SUMO_HOME'.")

import traci

# Đảm bảo có thể import class từ thư mục root
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from env.reward import calculate_reward


class TrafficEnv:
    """
    Wrapper Gym-like cho môi trường giao thông SUMO giao tiếp qua TraCI.
    """
    def __init__(self, config, use_gui=False):
        self.config = config
        self.use_gui = use_gui
        self.max_steps = config['max_steps']
        
        sumo_binary = "sumo-gui" if self.use_gui else "sumo"
        sumo_cfg = config['gui_cfg'] if self.use_gui else config['cli_cfg']
        
        self.sumo_cmd = [sumo_binary, "-c", sumo_cfg]
        
        self.tls_id = 'J_center'
        self.in_edges = ['north_in', 'south_in', 'east_in', 'west_in']
        self.num_lanes = 3
        
        self.step_cnt = 0
        
        # Các state phase theo file additional.add.xml (J_center)
        self.phases = [
            'gGGGggrrrrgGGGggrrrr', # 0: Bắc-Nam Xanh
            'grrrrgGGGggrrrrgGGGg', # 1: Đông-Tây Xanh
        ]
        self.yellow_phases = [
            'gyyyygrrrrgyyyygrrrr', # Bắc-Nam Vàng
            'grrrrgyyyygrrrrgyyyy', # Đông-Tây Vàng
        ]
        self.current_phase_idx = 0
        
    def reset(self):
        """Khởi động lại SUMO, trả về state ban đầu."""
        if traci.isLoaded():
            traci.close()
            
        traci.start(self.sumo_cmd)
        self.step_cnt = 0
        self.current_phase_idx = 0
        
        # Ép đèn giao thông tuân theo điều khiển từ script thay vì tự chạy
        traci.trafficlight.setRedYellowGreenState(self.tls_id, self.phases[self.current_phase_idx])
        
        return self._get_state()

    def step(self, action):
        """
        Thực thi hành động chuyển làn và chạy qua N bước mô phỏng.
        
        Tham số:
        - action (int): 0 (Phê chuẩn Bắc-Nam) hoặc 1 (Phê chuẩn Đông-Tây).
        """
        # Trạng thái chuyển giao nếu tác tử muốn chuyển pha đèn
        if action != self.current_phase_idx:
            # Chạy pha đèn VÀNG
            traci.trafficlight.setRedYellowGreenState(self.tls_id, self.yellow_phases[self.current_phase_idx])
            for _ in range(self.config.get('yellow_duration', 3)):
                traci.simulationStep()
                self.step_cnt += 1
            
            # Lưu lại pha hiện tại
            self.current_phase_idx = action
            
            # Cập nhật thành XANH cho pha mới
            traci.trafficlight.setRedYellowGreenState(self.tls_id, self.phases[self.current_phase_idx])
            
        # Chạy pha đèn XANH trong N bước mô phỏng (green_duration)
        for _ in range(self.config.get('green_duration', 10)):
            traci.simulationStep()
            self.step_cnt += 1
            
        # Thu thập kết quả
        next_state = self._get_state()
        reward = calculate_reward(self.in_edges, self.num_lanes, alpha=0.5)
        done = self.step_cnt >= self.max_steps
        info = {}
        
        return next_state, reward, done, info

    def _get_state(self):
        """Lấy thông tin state: số lượng xe đang chờ, thời gian chờ."""
        queue_lengths = []
        waiting_times = []
        
        for edge_id in self.in_edges:
            for lane_index in range(self.num_lanes):
                lane_id = f"{edge_id}_{lane_index}"
                queue_lengths.append(traci.lane.getLastStepHaltingNumber(lane_id))
                waiting_times.append(traci.lane.getWaitingTime(lane_id))
                
        # Nối thành mảng 1D (24 phần tử do 12 lane * 2 metric)
        state_vector = np.array(queue_lengths + waiting_times, dtype=np.float32)
        return state_vector

    def close(self):
        """Ngắt kết nối TraCI."""
        if traci.isLoaded():
            traci.close()
