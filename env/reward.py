import traci

def calculate_reward(in_edges, num_lanes=3, alpha=0.5):
    """
    Tính toán hàm Reward dựa trên công thức từ doc mem3.md:
    Reward = -(sum(QueueLength) + alpha * sum(WaitingTime))
    
    Tham số:
    - in_edges (list): Danh sách các ID của đường đầu vào ngã tư.
    - num_lanes (int): Số làn xe của mỗi đường.
    - alpha (float): Trọng số phạt cho thời gian chờ.
    """
    total_queue = 0
    total_wait = 0
    
    for edge_id in in_edges:
        for lane_index in range(num_lanes):
            lane_id = f"{edge_id}_{lane_index}"
            
            # getLastStepHaltingNumber đếm số xe đang dừng (< 0.1m/s)
            total_queue += traci.lane.getLastStepHaltingNumber(lane_id)
            
            # getWaitingTime trả về tổng thời gian dừng của các xe trên làn (giây)
            total_wait += traci.lane.getWaitingTime(lane_id)
            
    # Phần thưởng càng âm tức là ùn tắc càng nhiều
    reward = -(total_queue + alpha * total_wait)
    
    return reward
