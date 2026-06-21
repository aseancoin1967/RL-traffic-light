"""
reward.py — Tính toán hàm Reward cho môi trường giao thông.

Công thức reward (cập nhật v2 — Multi-Scenario Curriculum):
    Đầu vào là giá trị ĐÃ được Global Normalize về [0, 1].
    Reward = -(queue_norm + alpha * wait_norm) + bonus_queue_reduction

    Ưu điểm:
        - Biên độ reward ổn định trong [-2, +1] bất kể kịch bản nào.
        - Tránh gradient instability khi huấn luyện đa kịch bản.

Owner: Member 3
"""


def calculate_reward(
    queue_norm: float,
    wait_norm: float,
    last_queue_norm: float,
    max_wait_time: float,
    current_phase_duration: float,
    is_switched: bool = False
) -> float:
    """
    Tính toán hàm Reward cải tiến cho mạng DQN điều khiển giao thông.
    Được thiết kế chống nhiễu Gradient, Gridlock và Reward Hacking.

    Tham số:
        queue_norm: Tổng queue đã normalize [0, 1].
        wait_norm: Tổng waiting time đã normalize [0, 1].
        last_queue_norm: Tổng queue normalize ở step trước.
        max_wait_time: Thời gian chờ lớn nhất của 1 phương tiện bất kỳ (giây).
        current_phase_duration: Thời gian pha xanh hiện tại đã duy trì (giây).
        is_switched: Cờ báo hiệu AI vừa ra quyết định chuyển pha.
    """
    # 1. Phạt phi tuyến tính Hàng đợi (Non-linear Queue Penalty)
    # Tăng tuyến tính lúc đầu, bùng nổ khi queue_norm -> 1 để ép AI sợ Gridlock.
    queue_penalty = queue_norm + 2.0 * (queue_norm ** 2)
    
    wait_penalty = 0.5 * wait_norm

    # 2. Phạt Fairness dựa trên xe chờ lâu nhất (Max Wait Penalty)
    # Ngưỡng chịu đựng tối đa: 100 giây.
    max_wait_norm = min(max_wait_time / 100.0, 1.0)
    fairness_penalty = max_wait_norm ** 2

    # Tổng hợp các hình phạt trạng thái cơ bản
    base = -(queue_penalty + wait_penalty + fairness_penalty)

    # 3. Thưởng giảm hàng đợi vượt nhiễu Gradient (Scaled Bonus)
    # Khuyếch đại lên 10 lần để tín hiệu vượt ngưỡng nhiễu của Neural Net.
    scale_factor = 10.0
    bonus = (last_queue_norm - queue_norm) * scale_factor
    # Giới hạn an toàn tránh phần thưởng quá đột biến
    bonus = max(min(bonus, 1.0), -1.0)

    # 4. Phạt động chuyển pha (Minimum Green Time = 20s)
    switch_penalty = 0.0
    if is_switched:
        if current_phase_duration < 20.0:
            switch_penalty = -1.0 # Phạt nặng nếu chuyển pha quá sớm (flickering)

    return base + bonus + switch_penalty