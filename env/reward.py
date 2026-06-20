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
    alpha: float = 0.5,
    is_switched: bool = False
) -> float:
    """
    Tính toán hàm Reward từ các giá trị đã được Global Normalize.

    Tham số:
        queue_norm (float): Tổng queue đã normalize về [0, 1].
        wait_norm (float): Tổng waiting time đã normalize về [0, 1].
        last_queue_norm (float): Tổng queue normalize ở step trước.
        alpha (float): Trọng số phạt cho thời gian chờ (mặc định 0.5).

    Returns:
        reward (float): Giá trị reward trong khoảng xấp xỉ [-2, +1].

    Phân tích biên độ:
        base  ∈ [-1.5, 0]    (khi queue_norm=1, wait_norm=1 → base=-1.5)
        bonus ∈ [-0.5, +0.5] (khi queue thay đổi ±1.0)
        → reward ∈ [-2.0, +0.5] trong thực tế
    """
    # Phạt dựa trên tắc nghẽn hiện tại (âm)
    base = -(queue_norm + alpha * wait_norm)

    # Thưởng/phạt dựa trên xu hướng thay đổi hàng đợi
    # Dương khi queue giảm (tốt), âm khi queue tăng (xấu)
    bonus = (last_queue_norm - queue_norm) * 0.5

    # Phạt trực tiếp nếu AI lạm dụng việc đảo pha liên tục (tránh kẹt ngoài rìa bản đồ)
    if is_switched:
        bonus -= 0.5

    return base + bonus