"""
reward.py — Tính toán hàm Reward cho môi trường giao thông.

Công thức reward (từ member3.md):
    Reward = -(sum(QueueLength) + alpha * sum(WaitingTime))

Owner: Member 3
"""

def calculate_reward(current_queue: float, current_wait: float, last_queue: float, alpha: float = 0.5) -> float:
    """
    Tính toán hàm Reward dựa trên queue length và waiting time.
    Đã scale để tránh Q-value bùng nổ, và thêm bonus khi giảm queue.

    Tham số:
        current_queue (float): Tổng queue hiện tại.
        current_wait (float): Tổng thời gian chờ hiện tại.
        last_queue (float): Tổng queue ở step trước (để tính difference).
        alpha (float): Trọng số phạt cho thời gian chờ.

    Returns:
        reward (float): Giá trị reward.
    """
    # Scale variables: chia queue cho 10, wait cho 100
    scaled_queue = current_queue / 10.0
    scaled_wait = current_wait / 100.0

    # Base reward (âm)
    base_reward = -(scaled_queue + alpha * scaled_wait)

    # Bonus khi giảm queue (reward dương), penalty khi tăng queue (reward âm)
    queue_diff = last_queue - current_queue
    bonus = queue_diff * 0.5

    reward = base_reward + bonus
    return reward