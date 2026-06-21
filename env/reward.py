"""
reward.py — Tính toán hàm Reward cho môi trường giao thông (v3 — Lean & Bounded).

Thiết kế lại (v3):
    Đầu vào là các giá trị ĐÃ được Global Normalize. Hàm gọn lại còn 3 nhóm
    penalty độc lập + 1 shaping đúng lý thuyết, TẤT CẢ đều chặn biên xác định.

    reward = base + shaping
        base    = -(congestion + fairness + emergency)
        shaping = W_SHAPE * (last_queue_norm - GAMMA * queue_norm)   # potential-based

    Trong đó (queue_norm, wait_norm được CAP ≤ 1.0 ngay tại đây):
        congestion = W_QUEUE*queue_norm + W_QUEUE_SQ*queue_norm^2 + W_WAIT*wait_norm
        fairness   = W_FAIR  * min(max_wait/FAIR_NORM, 1)^2
        emergency  = W_EMERG * min(emergency_wait/EMERG_NORM, 1)

    Khác biệt so với v2:
        - Bỏ bonus shaping bị clip (sai lý thuyết, hack được) → thay bằng
          potential-based shaping ĐÚNG: F = γ·Φ(s') − Φ(s), Φ(s) = −queue_norm.
          Không clip ⇒ policy-invariant (Ng et al. 1999), telescoping đúng.
        - Cap mọi penalty ⇒ biên reward xác định ≈ [-5.5, +0.5] (cấu hình mặc định).
        - Bỏ switch_penalty: min-green nay enforce bằng ACTION MASKING trong agent.
        - Trọng số tập trung tại REWARD_CONFIG (config.py).

Owner: Member 3
"""

# --- Imports ---
import os
import sys

# Cho phép import config từ thư mục root khi gọi trực tiếp module này
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import REWARD_CONFIG


def calculate_reward(
    queue_norm: float,
    wait_norm: float,
    last_queue_norm: float,
    max_wait_time: float,
    emergency_wait: float = 0.0,
) -> float:
    """
    Tính reward cho DQN điều khiển giao thông (lean, bounded).

    Tham số:
        queue_norm:      Tổng queue đã normalize (sẽ được cap ≤ 1.0 tại đây).
        wait_norm:       Tổng waiting time đã normalize (sẽ được cap ≤ 1.0).
        last_queue_norm: queue_norm của step trước (dùng cho potential shaping).
        max_wait_time:   Thời gian chờ lớn nhất của 1 phương tiện bất kỳ (giây).
        emergency_wait:  Tổng thời gian chờ của CÁC XE ƯU TIÊN (giây).

    Returns:
        reward (float) — biên xác định ≈ [-5.5, +0.5] với REWARD_CONFIG mặc định.
    """
    W_QUEUE    = REWARD_CONFIG["W_QUEUE"]
    W_QUEUE_SQ = REWARD_CONFIG["W_QUEUE_SQ"]
    W_WAIT     = REWARD_CONFIG["W_WAIT"]
    W_FAIR     = REWARD_CONFIG["W_FAIR"]
    W_EMERG    = REWARD_CONFIG["W_EMERG"]
    W_SHAPE    = REWARD_CONFIG["W_SHAPE"]
    GAMMA      = REWARD_CONFIG["GAMMA"]
    FAIR_NORM  = REWARD_CONFIG["FAIR_NORM"]
    EMERG_NORM = REWARD_CONFIG["EMERG_NORM"]

    # --- Cap đầu vào để đảm bảo biên xác định (phòng env truyền > 1.0) ---
    queue_norm = min(queue_norm, 1.0)
    wait_norm  = min(wait_norm,  1.0)

    # 1. Congestion — queue chủ đạo + mild quadratic (gridlock-fear), bounded vì đã cap
    congestion = W_QUEUE * queue_norm + W_QUEUE_SQ * (queue_norm ** 2) + W_WAIT * wait_norm

    # 2. Fairness — phạt xe chờ lâu nhất (tail/starvation)
    max_wait_norm = min(max_wait_time / FAIR_NORM, 1.0)
    fairness = W_FAIR * (max_wait_norm ** 2)

    # 3. Emergency — phạt xe ưu tiên, đã chặn biên
    emergency = W_EMERG * min(emergency_wait / EMERG_NORM, 1.0)

    base = -(congestion + fairness + emergency)

    # 4. Potential-based shaping ĐÚNG (Ng et al. 1999): Φ(s) = −queue_norm
    #    F = γ·Φ(s') − Φ(s) = last_queue_norm − γ·queue_norm  (KHÔNG clip, policy-invariant)
    shaping = W_SHAPE * (last_queue_norm - GAMMA * queue_norm)

    return base + shaping


# --- Main: kiểm tra nhanh biên reward (không cần SUMO) ---
if __name__ == "__main__":
    print("queue  reward")
    last = 0.0
    for i in range(16):
        q = i / 10.0  # 0.0 → 1.5 (vượt 1.0 để test cap)
        r = calculate_reward(
            queue_norm=q, wait_norm=q, last_queue_norm=last,
            max_wait_time=q * 200.0, emergency_wait=q * 100.0,
        )
        print(f"{q:5.2f}  {r:7.3f}")
        last = min(q, 1.0)
