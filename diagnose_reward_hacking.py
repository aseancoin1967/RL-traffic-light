"""
diagnose_reward_hacking.py — Script chẩn đoán hành vi "reward hacking" của AI Agent.

Phiên bản v3: Cập nhật cho code mới (STATE_DIM=14, reward API v3 — lean/bounded,
min-green enforce bằng action masking thay vì switch_penalty).

Chạy AI Agent và Baseline qua SUMO (headless), thu thập dữ liệu chi tiết
từng bước, rồi phân tích các pattern đáng ngờ:

  1. Tần suất đổi đèn (switching rate)
  2. Đổi đèn khi không cần thiết (queue = 0 cả hai hướng)
  3. Pattern dao động (oscillation) — đổi đèn liên tục A→B→A→B
  4. Phân tích reward breakdown (base vs potential shaping)
  5. Thời gian lãng phí do pha vàng
  6. Minimum green time compliance

Cách chạy:
    .venv\\Scripts\\python.exe diagnose_reward_hacking.py
"""

import os
import sys
import numpy as np
from collections import Counter
from typing import List, Dict

# Đảm bảo in UTF-8 trên Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

# Thêm SUMO_HOME
if 'SUMO_HOME' in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
    if tools not in sys.path:
        sys.path.append(tools)

import traci
from config import (
    MODEL_SAVE_DIR, STATE_DIM, NUM_ACTIONS, USE_DUELING,
    DEFAULT_SCENARIO, IN_EDGES, REWARD_CONFIG, MIN_GREEN_TIME,
)
from env.traffic_env import TrafficEnv
from agent.dqn_agent import DQNAgent


# ═══════════════════════════════════════════════════════════════
#  Cấu hình
# ═══════════════════════════════════════════════════════════════
YELLOW_DURATION = 3   # Khớp với traffic_env.py
ACTION_STEPS = 10     # Khớp với traffic_env.py
GLOBAL_MAX_QUEUE = 150.0  # Khớp với traffic_env.py mới
GLOBAL_MAX_WAIT = 2000.0


# ═══════════════════════════════════════════════════════════════
#  Thu thập dữ liệu chi tiết từng step
# ═══════════════════════════════════════════════════════════════

def collect_detailed_run(env: TrafficEnv, agent, label: str, is_baseline: bool = False) -> Dict:
    """
    Chạy 1 episode, thu thập chi tiết từng bước ra dict.
    """
    state = env.reset()

    data = {
        "actions": [],
        "phase_before": [],
        "phase_after": [],
        "switched": [],
        "q_ns": [],
        "q_ew": [],
        "total_queue": [],
        "total_wait": [],
        "reward": [],
        "base_reward": [],
        "shaping": [],
        "switch_penalty": [],   # v3: luôn 0 (min-green nay enforce bằng action masking)
        "switch_when_no_traffic": [],
        "phase_duration_at_switch": [],  # Thời gian pha khi đổi (kiểm tra min green)
        "max_wait_time": [],
    }

    step_count = 0

    while True:
        # Đọc queue TRƯỚC khi agent quyết định
        q_ns = sum(traci.edge.getLastStepHaltingNumber(e) for e in ["north_in", "south_in"])
        q_ew = sum(traci.edge.getLastStepHaltingNumber(e) for e in ["east_in", "west_in"])

        phase_before = env.current_phase
        phase_duration_before = env.current_phase_duration

        # Agent/Baseline chọn action — AI bị enforce Min-Green qua action mask
        if not is_baseline and hasattr(env, "get_action_mask"):
            action = agent.select_action(state, evaluate=True, action_mask=env.get_action_mask())
        else:
            action = agent.select_action(state, evaluate=True)

        # Lưu last_queue_norm TRƯỚC step
        last_queue_norm = env.last_queue_norm

        # Thực thi
        next_state, reward, done = env.step(action)
        info = env.last_info

        phase_after = env.current_phase
        did_switch = (phase_before != phase_after)

        # Tính lại reward breakdown thủ công (matching reward.py v3 — lean, bounded)
        total_queue = info.get("total_queue", 0.0)
        total_wait = info.get("total_wait", 0.0)

        queue_norm = min(total_queue / GLOBAL_MAX_QUEUE, 1.0)
        wait_norm = min(total_wait / GLOBAL_MAX_WAIT, 1.0)

        # Lấy max_wait_time từ state vector (index 11 = max_wait_norm, scale /100)
        max_wait_norm_from_state = next_state[11] if len(next_state) > 11 else 0.0
        max_wait_time = max_wait_norm_from_state * 100.0  # Ước lượng

        # Tái tạo reward components (v3): base = -(congestion + fairness + emergency)
        congestion = (
            REWARD_CONFIG["W_QUEUE"] * queue_norm
            + REWARD_CONFIG["W_QUEUE_SQ"] * (queue_norm ** 2)
            + REWARD_CONFIG["W_WAIT"] * wait_norm
        )
        fairness = REWARD_CONFIG["W_FAIR"] * (min(max_wait_time / REWARD_CONFIG["FAIR_NORM"], 1.0) ** 2)
        # emergency_wait không suy ra được từ state → ước lượng 0 trong diagnostic
        base_reward = -(congestion + fairness)

        # Potential-based shaping (KHÔNG clip): last_queue_norm − GAMMA*queue_norm
        shaping = REWARD_CONFIG["W_SHAPE"] * (last_queue_norm - REWARD_CONFIG["GAMMA"] * queue_norm)

        switch_penalty = 0.0  # v3: bỏ switch_penalty (min-green → action masking)

        # Đổi đèn khi không có xe nào
        switch_when_empty = did_switch and (q_ns == 0 and q_ew == 0)

        # Ghi lại
        data["actions"].append(action)
        data["phase_before"].append(phase_before)
        data["phase_after"].append(phase_after)
        data["switched"].append(did_switch)
        data["q_ns"].append(q_ns)
        data["q_ew"].append(q_ew)
        data["total_queue"].append(total_queue)
        data["total_wait"].append(total_wait)
        data["reward"].append(reward)
        data["base_reward"].append(base_reward)
        data["shaping"].append(shaping)
        data["switch_penalty"].append(switch_penalty)
        data["switch_when_no_traffic"].append(switch_when_empty)
        data["phase_duration_at_switch"].append(phase_duration_before if did_switch else None)
        data["max_wait_time"].append(max_wait_time)

        state = next_state
        step_count += 1

        if done:
            break

    return data


# ═══════════════════════════════════════════════════════════════
#  FixedTimeBaseline
# ═══════════════════════════════════════════════════════════════

class FixedTimeBaseline:
    """Baseline đèn cố định 30s mỗi pha."""
    def __init__(self, green_time=30, action_steps=ACTION_STEPS):
        self.green_time = green_time
        self.action_steps = max(action_steps, 1)
        self._decision_count = 0

    def select_action(self, state, evaluate=True):
        decisions_per_phase = max(1, round(self.green_time / self.action_steps))
        phase = (self._decision_count // decisions_per_phase) % 2
        self._decision_count += 1
        return phase

    def reset(self):
        self._decision_count = 0


# ═══════════════════════════════════════════════════════════════
#  Phân tích và in báo cáo
# ═══════════════════════════════════════════════════════════════

def detect_oscillation_streaks(switches: List[bool]) -> Dict:
    """Phát hiện chuỗi đổi đèn liên tiếp."""
    streaks = []
    current_streak = 0
    for s in switches:
        if s:
            current_streak += 1
        else:
            if current_streak > 0:
                streaks.append(current_streak)
            current_streak = 0
    if current_streak > 0:
        streaks.append(current_streak)

    return {
        "num_streaks": len(streaks),
        "max_streak": max(streaks) if streaks else 0,
        "avg_streak": np.mean(streaks) if streaks else 0,
        "streaks_over_5": sum(1 for s in streaks if s >= 5),
        "streaks_over_10": sum(1 for s in streaks if s >= 10),
    }


def analyze_and_report(ai_data: Dict, baseline_data: Dict):
    """In báo cáo chẩn đoán chi tiết."""

    total_steps_ai = len(ai_data["actions"])
    total_steps_bl = len(baseline_data["actions"])

    # --- Thống kê cơ bản ---
    ai_switches = sum(ai_data["switched"])
    bl_switches = sum(baseline_data["switched"])
    ai_switch_rate = ai_switches / total_steps_ai * 100
    bl_switch_rate = bl_switches / total_steps_bl * 100

    ai_reward_total = sum(ai_data["reward"])
    bl_reward_total = sum(baseline_data["reward"])

    ai_base_total = sum(ai_data["base_reward"])
    ai_bonus_total = sum(ai_data["shaping"])
    ai_penalty_total = sum(ai_data["switch_penalty"])
    bl_base_total = sum(baseline_data["base_reward"])
    bl_bonus_total = sum(baseline_data["shaping"])
    bl_penalty_total = sum(baseline_data["switch_penalty"])

    ai_empty_switches = sum(ai_data["switch_when_no_traffic"])
    bl_empty_switches = sum(baseline_data["switch_when_no_traffic"])

    ai_avg_queue = np.mean(ai_data["total_queue"])
    bl_avg_queue = np.mean(baseline_data["total_queue"])
    ai_avg_wait = np.mean(ai_data["total_wait"])
    bl_avg_wait = np.mean(baseline_data["total_wait"])

    # Phát hiện oscillation
    ai_osc = detect_oscillation_streaks(ai_data["switched"])
    bl_osc = detect_oscillation_streaks(baseline_data["switched"])

    # Action distribution
    ai_action_dist = Counter(ai_data["actions"])
    bl_action_dist = Counter(baseline_data["actions"])

    # Thời gian lãng phí pha vàng
    ai_yellow_time = ai_switches * YELLOW_DURATION
    bl_yellow_time = bl_switches * YELLOW_DURATION

    # Min green time violations
    ai_min_green_violations = sum(
        1 for d in ai_data["phase_duration_at_switch"]
        if d is not None and d < 20.0
    )
    bl_min_green_violations = sum(
        1 for d in baseline_data["phase_duration_at_switch"]
        if d is not None and d < 20.0
    )

    # Phase durations khi switch
    ai_switch_durations = [d for d in ai_data["phase_duration_at_switch"] if d is not None]
    bl_switch_durations = [d for d in baseline_data["phase_duration_at_switch"] if d is not None]

    W = 65

    print("\n" + "═" * W)
    print("  🔍 BÁO CÁO CHẨN ĐOÁN REWARD HACKING (v3)")
    print("═" * W)

    # --- 1. TỔNG QUAN ---
    print(f"\n{'─' * W}")
    print(f"  📊 1. TỔNG QUAN HIỆU NĂNG")
    print(f"{'─' * W}")
    print(f"  {'Metric':<35} {'AI':>12} {'Baseline':>12}")
    print(f"  {'─' * 59}")
    print(f"  {'Tổng steps':<35} {total_steps_ai:>12} {total_steps_bl:>12}")
    print(f"  {'Tổng Reward':<35} {ai_reward_total:>12.2f} {bl_reward_total:>12.2f}")
    print(f"  {'Avg Queue (xe)':<35} {ai_avg_queue:>12.2f} {bl_avg_queue:>12.2f}")
    print(f"  {'Avg Wait (giây)':<35} {ai_avg_wait:>12.2f} {bl_avg_wait:>12.2f}")
    print(f"  {'Max Wait Time (giây, max)':<35} {max(ai_data['max_wait_time']):>12.1f} {max(baseline_data['max_wait_time']):>12.1f}")

    ai_better = ai_reward_total > bl_reward_total
    print(f"\n  → AI {'TỐT hơn' if ai_better else 'TỆ hơn'} Baseline "
          f"({abs(ai_reward_total - bl_reward_total):.2f} điểm)")

    # --- 2. PHÂN TÍCH SWITCHING ---
    print(f"\n{'─' * W}")
    print(f"  🔄 2. PHÂN TÍCH TẦN SUẤT ĐỔI ĐÈN")
    print(f"{'─' * W}")
    print(f"  {'Metric':<35} {'AI':>12} {'Baseline':>12}")
    print(f"  {'─' * 59}")
    print(f"  {'Số lần đổi đèn':<35} {ai_switches:>12} {bl_switches:>12}")
    print(f"  {'Tỷ lệ đổi đèn (%)':<35} {ai_switch_rate:>11.1f}% {bl_switch_rate:>11.1f}%")
    print(f"  {'Đổi khi KHÔNG CÓ XE':<35} {ai_empty_switches:>12} {bl_empty_switches:>12}")
    print(f"  {'Thời gian pha vàng (steps)':<35} {ai_yellow_time:>12} {bl_yellow_time:>12}")
    print(f"  {'Vi phạm min green (<20s)':<35} {ai_min_green_violations:>12} {bl_min_green_violations:>12}")

    if ai_switch_durations:
        avg_dur = np.mean(ai_switch_durations)
        min_dur = min(ai_switch_durations)
        print(f"  {'Avg phase duration khi đổi (s)':<35} {avg_dur:>12.1f} {'N/A':>12}")
        print(f"  {'Min phase duration khi đổi (s)':<35} {min_dur:>12.1f} {'N/A':>12}")

    if ai_switch_rate > 60:
        print(f"\n  ⚠️  CẢNH BÁO: AI đổi đèn {ai_switch_rate:.0f}% số bước!")
        switch_ratio = ai_switches / max(bl_switches, 1)
        print(f"      → Tỷ lệ đổi đèn gấp {switch_ratio:.1f}x so với Baseline")
    elif ai_switch_rate > 40:
        print(f"\n  ⚡ CHÚ Ý: AI đổi đèn khá nhiều ({ai_switch_rate:.0f}%)")
    else:
        print(f"\n  ✅ Tần suất đổi đèn bình thường ({ai_switch_rate:.0f}%)")

    if ai_empty_switches > total_steps_ai * 0.1:
        pct = ai_empty_switches / total_steps_ai * 100
        print(f"  ⚠️  CẢNH BÁO: {ai_empty_switches} lần đổi đèn khi KHÔNG có xe ({pct:.0f}%)")

    # --- 3. PHÂN TÍCH OSCILLATION ---
    print(f"\n{'─' * W}")
    print(f"  🔁 3. PHÂN TÍCH DAO ĐỘNG (OSCILLATION)")
    print(f"{'─' * W}")
    print(f"  {'Metric':<35} {'AI':>12} {'Baseline':>12}")
    print(f"  {'─' * 59}")
    print(f"  {'Số chuỗi đổi liên tiếp':<35} {ai_osc['num_streaks']:>12} {bl_osc['num_streaks']:>12}")
    print(f"  {'Chuỗi dài nhất':<35} {ai_osc['max_streak']:>12} {bl_osc['max_streak']:>12}")
    print(f"  {'Chuỗi trung bình':<35} {ai_osc['avg_streak']:>12.1f} {bl_osc['avg_streak']:>12.1f}")
    print(f"  {'Chuỗi >= 5 lần liên tiếp':<35} {ai_osc['streaks_over_5']:>12} {bl_osc['streaks_over_5']:>12}")
    print(f"  {'Chuỗi >= 10 lần liên tiếp':<35} {ai_osc['streaks_over_10']:>12} {bl_osc['streaks_over_10']:>12}")

    if ai_osc["max_streak"] >= 10:
        print(f"\n  🚨 PHÁT HIỆN OSCILLATION NGHIÊM TRỌNG!")
        print(f"      Agent đổi đèn {ai_osc['max_streak']} lần LIÊN TIẾP!")
    elif ai_osc["max_streak"] >= 5:
        print(f"\n  ⚠️  Phát hiện chuỗi oscillation (max {ai_osc['max_streak']} lần liên tiếp)")
    else:
        print(f"\n  ✅ Không phát hiện oscillation nghiêm trọng")

    # --- 4. PHÂN TÍCH REWARD BREAKDOWN ---
    print(f"\n{'─' * W}")
    print(f"  💰 4. PHÂN TÍCH CẤU TRÚC REWARD (v3 — base + shaping)")
    print(f"{'─' * W}")
    print(f"  {'Thành phần':<35} {'AI':>12} {'Baseline':>12}")
    print(f"  {'─' * 59}")
    print(f"  {'Base Reward (penalties)':<35} {ai_base_total:>12.2f} {bl_base_total:>12.2f}")
    print(f"  {'Potential Shaping (no clip)':<35} {ai_bonus_total:>12.2f} {bl_bonus_total:>12.2f}")
    print(f"  {'Switch Penalty (đã bỏ ở v3)':<35} {ai_penalty_total:>12.2f} {bl_penalty_total:>12.2f}")
    print(f"  {'TỔNG Reward (thực tế)':<35} {ai_reward_total:>12.2f} {bl_reward_total:>12.2f}")

    reconstructed_ai = ai_base_total + ai_bonus_total + ai_penalty_total
    print(f"  {'TỔNG Reward (tái tạo)':<35} {reconstructed_ai:>12.2f} {'N/A':>12}")

    if ai_base_total < bl_base_total and ai_bonus_total > bl_bonus_total:
        print(f"\n  🚨 PHÁT HIỆN REWARD HACKING!")
        print(f"      AI base reward TỆ hơn Baseline ({ai_base_total:.2f} < {bl_base_total:.2f})")
        print(f"      nhưng bonus CAO hơn ({ai_bonus_total:.2f} > {bl_bonus_total:.2f})")
    elif ai_base_total > bl_base_total:
        print(f"\n  ✅ AI base reward TỐT hơn Baseline → giao thông thực sự cải thiện")
    else:
        print(f"\n  ⚡ Base reward tương đương, cần xem xét thêm")

    if ai_penalty_total < -5:
        print(f"  ⚠️  AI bị phạt switch {ai_penalty_total:.0f} điểm "
              f"({ai_min_green_violations} lần vi phạm min green time)")

    # --- 5. ACTION DISTRIBUTION ---
    print(f"\n{'─' * W}")
    print(f"  🎯 5. PHÂN BỐ HÀNH ĐỘNG")
    print(f"{'─' * W}")
    for a in range(NUM_ACTIONS):
        ai_pct = ai_action_dist.get(a, 0) / total_steps_ai * 100
        bl_pct = bl_action_dist.get(a, 0) / total_steps_bl * 100
        phase_name = "NS_green" if a == 0 else "EW_green"
        print(f"  Action {a} ({phase_name}):  AI = {ai_pct:5.1f}%  |  Baseline = {bl_pct:5.1f}%")

    # --- 6. HÀNH VI THEO THỜI GIAN ---
    print(f"\n{'─' * W}")
    print(f"  📈 6. HÀNH VI THEO THỜI GIAN (chia 4 giai đoạn)")
    print(f"{'─' * W}")

    quarter = total_steps_ai // 4
    for i, label in enumerate(["Đầu (0-25%)", "Giữa 1 (25-50%)", "Giữa 2 (50-75%)", "Cuối (75-100%)"]):
        start = i * quarter
        end = (i + 1) * quarter if i < 3 else total_steps_ai
        segment_switches = sum(ai_data["switched"][start:end])
        segment_steps = end - start
        segment_rate = segment_switches / max(segment_steps, 1) * 100
        segment_avg_q = np.mean(ai_data["total_queue"][start:end])
        segment_empty = sum(ai_data["switch_when_no_traffic"][start:end])
        segment_penalties = sum(ai_data["switch_penalty"][start:end])
        print(f"  {label:<20} | Đổi: {segment_switches:>3}/{segment_steps} ({segment_rate:>4.0f}%) "
              f"| Q: {segment_avg_q:>5.1f} | Trống: {segment_empty:>3} | Phạt: {segment_penalties:>5.1f}")

    # --- 7. SO SÁNH VỚI LẦN TRƯỚC ---
    print(f"\n{'─' * W}")
    print(f"  📋 7. SO SÁNH VỚI CHẨN ĐOÁN LẦN TRƯỚC (19/06)")
    print(f"{'─' * W}")
    print(f"  {'Metric':<35} {'Lần trước':>12} {'Lần này':>12} {'Thay đổi':>12}")
    print(f"  {'─' * 71}")
    prev_switch_rate = 97.5
    prev_max_streak = 93
    prev_empty_switches = 121
    prev_ai_reward = -30.82
    prev_bl_reward = -79.67

    print(f"  {'Tỷ lệ đổi đèn AI (%)':<35} {prev_switch_rate:>11.1f}% {ai_switch_rate:>11.1f}% "
          f"{'✅ Giảm' if ai_switch_rate < prev_switch_rate else '❌ Tăng':>12}")
    print(f"  {'Chuỗi oscillation dài nhất':<35} {prev_max_streak:>12} {ai_osc['max_streak']:>12} "
          f"{'✅ Giảm' if ai_osc['max_streak'] < prev_max_streak else '❌ Tăng':>12}")
    print(f"  {'Đổi khi không có xe':<35} {prev_empty_switches:>12} {ai_empty_switches:>12} "
          f"{'✅ Giảm' if ai_empty_switches < prev_empty_switches else '❌ Tăng':>12}")
    print(f"  {'AI Reward':<35} {prev_ai_reward:>12.2f} {ai_reward_total:>12.2f} "
          f"{'✅ Tăng' if ai_reward_total > prev_ai_reward else '⚡ Giảm':>12}")

    # --- KẾT LUẬN ---
    print(f"\n{'═' * W}")
    print(f"  🏁 KẾT LUẬN CHẨN ĐOÁN")
    print(f"{'═' * W}")

    issues = []
    if ai_switch_rate > 60:
        issues.append(f"Tần suất đổi đèn quá cao ({ai_switch_rate:.0f}%)")
    if ai_osc["max_streak"] >= 10:
        issues.append(f"Oscillation nghiêm trọng (chuỗi {ai_osc['max_streak']} lần)")
    if ai_empty_switches > total_steps_ai * 0.1:
        issues.append(f"Đổi đèn vô nghĩa ({ai_empty_switches} lần khi queue=0)")
    if ai_base_total < bl_base_total and ai_bonus_total > bl_bonus_total:
        issues.append("Farm bonus: giao thông thực tế tệ hơn nhưng reward cao hơn")

    improvements = []
    if ai_switch_rate < prev_switch_rate:
        improvements.append(f"Tần suất đổi đèn giảm từ {prev_switch_rate:.0f}% → {ai_switch_rate:.0f}%")
    if ai_osc["max_streak"] < prev_max_streak:
        improvements.append(f"Oscillation giảm từ {prev_max_streak} → {ai_osc['max_streak']} lần liên tiếp")
    if ai_empty_switches < prev_empty_switches:
        improvements.append(f"Đổi đèn vô nghĩa giảm từ {prev_empty_switches} → {ai_empty_switches} lần")

    if improvements:
        print(f"\n  📈 CẢI THIỆN SO VỚI LẦN TRƯỚC:")
        for imp in improvements:
            print(f"     ✅ {imp}")

    if not issues:
        print(f"\n  ✅ KHÔNG PHÁT HIỆN REWARD HACKING")
        print(f"     Agent đã được khắc phục thành công!")

        minor = []
        if ai_switch_rate > 40:
            minor.append(f"Tần suất đổi đèn hơi cao ({ai_switch_rate:.0f}%)")
        if ai_osc["max_streak"] >= 5:
            minor.append(f"Có chuỗi oscillation nhỏ (max {ai_osc['max_streak']})")
        if minor:
            print(f"\n  ⚡ Vấn đề nhỏ cần theo dõi:")
            for m in minor:
                print(f"     • {m}")
    else:
        print(f"\n  🚨 CÒN {len(issues)} VẤN ĐỀ CHƯA KHẮC PHỤC:")
        for i, issue in enumerate(issues, 1):
            print(f"     {i}. {issue}")

        if not improvements:
            print(f"\n  ❌ Chưa có cải thiện so với lần trước")

        print(f"\n  💡 KHUYẾN NGHỊ TIẾP THEO:")
        if ai_switch_rate > 60:
            print(f"     • Tăng MIN_GREEN_TIME (config.py, hiện {MIN_GREEN_TIME}s) — action masking sẽ siết switch")
        if ai_osc["max_streak"] >= 10:
            print(f"     • Tăng MIN_GREEN_TIME hoặc giảm action_steps để hạn chế dao động")
        if ai_base_total < bl_base_total:
            print(f"     • Tinh chỉnh REWARD_CONFIG (config.py): tăng W_QUEUE hoặc giảm W_SHAPE")

    print(f"\n{'═' * W}\n")


# ═══════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 65)
    print("  🔬 CÔNG CỤ CHẨN ĐOÁN REWARD HACKING (v3)")
    print(f"  STATE_DIM = {STATE_DIM} | Reward v3 (lean, bounded, action-masking min-green)")
    print("  Đang chạy AI Agent và Baseline qua SUMO (headless)...")
    print("=" * 65)

    # Tìm model mới nhất — ưu tiên model curriculum nếu có
    model_candidates = [
        os.path.join(MODEL_SAVE_DIR, "dqn_final.pth"),
        os.path.join(MODEL_SAVE_DIR, "dqn_best.pth"),
    ]

    model_path = None
    for candidate in model_candidates:
        if os.path.exists(candidate):
            model_path = candidate
            break

    if model_path is None:
        print(f"\n[LỖI] Không tìm thấy model trong {MODEL_SAVE_DIR}")
        sys.exit(1)

    print(f"\n  📦 Sử dụng model: {model_path}")
    file_size = os.path.getsize(model_path)
    print(f"  📏 Kích thước: {file_size:,} bytes")

    # --- Chạy AI ---
    print(f"\n{'─' * 50}")
    print("  🤖 Đang chạy AI Agent...")
    print(f"{'─' * 50}")

    env_ai = TrafficEnv(scenario=DEFAULT_SCENARIO, use_gui=False)
    agent = DQNAgent(state_dim=STATE_DIM, num_actions=NUM_ACTIONS, use_dueling=USE_DUELING)
    agent.load(model_path)
    agent.epsilon = 0.0

    ai_data = collect_detailed_run(env_ai, agent, label="AI", is_baseline=False)
    env_ai.close()
    print(f"  ✓ AI hoàn tất: {len(ai_data['actions'])} steps, "
          f"reward = {sum(ai_data['reward']):.2f}")

    # --- Chạy Baseline ---
    print(f"\n{'─' * 50}")
    print("  🚦 Đang chạy Baseline Fixed-Time...")
    print(f"{'─' * 50}")

    env_bl = TrafficEnv(scenario=DEFAULT_SCENARIO, use_gui=False)
    baseline = FixedTimeBaseline(green_time=30, action_steps=ACTION_STEPS)

    bl_data = collect_detailed_run(env_bl, baseline, label="Baseline", is_baseline=True)
    env_bl.close()
    print(f"  ✓ Baseline hoàn tất: {len(bl_data['actions'])} steps, "
          f"reward = {sum(bl_data['reward']):.2f}")

    # --- Phân tích ---
    analyze_and_report(ai_data, bl_data)
