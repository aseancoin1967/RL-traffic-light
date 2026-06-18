import os
import sys
import time
import traci

from config import MODEL_SAVE_DIR, STATE_DIM, NUM_ACTIONS, USE_DUELING, DEFAULT_SCENARIO
from env.traffic_env import TrafficEnv
from agent.dqn_agent import DQNAgent

# Đảm bảo in UTF-8 trên Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

def run_gui_simulation(mode="ai", scenario="eval"):
    """
    Chạy mô phỏng có Giao Diện (GUI). 
    mode = 'baseline' hoặc 'ai'
    """
    print("="*60)
    if mode == "baseline":
        print("🚦 BẮT ĐẦU DEMO: HỆ THỐNG ĐÈN CỐ ĐỊNH (BASELINE - FIXED TIME)")
    else:
        print("🚦 BẮT ĐẦU DEMO: TRÍ TUỆ NHÂN TẠO (DUELING DQN)")
    print("="*60)
    
    env = TrafficEnv(scenario=scenario, use_gui=True)
    
    agent = None
    if mode == "ai":
        model_path = os.path.join(MODEL_SAVE_DIR, "dqn_best.pth")
        if not os.path.exists(model_path):
            print(f"[LỖI] Không tìm thấy file model {model_path}!")
            return
        
        agent = DQNAgent(state_dim=STATE_DIM, num_actions=NUM_ACTIONS, use_dueling=USE_DUELING)
        agent.load(model_path)
        agent.epsilon = 0.0 # Tắt khám phá ngẫu nhiên
        
    print("\n[MẸO]: Trên cửa sổ SUMO, bạn có thể chỉnh thanh 'Delay (ms)' lên khoảng 50-100 để xem xe chạy chậm lại.")
    print("👉 HÃY NHẤN NÚT PLAY (MŨI TÊN XANH LÁ) TRÊN PHẦN MỀM SUMO ĐỂ BẮT ĐẦU!\n")

    state = env.reset()
    ep_reward = 0.0
    step_count = 0
    
    # Từ điển dịch pha đèn
    phase_names = {0: "Bắc-Nam", 1: "Đông-Tây"}
    
    while True:
        # Lấy thông tin hàng đợi để bình luận
        edges_ns = ["north_in", "south_in"]
        edges_ew = ["east_in", "west_in"]
        q_ns = sum(traci.edge.getLastStepHaltingNumber(edge) for edge in edges_ns)
        q_ew = sum(traci.edge.getLastStepHaltingNumber(edge) for edge in edges_ew)
        
        if mode == "baseline":
            # Chạy baseline fixed-time (giả lập giống bên evaluate.py)
            # Hàm step sẽ tự động đếm step_cnt và chạy logic cố định
            pass 
        else:
            # Chạy AI
            action = agent.select_action(state, evaluate=True)
            
            # Bình luận trực tiếp (Live Commentary)
            current_phase = env.current_phase
            target_phase = action
            
            if step_count % 5 == 0: # Cứ vài step in ra một lần để không bị trôi terminal
                print(f"⏱ Giây {env.step_cnt}:")
                print(f"   🚗 Hàng đợi: Bắc-Nam ({q_ns} xe), Đông-Tây ({q_ew} xe)")
                
                if current_phase == target_phase:
                    print(f"   🤖 AI quyết định: GIỮ ĐÈN XANH hướng {phase_names[current_phase]} (Tiếp tục xả xe)")
                else:
                    print(f"   🚨 AI quyết định: ĐỔI ĐÈN sang hướng {phase_names[target_phase]} (Phát hiện ùn tắc)")
                print("-" * 40)
        
        # Action cho Baseline không quan trọng nếu TrafficEnv được thiết kế tự chạy fixed-time?
        # Tuy nhiên TrafficEnv của ta cần gọi env.step(action)
        # Trong evaluate.py, baseline dùng một logic fixed-time riêng. 
        # Để chạy Baseline trên GUI, ta sẽ nhúng logic đó vào đây:
        
        if mode == "baseline":
            # Logic cố định: Xanh 30s, Vàng 3s
            cycle_time = env.step_cnt % 66 
            if cycle_time < 30:
                action = 0 # NS Xanh
            elif cycle_time < 33:
                action = 0 # Đang vàng NS
            elif cycle_time < 63:
                action = 1 # EW Xanh
            else:
                action = 1 # Đang vàng EW
                
            if step_count % 10 == 0:
                print(f"⏱ Giây {env.step_cnt} (Hệ thống Cố Định): Đang đếm lùi theo chu kỳ...")
                print(f"   🚗 Hàng đợi ùn tắc: Bắc-Nam ({q_ns} xe), Đông-Tây ({q_ew} xe)")
                print("-" * 40)
        
        # Thực thi mô phỏng
        next_state, reward, done = env.step(action)
        ep_reward += reward
        state = next_state
        step_count += 1
        
        # Chạy chậm một chút nếu muốn terminal đồng bộ với GUI
        time.sleep(0.01)
        
        if done:
            break
            
    print(f"\n🎉 XONG KỊCH BẢN '{mode.upper()}'! Tổng Reward: {ep_reward:.2f}")
    print("Đóng môi trường...\n")
    env.close()

if __name__ == "__main__":
    print("CHÀO MỪNG ĐẾN VỚI HỆ THỐNG DEMO BẢO VỆ ĐỒ ÁN!\n")
    
    while True:
        print("Vui lòng chọn kịch bản bạn muốn xem:")
        print("1. Chạy Baseline (Đèn cố định 30s)")
        print("2. Chạy AI Dueling DQN (Tự động thích ứng)")
        print("3. Thoát")
        
        choice = input("Nhập lựa chọn của bạn (1/2/3): ").strip()
        
        if choice == '1':
            run_gui_simulation(mode="baseline", scenario=DEFAULT_SCENARIO)
        elif choice == '2':
            run_gui_simulation(mode="ai", scenario=DEFAULT_SCENARIO)
        elif choice == '3':
            print("Tạm biệt!")
            break
        else:
            print("Lựa chọn không hợp lệ, vui lòng thử lại!")
