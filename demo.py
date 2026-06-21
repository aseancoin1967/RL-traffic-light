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

def run_gui_simulation(mode="ai", scenario="high"):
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
        # Dùng dqn_final.pth — model sau toàn bộ 500 ep Curriculum (Low+Med+High)
        model_path = os.path.join(MODEL_SAVE_DIR, "dqn_final.pth")
        if not os.path.exists(model_path):
            # Fallback: thử dqn_ep500.pth (checkpoint cuối)
            model_path = os.path.join(MODEL_SAVE_DIR, "dqn_ep500.pth")
        if not os.path.exists(model_path):
            print(f"[LỖI] Không tìm thấy model! Hãy train trước: python trainer/trainer.py --sumo")
            return
        
        agent = DQNAgent(state_dim=STATE_DIM, num_actions=NUM_ACTIONS, use_dueling=USE_DUELING)
        agent.load(model_path)
        agent.epsilon = 0.0 # Tắt khám phá ngẫu nhiên
        print(f"[OK] Đã load model: {os.path.basename(model_path)}")
        
    print("\n[MẸO]: Trên cửa sổ SUMO, bạn có thể chỉnh thanh 'Delay (ms)' lên khoảng 50-100 để xem xe chạy chậm lại.")
    print("👉 HÃY NHẤN NÚT PLAY (MŨI TÊN XANH LÁ) TRÊN PHẦN MỀM SUMO ĐỂ BẮT ĐẦU!\n")

    state = env.reset()
    ep_reward = 0.0
    ep_wait = 0.0
    ep_throughput = 0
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
            # Chạy AI — enforce Min-Green qua action mask
            action_mask = env.get_action_mask() if hasattr(env, "get_action_mask") else None
            action = agent.select_action(state, evaluate=True, action_mask=action_mask)
            
            # Bình luận trực tiếp (Live Commentary)
            current_phase = env.current_phase
            target_phase = action
            
            if step_count % 5 == 0: # Cứ vài step in ra một lần để không bị trôi terminal
                print(f"⏱ Giây {env.step_cnt}:")
                print(f"   🚗 Hàng đợi: Bắc-Nam ({q_ns} xe), Đông-Tây ({q_ew} xe)")
                
                # Cảnh báo xe cứu thương (từ state vector index 12 và 13)
                if len(state) >= 14 and (state[12] > 0 or state[13] > 0):
                    print(f"   🚑 KHẨN CẤP: Có xe ưu tiên đang hú còi xin đường!")

                if current_phase == target_phase:
                    print(f"   🤖 AI quyết định: GIỮ ĐÈN XANH hướng {phase_names[current_phase]} (Tiếp tục xả xe)")
                else:
                    print(f"   🚨 AI quyết định: ĐỔI ĐÈN sang hướng {phase_names[target_phase]} (Phát hiện ùn tắc/xe ưu tiên)")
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
        info = getattr(env, "last_info", {})
        ep_wait += float(info.get("avg_waiting_time", 0.0))
        ep_throughput += info.get("step_arrived", 0)
        
        state = next_state
        step_count += 1
        
        # Chạy chậm một chút nếu muốn terminal đồng bộ với GUI
        time.sleep(0.01)
        
        if done:
            break
            
    avg_wait = ep_wait / max(step_count, 1)
    print(f"\n🎉 XONG KỊCH BẢN '{mode.upper()}'!")
    print(f"📊 Kết quả: Reward = {ep_reward:.2f} | Thời gian chờ TB = {avg_wait:.1f}s | Tổng xe đi qua = {ep_throughput} xe")
    print("Đóng môi trường...\n")
    env.close()

if __name__ == "__main__":
    print("CHÀO MỪNG ĐẾN VỚI HỆ THỐNG DEMO BẢO VỆ ĐỒ ÁN!\n")
    
    while True:
        print("Vui lòng chọn kịch bản bạn muốn xem:")
        print("1. Baseline - Đường Vắng   (~240 xe/h)")
        print("2. Baseline - Trung Bình   (~600 xe/h)")
        print("3. Baseline - Tắc Nghẽn   (~4000 xe/h)")
        print("4. AI DQN   - Đường Vắng   (~240 xe/h)")
        print("5. AI DQN   - Trung Bình   (~600 xe/h)")
        print("6. AI DQN   - Tắc Nghẽn   (~4000 xe/h)  ← ẤN TƯỢNG NHẤT!")
        print("7. Thoát")
        
        choice = input("\nNhập lựa chọn (1-7): ").strip()
        
        scenario_map = {
            '1': ("baseline", "low"),
            '2': ("baseline", "med"),
            '3': ("baseline", "high"),
            '4': ("ai", "low"),
            '5': ("ai", "med"),
            '6': ("ai", "high"),
        }
        
        if choice in scenario_map:
            mode, scenario = scenario_map[choice]
            run_gui_simulation(mode=mode, scenario=scenario)
        elif choice == '7':
            print("Tạm biệt!")
            break
        else:
            print("Lựa chọn không hợp lệ, vui lòng thử lại!\n")

