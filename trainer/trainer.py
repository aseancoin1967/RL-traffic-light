import os
import sys

# Đảm bảo có thể import class từ thư mục root
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.traffic_env import TrafficEnv
from config import SUMO_CONFIG

class Trainer:
    """
    Quản lý quá trình huấn luyện tác tử.
    Kết nối Agent (người 2 sẽ làm) với Environment (người 3).
    """
    def __init__(self, env, agent=None):
        self.env = env
        self.agent = agent
        
    def run_train(self, episodes=10):
        """
        Chạy vòng lặp huấn luyện.
        """
        print(f"🚀 Bắt đầu quá trình huấn luyện với {episodes} episodes...")
        for episode in range(episodes):
            state = self.env.reset()
            done = False
            total_reward = 0
            
            while not done:
                # Mockup action ngẫu nhiên (agent chưa được tích hợp)
                # Trong thực tế, bạn sẽ dùng: action = self.agent.choose_action(state)
                import random
                action = random.choice([0, 1])
                
                next_state, reward, done, info = self.env.step(action)
                
                # Mockup việc lưu memory và học lệnh (DQN)
                # print(f"  Step Reward: {reward:.2f}")
                # self.agent.learn()
                
                state = next_state
                total_reward += reward
                
            print(f"✅ Episode {episode + 1}/{episodes} kết thúc | Tổng số Reward: {total_reward:.2f}")
            
        self.env.close()
        print("🏁 Hoàn thành huấn luyện!")

    def run_baseline(self):
        """
        Chạy kịch bản Fixed-Time truyền thống để làm mốc đối chứng.
        (Sẽ được hoàn thiện thêm việc gọi sumo trực tiếp không đổi phase).
        """
        # TODO: Implement lưu metric đối chiếu.
        pass

if __name__ == "__main__":
    # CHẠY THỬ MÔI TRƯỜNG DỄ DÀNG ĐỂ KIỂM TRA LỖI KẾT NỐI (TraCI)
    env = TrafficEnv(config=SUMO_CONFIG, use_gui=True) # Để use_gui=True nếu muốn nhìn hình ảnh
    trainer = Trainer(env)
    
    # Chỉ chạy 1 episode để thử
    trainer.run_train(episodes=1)
