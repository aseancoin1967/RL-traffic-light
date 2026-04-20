import os

# Đường dẫn thư mục gốc dự án
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Cấu hình môi trường SUMO
SUMO_CONFIG = {
    'gui_cfg': os.path.join(BASE_DIR, 'sumo', 'config_med.sumocfg'),
    'cli_cfg': os.path.join(BASE_DIR, 'sumo', 'config_med.sumocfg'),
    'max_steps': 3600,
    'yellow_duration': 3,   # Nửa số giây đèn vàng (thực tế baseline dùng 12 giây nhưng agent có thể đổi nhanh hơn)
    'green_duration': 10    # Số giây cho một step (action_frequency)
}

# Cấu hình DQN Agent (Mockup cho Member 2)
AGENT_CONFIG = {
    'state_dim': 24,        # 4 edges * 3 lanes * 2 features (queue_length + waiting_time)
    'action_dim': 2,        # 2 phases chính (Bắc-Nam Xanh, Đông-Tây Xanh)
    'learning_rate': 1e-4,
    'batch_size': 64,
    'gamma': 0.99,
    'epsilon_start': 1.0,
    'epsilon_min': 0.01,
    'epsilon_decay': 0.995
}
