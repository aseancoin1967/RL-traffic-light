"""
Cấu hình tập trung cho toàn bộ dự án BTL_AIT2004_2.
Mọi tham số (đường dẫn file SUMO, tham số Agent, training) đều nằm ở đây.
"""

import os

# ──────────────────────────────────────────────
# Đường dẫn thư mục gốc dự án
# ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ──────────────────────────────────────────────
# Cấu hình đường dẫn outputs
# ──────────────────────────────────────────────
OUTPUT_DIR  = os.path.join(BASE_DIR, 'outputs')
LOG_DIR     = os.path.join(OUTPUT_DIR, 'logs')
MODEL_DIR   = os.path.join(OUTPUT_DIR, 'models')
PLOT_DIR    = os.path.join(OUTPUT_DIR, 'plots')

# Tạo các thư mục nếu chưa tồn tại
for _dir in [OUTPUT_DIR, LOG_DIR, MODEL_DIR, PLOT_DIR]:
    os.makedirs(_dir, exist_ok=True)

# ──────────────────────────────────────────────
# Cấu hình môi trường SUMO
# ──────────────────────────────────────────────
SUMO_CONFIG = {
    'gui_cfg':          os.path.join(BASE_DIR, 'sumo', 'config_med.sumocfg'),
    'cli_cfg':          os.path.join(BASE_DIR, 'sumo', 'config_med.sumocfg'),
    'max_steps':        3600,       # Tổng số simulation-step tối đa (= thời gian mô phỏng 3600s)
    'yellow_duration':  3,          # Số bước đèn vàng khi chuyển pha
    'green_duration':   10,         # Số bước đèn xanh mỗi lần agent ra quyết định
}

# Hằng số môi trường SUMO (từ README.md — Handover cho Member 3)
TLS_ID    = 'J_center'
IN_LANES  = ['north_in_0', 'east_in_0', 'south_in_0', 'west_in_0']
IN_EDGES  = ['north_in', 'south_in', 'east_in', 'west_in']
NUM_LANES = 3   # Mỗi edge có 3 làn

# ──────────────────────────────────────────────
# Cấu hình DQN Agent (Interface cho Member 2)
# ──────────────────────────────────────────────
AGENT_CONFIG = {
    'state_dim':        24,         # 4 edges × 3 lanes × 2 features (queue + wait)
    'action_dim':       2,          # 2 pha chính: 0-NS_green, 1-EW_green
    'learning_rate':    1e-4,
    'batch_size':       64,
    'gamma':            0.99,
    'epsilon_start':    1.0,
    'epsilon_min':      0.01,
    'epsilon_decay':    0.995,
    'memory_size':      10000,
    'target_update':    10,         # Cập nhật target network mỗi N episodes
}

# ──────────────────────────────────────────────
# Cấu hình Training
# ──────────────────────────────────────────────
TRAIN_CONFIG = {
    'num_episodes':     50,         # Số episode training
    'save_interval':    10,         # Lưu checkpoint mỗi N episodes
    'log_file':         os.path.join(LOG_DIR, 'training_log.csv'),
    'baseline_log':     os.path.join(LOG_DIR, 'baseline_log.csv'),
    'best_model_path':  os.path.join(MODEL_DIR, 'dqn_best.pth'),
}

# ──────────────────────────────────────────────
# Kịch bản lưu lượng (chỉnh vehsPerHour trong routes.rou.xml)
# ──────────────────────────────────────────────
ROUTE_SCENARIOS = {
    'low':  60,     # xe/giờ mỗi hướng
    'med':  150,    # xe/giờ mỗi hướng (mặc định)
    'high': 450,    # xe/giờ mỗi hướng
}
