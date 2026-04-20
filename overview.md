# 📘 Overview — BTL_AIT2004_2 (Nhóm 14)

> Tài liệu hướng dẫn tổng thể dự án. Mọi thành viên nên đọc file này trước khi bắt đầu code.

---

## 1. Tổng quan dự án (Project Overview)

Dự án **BTL_AIT2004_2** là bài tập lớn môn Cơ sở Trí tuệ Nhân tạo (AIT2004), do Nhóm 14 thực hiện. Mục tiêu chính là xây dựng hệ thống **điều khiển đèn giao thông thông minh** sử dụng thuật toán **Deep Reinforcement Learning (DQN)**, kết hợp với trình mô phỏng giao thông **SUMO** (Simulation of Urban Mobility).

Hệ thống sẽ huấn luyện một tác tử AI tự học cách chuyển đổi pha đèn giao thông tại một ngã tư sao cho **tối ưu thời gian chờ và lưu lượng xe**, sau đó so sánh hiệu năng với phương pháp đèn cố định truyền thống (Fixed-Time Baseline). Người dùng chính của dự án là các thành viên trong nhóm và giảng viên chấm bài.

---

## 2. Tech Stack

| Công nghệ | Phiên bản tối thiểu | Vai trò |
|---|---|---|
| **Python** | 3.10+ | Ngôn ngữ chính |
| **SUMO** | 1.18.0+ (khuyến nghị 1.26.0) | Trình mô phỏng giao thông |
| **TraCI** (`traci`) | ≥ 1.18.0 | Giao tiếp Python ↔ SUMO qua API |
| **sumolib** | ≥ 1.18.0 | Đọc/xử lý file mạng lưới SUMO |
| **PyTorch** (`torch`) | ≥ 2.0.0 | Framework Deep Learning (DQN) |
| **NumPy** | ≥ 1.24.0 | Tính toán tensor/ma trận |
| **Pandas** | ≥ 2.0.0 | Xử lý dữ liệu, xuất kết quả |
| **Matplotlib** | ≥ 3.7.0 | Vẽ biểu đồ |
| **Seaborn** | ≥ 0.12.0 | Biểu đồ thống kê nâng cao |
| **TensorBoard** | ≥ 2.13.0 | Theo dõi quá trình training |
| **Git + GitHub** | — | Quản lý mã nguồn, cộng tác |

### Cài đặt môi trường

```bash
# 1. Tạo virtual environment
python -m venv venv

# 2. Kích hoạt (Windows)
venv\Scripts\activate

# 3. Cài dependencies
pip install -r requirements.txt
```

> **Lưu ý:** SUMO cần được cài riêng từ [sumo.dlr.de](https://sumo.dlr.de/docs/Installing/index.html) và đảm bảo biến môi trường `SUMO_HOME` đã được thiết lập.

---

## 3. Các lệnh thường dùng (Common Commands)

### Mô phỏng SUMO

```bash
# Chạy SUMO GUI (quan sát trực quan ngã tư)
sumo-gui -c sumo/config.sumocfg

# Chạy SUMO CLI (không giao diện, lấy thống kê)
sumo -c sumo/config.sumocfg --duration-log.statistics true
```

### Python

```bash
# Kích hoạt môi trường ảo
venv\Scripts\activate          # Windows

# Cài đặt dependencies
pip install -r requirements.txt

# Chạy baseline fixed-time (khi hoàn thiện)
python run_baseline.py

# Chạy training DQN (khi hoàn thiện)
python train.py

# Theo dõi training qua TensorBoard
tensorboard --logdir=runs/
```

### Git

```bash
# Xem trạng thái hiện tại
git status

# Pull code mới nhất từ remote
git pull origin <tên-branch>

# Tạo branch mới và chuyển sang
git checkout -b <tên-branch>

# Commit và push
git add .
git commit -m "<loại>: <mô tả>"
git push origin <tên-branch>
```

---

## 4. Quy ước lập trình (Coding Conventions)

### 4.1 Ngôn ngữ & Encoding

- Code Python tuân thủ **PEP 8**.
- Encoding file: **UTF-8** (quan trọng vì có tiếng Việt trong comment).
- Comment bằng **tiếng Việt** để cả nhóm đều hiểu; docstring có thể dùng tiếng Anh.

### 4.2 Đặt tên (Naming)

| Thành phần | Quy tắc | Ví dụ |
|---|---|---|
| Biến, hàm | `snake_case` | `get_queue_length()`, `total_reward` |
| Hằng số | `UPPER_SNAKE_CASE` | `TLS_ID`, `IN_LANES`, `LEARNING_RATE` |
| Class | `PascalCase` | `TrafficEnv`, `DQNAgent` |
| File Python | `snake_case.py` | `traffic_env.py`, `dqn_agent.py` |
| File SUMO/XML | `snake_case.ext.xml` | `routes.rou.xml`, `map.net.xml` |

### 4.3 Cấu trúc file Python

```python
"""
Module docstring: mô tả ngắn mục đích file.
"""

# --- Imports ---
import os
import sys
from typing import List, Tuple

import numpy as np
import torch

# --- Constants ---
LEARNING_RATE = 1e-4
BATCH_SIZE = 64

# --- Classes / Functions ---
class MyClass:
    """Docstring mô tả class."""
    ...

def my_function():
    """Docstring mô tả hàm."""
    ...

# --- Main ---
if __name__ == "__main__":
    ...
```

### 4.4 Quy tắc quan trọng

- **KHÔNG** sửa trực tiếp file `map.net.xml` bằng tay — phải sửa `nodes.nod.xml` / `edges.edg.xml` rồi chạy lại `netconvert`.
- **KHÔNG** thay đổi ID của TLS, lane, junction sau khi đã freeze (từ tuần 3 trở đi).
- **KHÔNG** hardcode đường dẫn tuyệt đối — luôn dùng đường dẫn tương đối hoặc biến `SUMO_HOME`.
- **KHÔNG** commit thư mục `venv/`, `__pycache__/`, hoặc file `.env`.
- **NÊN** dùng `type hints` cho tham số và giá trị trả về của hàm.
- **NÊN** giữ mỗi hàm/method dưới **50 dòng** — tách logic phức tạp thành hàm con.

---

## 5. Kiến trúc & Cấu trúc dự án (Architecture & Project Structure)

### 5.1 Sơ đồ thư mục

```
BTL_AIT2004_2/
├── sumo/                        # Môi trường mô phỏng SUMO (Owner: Member 1)
│
├── env/                         # Gym Environment (Owner: Member 3)
│   └── traffic_env.py           #   SUMO–TraCI Gym-compatible environment
│
├── (dự kiến) agent/             # DQN Agent (Owner: Member 2)
│   ├── dqn_agent.py             #   Logic DQN (mạng, replay buffer, training)
│   └── networks.py              #   Kiến trúc neural network
│
├── (dự kiến) outputs/           # Kết quả training & evaluation
│   ├── models/                  #   Saved model weights (.pth)
│   ├── logs/                    #   Training logs, metrics CSV
│   └── plots/                   #   Biểu đồ so sánh
│
├── run_baseline.py              # Script chạy baseline fixed-time
├── (dự kiến) train.py           # Script training DQN
├── (dự kiến) evaluate.py        # Script đánh giá & so sánh
├── requirements.txt             # Python dependencies
├── .gitignore                   # Danh sách file/thư mục bỏ qua khi commit
├── overview.md                  # 📌 File này — Hướng dẫn tổng thể
└── README.md                    # Mô tả dự án & kết quả
```

### 5.2 Luồng hoạt động (Data Flow)

```
┌─────────────┐     TraCI API      ┌──────────────────┐     Observation     ┌─────────────┐
│             │ ◄────────────────► │                  │ ──────────────────► │             │
│    SUMO     │     (bước mô       │  traffic_env.py  │                     │  DQN Agent  │
│  Simulator  │      phỏng)        │  (Gym Env)       │ ◄────────────────── │  (PyTorch)  │
│             │                    │                  │      Action         │             │
└─────────────┘                    └──────────────────┘   (chọn phase đèn)  └─────────────┘
      │                                    │                                       │
      │                                    │                                       │
      ▼                                    ▼                                       ▼
  Mô phỏng xe,                     State: queue len,                    Train: loss,
  đèn giao thông                   waiting time, ...                    reward curve
                                   Reward: -total_wait
```

**Giải thích luồng:**

1. **SUMO Simulator** chạy mô phỏng giao thông dựa trên các file XML config.
2. **traffic_env.py** sử dụng thư viện `traci` để giao tiếp với SUMO — lấy trạng thái (state) và gửi hành động (chuyển pha đèn).
3. **DQN Agent** nhận state từ environment, dùng neural network để chọn action tối ưu, và cập nhật trọng số dựa trên reward.
4. Vòng lặp lặp lại qua nhiều episode cho đến khi agent hội tụ.

### 5.3 Phân công module theo thành viên

| Module | Owner | Mô tả |
|---|---|---|
| `sumo/*` | Member 1 | Thiết kế mạng đường, kịch bản lưu lượng, baseline |
| `env/traffic_env.py` | Member 3 | Xây dựng Gym environment kết nối SUMO qua TraCI |
| `agent/*`, `train.py` | Member 2 | Xây dựng DQN agent, training loop |
| `run_baseline.py`, `evaluate.py` | Cả nhóm | So sánh baseline vs DQN |

---

## 6. Quy trình làm việc (Workflow Guidelines)

### 6.1 Git Branching Strategy

Dự án sử dụng mô hình **feature branch**:

```
main                     ← Branch ổn định, luôn chạy được
├── sumo                 ← Branch của Member 1 (môi trường SUMO)
├── env                  ← Branch của Member 3 (TraCI environment)
├── agent                ← Branch của Member 2 (DQN agent)
└── feature/<tên-tính-năng>  ← Các branch tính năng nhỏ khác
```

**Quy tắc:**
- `main` chỉ nhận merge từ các branch khác qua **Pull Request (PR)**.
- Mỗi thành viên làm việc trên branch riêng, **không push trực tiếp lên `main`**.
- Trước khi tạo PR, phải **pull mới nhất từ `main`** và resolve conflict (nếu có).

### 6.2 Quy ước Commit Message

Sử dụng format:

```
<loại>: <mô tả ngắn gọn bằng tiếng Việt hoặc tiếng Anh>
```

**Các loại (type) phổ biến:**

| Loại | Khi nào dùng | Ví dụ |
|---|---|---|
| `feat` | Thêm tính năng mới | `feat: thêm DQN agent với replay buffer` |
| `fix` | Sửa lỗi | `fix: sửa lỗi teleport quá nhiều xe ở routes` |
| `docs` | Cập nhật tài liệu | `docs: cập nhật README với kết quả baseline` |
| `refactor` | Tái cấu trúc code (không đổi logic) | `refactor: tách hàm get_state từ env` |
| `config` | Thay đổi cấu hình | `config: cập nhật vehsPerHour cho high traffic` |
| `test` | Thêm/sửa bài test | `test: thêm test cho reward function` |

### 6.3 Quy trình Pull Request

1. **Tạo PR** từ branch feature vào `main`.
2. **Mô tả** rõ ràng thay đổi đã làm trong phần description.
3. **Ít nhất 1 thành viên khác** review trước khi merge.
4. **Không merge nếu** code bị conflict hoặc SUMO simulation crash.

### 6.4 Các mốc bàn giao (Milestones)

| Tuần | Mốc | Tiêu chí hoàn thành |
|---|---|---|
| **W1** | Setup | SUMO chạy được, team clone là test được |
| **W2** | Core Dev | Baseline hoạt động, ID freeze, env kết nối được |
| **W3** | Integration | Training end-to-end chạy không crash |
| **W4** | Train/Eval | Có số liệu so sánh baseline vs DQN |
| **W5** | Polish | Fix lỗi, tối ưu demo, hoàn thiện báo cáo |

### 6.5 Checklist trước khi merge / nộp bài

- [ ] Code chạy được trên máy khác (không hardcode path).
- [ ] Không có file thừa trong commit (`venv/`, `__pycache__/`, `.env`).
- [ ] `requirements.txt` đã cập nhật nếu thêm thư viện mới.
- [ ] Comment/docstring đã viết cho hàm/class mới.
- [ ] SUMO simulation không crash khi chạy CLI.
- [ ] Kết quả metric đã ghi lại vào README hoặc `outputs/`.

---

> **Cập nhật lần cuối:** 2026-04-10 — Phiên bản khởi tạo.
