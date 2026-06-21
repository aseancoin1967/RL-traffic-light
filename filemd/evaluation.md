# 📊 Đánh Giá Dự Án BTL_AIT2004_2 — Nhóm 14

> Người đánh giá: Antigravity AI
> Ngày đánh giá: 2026-06-17
> Dựa trên: Đọc toàn bộ source code và tài liệu

---

## 1. Điểm mạnh tổng thể ⭐⭐⭐⭐

### ✅ Kiến trúc rõ ràng, phân công hợp lý
Dự án có cấu trúc module rất tốt:
- `agent/` — DQN core tách biệt hoàn toàn khỏi env
- `env/` — SUMO wrapper độc lập
- `trainer/` — training loop độc lập
- `config.py` — single source of truth

### ✅ Thuật toán AI chất lượng cao
- **Dueling DQN**: tách Value/Advantage stream — đây là kỹ thuật tiên tiến hơn vanilla DQN, phù hợp với bài toán traffic
- **Huber Loss**: ổn định hơn MSE khi reward có outliers (đúng quyết định kỹ thuật)
- **He initialization**: weight init chuẩn cho ReLU networks
- **Gradient clipping** max_norm=10.0: tránh exploding gradient hiệu quả
- **Experience Replay** + **Target Network**: đầy đủ 2 kỹ thuật cốt lõi của DQN

### ✅ Code quality tốt
- Type hints đầy đủ cho mọi function signature
- Docstring tiếng Việt chi tiết, dễ đọc
- PEP 8 tuân thủ tốt
- Logging TensorBoard + CSV đầy đủ
- Unit test 7/7 PASSED

### ✅ Kết quả ấn tượng
- **+94.5% reward improvement** so với Fixed-Time Baseline
- **-69.6% waiting time reduction**
- Đây là kết quả rất tốt cho một BTL môn học

---

## 2. Điểm cần lưu ý / Vấn đề phát hiện ⚠️

### ⚠️ Vấn đề 1: Comment lỗi trong `learn()` docstring
**File:** `agent/dqn_agent.py` dòng 223-225
```
# Tính loss:   L = MSE(Q(s, a), y)  ← SAI: đã đổi sang Huber, không phải MSE
```
Docstring nói "MSE" nhưng thực tế đang dùng `SmoothL1Loss` (Huber). Cần sửa comment cho đúng.

### ⚠️ Vấn đề 2: `network.py` main block test lỗi thời
**File:** `agent/network.py` dòng 167-168
```python
STATE_DIM = 8    # 4 lane queue length + 4 lane waiting time
NUM_ACTIONS = 4  # 4 pha đèn giao thông
```
Nhưng thực tế dự án dùng `STATE_DIM=10`, `NUM_ACTIONS=2`. Main block test đang dùng giá trị cũ → nếu ai chạy trực tiếp `python agent/network.py` sẽ thấy số không khớp với config thực.

### ⚠️ Vấn đề 3: `memory.py` main block tương tự
**File:** `agent/memory.py` dòng 150-151
```python
STATE_DIM   = 8    # 4 lane queue + 4 lane waiting time
NUM_ACTIONS = 4    # 4 pha đèn
```
Cùng vấn đề như network.py — test block dùng giá trị cũ.

### ⚠️ Vấn đề 4: `DEFAULT_SCENARIO = "eval"` nhưng file có thể chưa tồn tại
**File:** `config.py` dòng 47
```python
DEFAULT_SCENARIO: str = "eval"
```
`config_eval.sumocfg` được liệt kê trong `SUMO_SCENARIO_CONFIGS` nhưng không có trong danh sách file SUMO thực tế (`low`, `med`, `high`). Nếu Member 1 chưa tạo file này, training sẽ crash ngay từ đầu khi gọi `load_env(use_sumo=True)`.

### ⚠️ Vấn đề 5: README.md quá sơ sài
**File:** `README.md` (root)
Chỉ có 10 dòng, không đủ để người mới hiểu dự án. Không có mô tả thuật toán, kết quả, hoặc screenshot.

### ⚠️ Vấn đề 6: `wait_times` tính chưa chính xác trong evaluate.py
**File:** `evaluate.py` dòng 131
```python
ep_wait += abs(reward)  # reward = -waiting_time
```
Giả định `reward = -waiting_time` là đơn giản hóa. Thực tế `reward = -(queue/10 + 0.5×wait/100) + bonus`. Cách tính `ep_wait` này sẽ không phản ánh đúng waiting time thực, nhưng vẫn dùng được để so sánh tương đối.

### ⚠️ Vấn đề 7: `evaluate.py` không đóng writer khi exception
**File:** `evaluate.py` hàm `evaluate()`
Nếu có exception giữa chừng, `agent.writer` và `env` sẽ không được đóng → có thể gây lỗi TensorBoard log. Nên dùng `try/finally`.

---

## 3. Vấn đề nhỏ (Minor issues)

| File | Dòng | Vấn đề |
|---|---|---|
| `dqn_agent.py` | 338 | Print "Da luu model" dùng ASCII thay UTF-8 (nhất quán) |
| `dqn_agent.py` | 353 | Print "Da load model" — tương tự |
| `config.py` | 5 | `Owner: Member 3` nhưng thực tế Member 2 owns file này |
| `dqn_agent.py` | 273-274 | 2 dòng trống thừa trước `return` |
| `GEMINI.md` cũ | — | Thiếu thông tin về `config_eval.sumocfg` scenario |

---

## 4. Đánh giá theo tiêu chí

| Tiêu chí | Điểm | Nhận xét |
|---|---|---|
| Thuật toán AI | 9/10 | Dueling DQN + Huber Loss là lựa chọn xuất sắc cho bài toán này |
| Kết quả thực nghiệm | 9/10 | -69.6% waiting time là rất ấn tượng |
| Chất lượng code | 8/10 | Type hints, docstring tốt; một số comment lỗi thời |
| Kiến trúc dự án | 9/10 | Module hóa rõ ràng, single source of truth tốt |
| Tài liệu | 7/10 | README gốc sơ sài, filemd chi tiết nhưng có chỗ lỗi thời |
| Testing | 8/10 | 7/7 tests PASSED nhưng thiếu test cho evaluate.py |
| Tích hợp nhóm | 9/10 | API chuẩn hóa tốt, alias tương thích |

**Tổng điểm ước tính: 8.5/10**

---

## 5. Các sửa đổi ưu tiên cao (nên làm ngay)

### Fix 1: Sửa comment trong `learn()` docstring
```python
# Tính loss:   L = Huber(Q(s, a), y)   ← sửa MSE thành Huber
```

### Fix 2: Cập nhật main block trong `network.py` và `memory.py`
```python
# Đổi từ (giá trị cũ)
STATE_DIM = 8
NUM_ACTIONS = 4

# Thành (giá trị thực tế của dự án)
STATE_DIM = 10   # 4 queue_norm + 4 wait_norm + 2 phase_one_hot
NUM_ACTIONS = 2  # 0=NS_green, 1=EW_green
```

### Fix 3: Sửa `DEFAULT_SCENARIO` hoặc tạo file SUMO eval
```python
# Trong config.py, đổi tạm thành "med" nếu chưa có config_eval.sumocfg
DEFAULT_SCENARIO: str = "med"
```

### Fix 4: Nâng cấp README.md
README cần có: mô tả dự án, kết quả (bảng metric), hướng dẫn cài đặt, cách chạy training, screenshot biểu đồ kết quả.

### Fix 5: Sửa `Owner` trong config.py
```python
# Đổi từ
Owner: Member 3
# Thành
Owner: Member 2
```

---

## 6. Khuyến nghị nâng cấp (cho điểm cao hơn)

Xem chi tiết trong [creative_ideas.md](./creative_ideas.md).

**Ưu tiên cao nhất:**
1. **Double DQN** — 2 dòng code, tăng điểm thuật toán đáng kể
2. **Cải thiện README.md** — ấn tượng đầu tiên với giảng viên

---

## 7. Kết luận

Đây là một dự án **chất lượng cao** so với chuẩn BTL đại học. Nhóm đã:
- Triển khai thuật toán DQN ở mức nâng cao (Dueling, không phải vanilla)
- Có pipeline đầy đủ từ simulation → training → evaluation → visualization
- Code có docstring, type hints, tests
- Kết quả thực nghiệm ấn tượng và có so sánh baseline định lượng

Các vấn đề phát hiện đều nhỏ và dễ sửa. Project sẵn sàng nộp sau khi fix 5 điểm trên.
