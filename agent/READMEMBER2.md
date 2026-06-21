# 🧠 DQN Agent Module

> **Người phụ trách:** Member 2

Thư mục `agent/` là "trái tim" của hệ thống, chứa toàn bộ logic về Trí tuệ Nhân tạo (Deep Q-Network - DQN) được sử dụng để học cách điều khiển đèn giao thông. 

Module này được thiết kế theo hướng hướng đối tượng (OOP) và độc lập hoàn toàn với SUMO, giúp dễ dàng test hoặc ghép nối với bất kỳ môi trường (Environment) nào khác.

---

## 🤝 Ghi chú tích hợp dành cho Member 1 & Member 3

Phần này đặc biệt quan trọng để hệ thống AI có thể giao tiếp được với giao thông thực tế. AI đã được code xong toàn bộ logic, giờ chỉ chờ dữ liệu chuẩn từ các bạn:

### 🚦 Gửi Member 1 (Phụ trách SUMO & Config)
AI sẽ đưa ra các quyết định là những con số nguyên (ví dụ: `0, 1, 2, 3`). Bạn hãy thiết kế file cấu hình ngã tư (`.net.xml` và `config.sumocfg`) sao cho tương thích với số lượng hành động này.
- **Số lượng pha đèn mặc định:** 4 pha (AI sẽ dự đoán action từ `0` đến `3`).
- **Giao thức:** Nhớ mở cổng kết nối TraCI để Python của Member 3 có thể móc vào điều khiển đèn của bạn nhé.

### 🌉 Gửi Member 3 (Phụ trách `env/traffic_env.py`)
File `TrafficEnv` của bạn chính là "thông dịch viên" giữa AI của mình và SUMO của Member 1. Để hệ thống chạy mà không báo lỗi, bạn cần đảm bảo các tiêu chuẩn Giao diện (API) sau:

1. **Hàm `reset()`:** Phải khởi động SUMO và trả về một `numpy array` 1 chiều đại diện cho trạng thái ngã tư. (Mặc định AI đang kỳ vọng mảng này có độ dài `STATE_DIM = 10`, ví dụ: 4 giá trị độ dài hàng chờ + 4 giá trị thời gian chờ).
2. **Hàm `step(action)`:** 
   - Nhận vào `action` (một số nguyên `int` từ 0 đến 3) do AI truyền vào.
   - Gửi action đó cho SUMO (đổi pha đèn qua TraCI).
   - Tiến hành mô phỏng 1 bước (ví dụ chạy SUMO vài giây).
   - Bắt buộc trả về đúng bộ 3 giá trị: `(next_state, reward, done)`.
     - `next_state`: mảng numpy trạng thái mới.
     - `reward`: (float) phần thưởng. **Chú ý:** Phải là số âm (ví dụ: âm tổng thời gian chờ) vì AI đang học cách tăng điểm lên gần số 0 nhất.
     - `done`: (bool) trả về `True` nếu hết giờ mô phỏng (hết 1 episode).

*Chỉ cần các bạn làm chuẩn định dạng Đầu vào/Đầu ra như trên, lệnh `python train.py --sumo` sẽ tự động khớp và chạy mượt mà!*

---

## 📁 Cấu trúc và Chức năng các file AI

Thư mục này gồm 3 file Python chính, phối hợp với nhau tạo thành một thực thể AI hoàn chỉnh:

### 1. `network.py` (Bộ não - Neural Network)
File này định nghĩa kiến trúc mạng Nơ-ron nhân tạo (sử dụng framework **PyTorch**). Đầu vào của mạng là Trạng thái ngã tư (State), đầu ra là Điểm số (Q-Value) dự đoán cho mức độ hiệu quả của từng Pha đèn (Action).
- **`QNetwork`**: Kiến trúc cơ bản với các lớp Fully Connected (Linear) và hàm kích hoạt ReLU.
- **`DuelingQNetwork`**: Một kiến trúc nâng cao hơn. Nó tách luồng tính toán bên trong mạng thành 2 phần: 
  - *Value Stream:* Đánh giá xem tình hình ngã tư hiện tại là tốt hay xấu.
  - *Advantage Stream:* Đánh giá xem chọn pha đèn A thì lợi hơn pha đèn B bao nhiêu.
  *(Giúp AI học nhanh hơn trong bài toán đèn giao thông).*

### 2. `memory.py` (Bộ nhớ - Experience Replay)
File này đóng vai trò là "Vùng ký ức" của AI.
- Thay vì học xong chữ nào quên chữ đó, AI sẽ lưu lại tất cả các bước đi trong quá khứ dưới dạng một bản ghi (Transition): `(State, Action, Reward, Next_State, Done)`.
- Các bản ghi này được nhét vào một bộ nhớ đệm (Buffer).
- Khi tiến hành huấn luyện, AI sẽ **bốc ngẫu nhiên (sample)** một xấp ký ức từ bộ nhớ này ra để ôn lại. Kỹ thuật này giúp xóa bỏ sự dính líu về mặt thời gian giữa các bước đi liên tiếp, giúp AI không bị học "vẹt".

### 3. `dqn_agent.py` (Người điều hành - Agent)
Đây là file trung tâm, lắp ghép bộ não (`network`) và bộ nhớ (`memory`) lại với nhau để tạo ra thực thể ra quyết định. Nó thực thi các chức năng cốt lõi nhất của thuật toán DQN:
- **Quản lý Mạng:** Khởi tạo Mạng chính (`q_network` - để học) và Mạng mục tiêu (`target_network` - để giữ mục tiêu học được ổn định).
- **`select_action()`**: Chọn màu đèn. Áp dụng chiến thuật **Epsilon-Greedy**: Thi thoảng chọn bừa để khám phá chiến thuật mới (Explore), phần lớn thời gian sẽ chọn theo trí thông minh hiện có (Exploit).
- **`store()`**: Gửi ký ức mới vào `memory`.
- **`learn()`**: Hàm quan trọng nhất. Rút ký ức từ bộ nhớ, tính toán sự chênh lệch giữa "Dự đoán" và "Thực tế" (áp dụng phương trình Bellman), sau đó sử dụng Lan truyền ngược (Backpropagation) và Gradient Descent để cập nhật lại các dây nơ-ron trong bộ não cho thông minh hơn.

---

## 🔄 Luồng hoạt động tóm tắt (Ví dụ)
Bạn có thể hình dung cách AI làm việc cùng với Môi trường (SUMO) như sau:

1. **TrafficEnv (Mem 3)** báo cáo cho AI: *"Hàng chờ đang rất dài" (`State`)*.
2. **`dqn_agent.py`** dùng **`network.py`** để đoán xem nên bật đèn nào, quyết định: *"Bật đèn Xanh pha 1" (`Action`)*.
3. **TrafficEnv** báo cho **SUMO (Mem 1)** đổi đèn, xe chạy. Sau đó báo lại cho AI: *"Xe thoát được, đỡ kẹt hơn. Thưởng 10 điểm" (`Reward`)* và *"Tình trạng ngã tư bây giờ là..." (`Next_State`)*.
4. **`dqn_agent.py`** ra lệnh cho **`memory.py`**: *"Ghi nhớ lại tình huống vừa rồi nhé"*.
5. Cuối ngày, **`dqn_agent.py`** lôi một đống ký ức trong **`memory.py`** ra, nhét qua **`network.py`** để tự mắng mình *"Pha đó đoán ngu quá, lần sau phải giảm trọng số nơ-ron này xuống"* (`learn()`). Từ đó, AI ngày càng thông minh hơn.
