# Các Ý Tưởng Sáng Tạo Nâng Cấp DQN Agent

> **Người phụ trách:** Member 2
> **Mục đích:** Các gợi ý nâng cấp kỹ thuật và học thuật để làm nổi bật báo cáo BTL và ghi điểm cao (A+) với giảng viên. Cân nhắc thời gian và năng lực để chọn triển khai các tính năng phù hợp.
> **Cập nhật:** 2026-06-17

---

## 🌟 Mức 1: "Quick Wins" (Dễ làm, ~10-15 phút)

Những tính năng nhỏ nhưng mang lại sự chuyên nghiệp và minh bạch cao cho project.

### 1. Lưu Checkpoint Thông Minh Hơn (Rolling Average)
- **Tình trạng:** Khá dễ làm.
- **Mô tả:** Hiện tại `dqn_best.pth` được lưu ngay khi một episode phá kỷ lục `total_reward`. Tuy nhiên, đôi khi đặc điểm random của môi trường khiến Agent "ăn may" trong 1 episode đó chứ không phải do nó đã thông minh lên.
- **Triển khai:** Trong `trainer/trainer.py`, thay vì so sánh reward đơn lẻ, hãy tính điểm trung bình (Rolling Average) của 10 episodes gần nhất. Chỉ lưu best model khi điểm trung bình này đạt kỷ lục mới.

### 2. Thêm Log Epsilon vào TensorBoard Episode
- **Tình trạng:** Rất dễ, 5 phút.
- **Mô tả:** Hiện `dqn_agent.log_episode()` đã log epsilon theo episode. Cần đảm bảo trainer luôn gọi hàm này sau mỗi episode.
- **Triển khai:** Kiểm tra `trainer.py` có gọi `agent.log_episode(ep, total_reward, total_wait)` không.

---

## 🔥 Mức 2: Nâng cấp Thuật toán AI (Ghi điểm học thuật mạnh)

Cải tiến trực tiếp vào kiến trúc của DQN, giúp mô hình hội tụ nhanh hơn, ổn định hơn và thể hiện sự hiểu biết sâu sắc về Deep Learning.

### 1. Double DQN (DDQN) ⭐ KHUYẾN NGHỊ
- **Vấn đề:** Standard DQN thường mắc phải lỗi **Overestimation**, tức là mạng nơ-ron luôn có xu hướng đánh giá các trạng thái (states) cao hơn giá trị thực tế của chúng.
- **Giải pháp:** Tách biệt việc "chọn hành động tốt nhất" và "đánh giá giá trị của hành động đó".
- **Triển khai:** Trong hàm `learn()` của `dqn_agent.py`, thay đổi dòng tính `q_next`:
  ```python
  # Standard DQN (Hiện tại — dqn_agent.py dòng 253)
  q_next = self.target_network(next_states).max(dim=1).values

  # Double DQN (Chỉ cần thay thành)
  best_actions = self.q_network(next_states).argmax(dim=1, keepdim=True)
  q_next = self.target_network(next_states).gather(1, best_actions).squeeze(1)
  ```
- **Độ phức tạp:** ⭐ Rất thấp — chỉ 2 dòng code, không cần sửa gì khác.

### 2. Cập nhật mục tiêu mềm (Soft Target Update - Polyak Averaging)
- **Vấn đề:** Thay thế toàn bộ trọng số `target_network` bằng `q_network` mỗi `TARGET_UPDATE_FREQ` episodes (Hard Update) có thể gây dao động mạnh trong đồ thị Loss.
- **Giải pháp:** Cập nhật dần dần trọng số sau mỗi bước (Step) thay vì chờ hết N episodes.
- **Triển khai:** Thêm method `_soft_update_target(tau=0.005)` trong `dqn_agent.py`:
  ```python
  def _soft_update_target(self, tau: float = 0.005) -> None:
      """Polyak averaging: θ_target = τ·θ_q + (1-τ)·θ_target"""
      for q_param, target_param in zip(
          self.q_network.parameters(), self.target_network.parameters()
      ):
          target_param.data.copy_(tau * q_param.data + (1 - tau) * target_param.data)
  ```
  Gọi `_soft_update_target()` ở cuối mỗi lần `learn()` thay cho `update_target_network_if_needed()`.
- **Độ phức tạp:** ⭐⭐ Thấp — ~10 dòng code, cần điều chỉnh trainer.py.

---

## 🚀 Mức 3: Tối ưu Hệ thống Huấn luyện (Kỹ năng Kỹ sư Phần Mềm)

Làm cho quy trình train linh hoạt, chuyên nghiệp như các project thực tế.

### 1. Learning Rate Scheduler (Giảm dần tốc độ học)
- **Mô tả:** Khi mới train, model cần học nhanh (`lr = 1e-4`). Nhưng khi mô hình đã gần hội tụ, tốc độ học cao sẽ làm nó "nhảy" qua mất điểm tối ưu. Cần giảm dần LR theo thời gian.
- **Triển khai:** Trong `__init__` của `DQNAgent`, thêm scheduler:
  ```python
  # Sau khi khởi tạo optimizer
  self.scheduler = torch.optim.lr_scheduler.StepLR(
      self.optimizer, step_size=100, gamma=0.5
  )
  # Gọi self.scheduler.step() cuối mỗi episode trong trainer.py
  ```
- **Độ phức tạp:** ⭐⭐ Thấp.

### 2. Quản lý Tham Số Nâng Cao (CLI Arguments)
- **Mô tả:** Thay vì phải mở `config.py` ra sửa từng dòng mỗi khi muốn đổi `BATCH_SIZE` hay `GAMMA`, hãy làm cho chúng có thể truyền vào qua dòng lệnh.
- **Triển khai:** Mở rộng `argparse` trong `trainer/trainer.py`:
  ```bash
  python trainer/trainer.py --sumo --episodes 1000 --lr 0.0005 --ddqn
  ```
- **Độ phức tạp:** ⭐⭐ Thấp — thêm vào argparse của trainer.

---

## 🏆 Mức 4: Kỹ thuật Siêu Nâng Cao (Thách thức lớn)

Nếu áp dụng thành công kỹ thuật này, hệ thống sẽ tiệm cận với chuẩn của các bài báo khoa học.

### 1. Prioritized Experience Replay (PER)
- **Vấn đề:** Hiện tại `memory.py` lấy ra ngẫu nhiên (Uniform) các transition. Tuy nhiên, có những kinh nghiệm "quý giá" (ví dụ: mô hình dự đoán sai trầm trọng — TD Error lớn) đáng lẽ phải được ưu tiên học lại nhiều lần.
- **Giải pháp:** Sử dụng cấu trúc dữ liệu `SumTree` để lấy mẫu dựa trên trọng số ưu tiên là mức độ sai số (TD Error).
- **Triển khai:** Cần code lại toàn bộ `memory.py` với `SumTree`, điều chỉnh Loss (Importance Sampling weights), cập nhật priorities sau `learn()`.
- **Độ phức tạp:** ⭐⭐⭐⭐⭐ Rất cao. Ước tính 2-4 giờ + testing.

### 2. N-Step Returns
- **Mô tả:** Thay vì chỉ nhìn 1 bước tiếp theo, tính accumulated reward cho N bước trước khi bootstrap từ target network.
- **Công thức:** `G_t = r_t + γ·r_{t+1} + γ²·r_{t+2} + ... + γ^N·Q_target(s_{t+N})`
- **Lợi ích:** Giúp agent học nhanh hơn trong giai đoạn đầu (nhiều signal) nhưng vẫn ổn định.
- **Độ phức tạp:** ⭐⭐⭐ Trung bình.

---

## 📋 Bảng so sánh nhanh

| Nâng cấp | Độ khó | Thời gian | Ghi điểm học thuật |
|---|---|---|---|
| Rolling Average Checkpoint | ⭐ | 10 phút | Thấp |
| **Double DQN** | ⭐ | 15 phút | **Cao** |
| Soft Target Update | ⭐⭐ | 30 phút | Trung bình |
| LR Scheduler | ⭐⭐ | 20 phút | Trung bình |
| CLI Arguments | ⭐⭐ | 30 phút | Thấp |
| N-Step Returns | ⭐⭐⭐ | 2 giờ | Cao |
| Prioritized Replay | ⭐⭐⭐⭐⭐ | 3-4 giờ | Rất cao |

> **Khuyến nghị nộp bài:** Triển khai **Double DQN** (dễ nhất, ghi điểm cao nhất) + **Rolling Average Checkpoint** để nâng chất lượng báo cáo lên đáng kể với effort tối thiểu.
