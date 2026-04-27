"""
logger.py — Ghi lại lịch sử training và baseline vào file CSV.

Hỗ trợ ghi real-time (flush mỗi dòng) để tránh mất dữ liệu khi crash.
Owner: Member 3
"""

# --- Imports ---
import os
import csv
from typing import Optional


class CSVLogger:
    """
    Logger ghi dữ liệu training/baseline vào file CSV theo thời gian thực.

    Các cột mặc định cho training:
        Episode, Total_Reward, Average_Waiting_Time, Epsilon, Loss, Steps

    Các cột mặc định cho baseline:
        Step, Total_Queue, Total_Wait, Average_Waiting_Time
    """

    # Các header mặc định
    TRAIN_COLUMNS = [
        'Episode', 'Total_Reward', 'Average_Waiting_Time',
        'Epsilon', 'Loss', 'Steps'
    ]
    BASELINE_COLUMNS = [
        'Step', 'Total_Queue', 'Total_Wait', 'Average_Waiting_Time'
    ]

    def __init__(self, log_path: str, columns: Optional[list] = None, mode: str = 'train'):
        """
        Khởi tạo CSVLogger.

        Tham số:
            log_path (str): Đường dẫn file CSV đầu ra.
            columns (list, optional): Danh sách tên cột tùy chỉnh.
            mode (str): 'train' hoặc 'baseline' — quyết định header mặc định.
        """
        self.log_path = log_path
        self.mode = mode

        # Chọn header phù hợp
        if columns is not None:
            self.columns = columns
        elif mode == 'baseline':
            self.columns = self.BASELINE_COLUMNS
        else:
            self.columns = self.TRAIN_COLUMNS

        # Tạo thư mục cha nếu chưa có
        os.makedirs(os.path.dirname(log_path), exist_ok=True)

        # Mở file và ghi header
        self._file = open(log_path, mode='w', newline='', encoding='utf-8')
        self._writer = csv.DictWriter(self._file, fieldnames=self.columns)
        self._writer.writeheader()
        self._file.flush()

        self._row_count = 0

    def log(self, **kwargs):
        """
        Ghi một dòng dữ liệu vào CSV.

        Tham số:
            **kwargs: Các cặp key=value tương ứng với tên cột.
                      Ví dụ: log(Episode=1, Total_Reward=-50.3, ...)
        """
        # Chỉ ghi các cột đã khai báo, bỏ qua key thừa
        row = {col: kwargs.get(col, '') for col in self.columns}
        self._writer.writerow(row)
        self._file.flush()  # Flush ngay để tránh mất dữ liệu
        self._row_count += 1

    def close(self):
        """Đóng file CSV."""
        if self._file and not self._file.closed:
            self._file.close()

    @property
    def row_count(self) -> int:
        """Số dòng đã ghi (không tính header)."""
        return self._row_count

    def __enter__(self):
        """Hỗ trợ context manager (with statement)."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Tự động đóng file khi thoát context."""
        self.close()

    def __del__(self):
        """Đóng file khi object bị hủy."""
        self.close()
