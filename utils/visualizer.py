"""
visualizer.py — Đọc CSV log và vẽ biểu đồ so sánh hiệu quả mô hình.

Bao gồm:
    - Learning Curve (reward & avg wait theo episode)
    - Bar chart so sánh Baseline vs DQN
Owner: Member 3
"""

# --- Imports ---
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional


# Thiết lập style chung cho biểu đồ
sns.set_theme(style='whitegrid', palette='muted', font_scale=1.1)


def plot_learning_curve(
    csv_path: str,
    save_dir: str,
    show: bool = False
) -> None:
    """
    Vẽ Learning Curve từ file CSV training log.

    Tạo 2 subplot:
        - Subplot 1: Total Reward theo Episode
        - Subplot 2: Average Waiting Time theo Episode

    Tham số:
        csv_path (str): Đường dẫn file CSV training log.
        save_dir (str): Thư mục lưu file PNG đầu ra.
        show (bool): True để hiện biểu đồ trên màn hình.
    """
    if not os.path.exists(csv_path):
        print(f"[WARN] Khong tim thay file log: {csv_path}")
        return

    df = pd.read_csv(csv_path)

    if df.empty:
        print("[WARN] File log rong, khong co du lieu de ve.")
        return

    os.makedirs(save_dir, exist_ok=True)

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    fig.suptitle('DQN Training — Learning Curve', fontsize=16, fontweight='bold')

    # --- Subplot 1: Total Reward ---
    axes[0].plot(
        df['Episode'], df['Total_Reward'],
        color='#2196F3', linewidth=1.5, alpha=0.7, label='Reward'
    )
    # Đường trung bình trượt (moving average) nếu đủ dữ liệu
    if len(df) >= 5:
        ma = df['Total_Reward'].rolling(window=5, min_periods=1).mean()
        axes[0].plot(
            df['Episode'], ma,
            color='#F44336', linewidth=2, label='MA-5'
        )
    axes[0].set_ylabel('Total Reward')
    axes[0].legend(loc='upper left')
    axes[0].set_title('Reward per Episode')

    # --- Subplot 2: Average Waiting Time ---
    axes[1].plot(
        df['Episode'], df['Average_Waiting_Time'],
        color='#FF9800', linewidth=1.5, alpha=0.7, label='Avg Wait'
    )
    if len(df) >= 5:
        ma_wait = df['Average_Waiting_Time'].rolling(window=5, min_periods=1).mean()
        axes[1].plot(
            df['Episode'], ma_wait,
            color='#4CAF50', linewidth=2, label='MA-5'
        )
    axes[1].set_xlabel('Episode')
    axes[1].set_ylabel('Avg Waiting Time (s)')
    axes[1].legend(loc='upper left')
    axes[1].set_title('Average Waiting Time per Episode')

    plt.tight_layout()

    save_path = os.path.join(save_dir, 'learning_curve.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"[PLOT] Learning curve da luu tai: {save_path}")

    if show:
        plt.show()
    plt.close(fig)


def plot_comparison_bar(
    train_csv: str,
    baseline_csv: str,
    save_dir: str,
    show: bool = False
) -> None:
    """
    Vẽ biểu đồ cột so sánh Baseline vs DQN.

    So sánh 2 chỉ số:
        - Average Waiting Time
        - Total Reward (trung bình)

    Tham số:
        train_csv (str): Đường dẫn file CSV training log.
        baseline_csv (str): Đường dẫn file CSV baseline log.
        save_dir (str): Thư mục lưu file PNG đầu ra.
        show (bool): True để hiện biểu đồ trên màn hình.
    """
    if not os.path.exists(train_csv):
        print(f"[WARN] Khong tim thay training log: {train_csv}")
        return
    if not os.path.exists(baseline_csv):
        print(f"[WARN] Khong tim thay baseline log: {baseline_csv}")
        return

    df_train = pd.read_csv(train_csv)
    df_baseline = pd.read_csv(baseline_csv)

    if df_train.empty or df_baseline.empty:
        print("[WARN] File log rong, khong co du lieu de so sanh.")
        return

    os.makedirs(save_dir, exist_ok=True)

    # Tính giá trị trung bình từ N episode cuối cùng (hoặc toàn bộ nếu ít)
    last_n = min(10, len(df_train))
    dqn_avg_wait = df_train['Average_Waiting_Time'].tail(last_n).mean()
    dqn_avg_reward = df_train['Total_Reward'].tail(last_n).mean()

    baseline_avg_wait = df_baseline['Average_Waiting_Time'].mean()

    # --- Figure với 2 subplot ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle('Baseline (Fixed-Time) vs DQN Agent', fontsize=16, fontweight='bold')

    # Bar chart 1: Average Waiting Time
    methods = ['Baseline', 'DQN']
    wait_values = [baseline_avg_wait, dqn_avg_wait]
    colors_wait = ['#FF7043', '#42A5F5']

    bars1 = axes[0].bar(methods, wait_values, color=colors_wait, width=0.5, edgecolor='white')
    axes[0].set_ylabel('Avg Waiting Time (s)')
    axes[0].set_title('Average Waiting Time')
    # Ghi giá trị lên đầu cột
    for bar, val in zip(bars1, wait_values):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
            f'{val:.2f}', ha='center', va='bottom', fontweight='bold'
        )

    # Bar chart 2: Total Reward (chỉ DQN vì baseline không có reward agent)
    axes[1].bar(
        ['DQN (last 10 eps)'], [dqn_avg_reward],
        color='#66BB6A', width=0.3, edgecolor='white'
    )
    axes[1].set_ylabel('Avg Total Reward')
    axes[1].set_title('Average Reward (DQN)')
    axes[1].text(
        0, dqn_avg_reward + 0.5,
        f'{dqn_avg_reward:.2f}', ha='center', va='bottom', fontweight='bold'
    )

    plt.tight_layout()

    save_path = os.path.join(save_dir, 'comparison_bar.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"[PLOT] Bieu do so sanh da luu tai: {save_path}")

    if show:
        plt.show()
    plt.close(fig)


def plot_epsilon_decay(
    csv_path: str,
    save_dir: str,
    show: bool = False
) -> None:
    """
    Vẽ biểu đồ Epsilon Decay qua các episode.

    Tham số:
        csv_path (str): Đường dẫn file CSV training log.
        save_dir (str): Thư mục lưu file PNG đầu ra.
        show (bool): True để hiện biểu đồ.
    """
    if not os.path.exists(csv_path):
        print(f"[WARN] Khong tim thay file log: {csv_path}")
        return

    df = pd.read_csv(csv_path)
    if df.empty or 'Epsilon' not in df.columns:
        print("[WARN] Khong tim thay cot Epsilon trong log.")
        return

    os.makedirs(save_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(df['Episode'], df['Epsilon'], color='#AB47BC', linewidth=2)
    ax.set_xlabel('Episode')
    ax.set_ylabel('Epsilon')
    ax.set_title('Epsilon Decay over Training', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 1.05)

    plt.tight_layout()

    save_path = os.path.join(save_dir, 'epsilon_decay.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"[PLOT] Epsilon decay da luu tai: {save_path}")

    if show:
        plt.show()
    plt.close(fig)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Ve bieu do tu file log")
    parser.add_argument("--train", type=str, default="outputs/logs/train_log.csv")
    parser.add_argument("--baseline", type=str, default="outputs/logs/baseline_log.csv")
    parser.add_argument("--save_dir", type=str, default="outputs/plots")
    args = parser.parse_args()

    print("Dang tao bieu do...")
    plot_learning_curve(args.train, args.save_dir, show=False)
    plot_comparison_bar(args.train, args.baseline, args.save_dir, show=False)
    plot_epsilon_decay(args.train, args.save_dir, show=False)
    print("Hoan thanh! Xem thu muc:", args.save_dir)
