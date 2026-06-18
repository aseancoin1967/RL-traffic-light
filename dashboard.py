import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import os

# Cấu hình trang
st.set_page_config(page_title="AI Traffic Control Dashboard", page_icon="🚦", layout="wide")

# Tiêu đề chính
st.title("🚦 Báo Cáo Kết Quả Huấn Luyện AI Điều Khiển Đèn Giao Thông")
st.markdown("**Nhóm 14** - Bài Tập Lớn Cơ Sở Trí Tuệ Nhân Tạo (AIT2004)")
st.markdown("---")

# Định nghĩa đường dẫn file
TRAIN_LOG_PATH = "outputs/logs/train_log.csv"
EVAL_LOG_PATH = "outputs/logs/evaluation_results.csv"

# Hàm tải dữ liệu
@st.cache_data
def load_data(file_path):
    if os.path.exists(file_path):
        return pd.read_csv(file_path)
    return None

# --- TAB CONTROL ---
tab1, tab2 = st.tabs(["📊 Đánh Giá & So Sánh (Evaluation)", "📈 Quá Trình Huấn Luyện (Training)"])

with tab1:
    st.header("Kết Quả So Sánh: Dueling DQN vs Baseline (Fixed-Time)")
    eval_df = load_data(EVAL_LOG_PATH)
    
    if eval_df is not None:
        # Tính toán trung bình
        avg_dqn_reward = eval_df['dqn_reward'].mean()
        avg_dqn_wait = eval_df['dqn_wait'].mean()
        avg_baseline_reward = eval_df['baseline_reward'].mean()
        avg_baseline_wait = eval_df['baseline_wait'].mean()
        
        # Tính phần trăm cải thiện
        wait_reduction = ((avg_baseline_wait - avg_dqn_wait) / avg_baseline_wait) * 100
        reward_improvement = ((avg_dqn_reward - avg_baseline_reward) / abs(avg_baseline_reward)) * 100
        
        # --- METRIC CARDS ---
        col1, col2 = st.columns(2)
        with col1:
            st.metric(
                label="Tổng Thời Gian Chờ (Waiting Time)", 
                value=f"{avg_dqn_wait:.1f} s", 
                delta=f"-{wait_reduction:.1f}% (Giảm được ngần này so với Baseline!)",
                delta_color="inverse"
            )
        with col2:
            st.metric(
                label="Tổng Phần Thưởng (Reward)", 
                value=f"{avg_dqn_reward:.1f}", 
                delta=f"+{reward_improvement:.1f}%",
                delta_color="normal"
            )
            
        st.markdown("<br>", unsafe_allow_html=True)
        
        # --- BIỂU ĐỒ CỘT ---
        st.subheader("Biểu Đồ So Sánh Trực Quan")
        col_chart1, col_chart2 = st.columns(2)
        
        with col_chart1:
            # Biểu đồ Thời gian chờ
            fig_wait = go.Figure(data=[
                go.Bar(name='Baseline (30s cố định)', x=['Baseline'], y=[avg_baseline_wait], marker_color='indianred'),
                go.Bar(name='Dueling DQN (AI)', x=['DQN AI'], y=[avg_dqn_wait], marker_color='lightseagreen')
            ])
            fig_wait.update_layout(title_text='So sánh Tổng Thời Gian Chờ (Thấp hơn là tốt hơn)', yaxis_title='Giây (s)')
            st.plotly_chart(fig_wait, use_container_width=True)
            
        with col_chart2:
            # Biểu đồ Reward
            fig_reward = go.Figure(data=[
                go.Bar(name='Baseline (30s cố định)', x=['Baseline'], y=[avg_baseline_reward], marker_color='indianred'),
                go.Bar(name='Dueling DQN (AI)', x=['DQN AI'], y=[avg_dqn_reward], marker_color='lightseagreen')
            ])
            fig_reward.update_layout(title_text='So sánh Tổng Phần Thưởng (Cao hơn là tốt hơn)', yaxis_title='Reward')
            st.plotly_chart(fig_reward, use_container_width=True)
            
        # --- BẢNG DỮ LIỆU CHI TIẾT ---
        with st.expander("Xem bảng dữ liệu chi tiết từng Episode"):
            st.dataframe(eval_df, use_container_width=True)
    else:
        st.warning(f"Chưa tìm thấy file đánh giá tại: `{EVAL_LOG_PATH}`. Vui lòng chạy `python evaluate.py --sumo` trước.")

with tab2:
    st.header("Quá Trình Học Của Mô Hình (500 Episodes)")
    train_df = load_data(TRAIN_LOG_PATH)
    
    if train_df is not None:
        # Làm mịn dữ liệu (Smoothing) để dễ nhìn
        window_size = st.slider("Độ làm mịn biểu đồ (Rolling Window):", min_value=1, max_value=50, value=10)
        
        col_t1, col_t2 = st.columns(2)
        
        with col_t1:
            # Biểu đồ Reward
            fig_r = px.line(train_df, x='Episode', y='Total_Reward', title="Sự tiến bộ của Phần Thưởng (Reward)",
                            labels={'Total_Reward': 'Reward'}, color_discrete_sequence=['#00CC96'])
            # Thêm đường trend
            train_df['Reward_Smooth'] = train_df['Total_Reward'].rolling(window=window_size).mean()
            fig_r.add_scatter(x=train_df['Episode'], y=train_df['Reward_Smooth'], mode='lines', name=f'Trung bình ({window_size} ep)', line=dict(color='white'))
            st.plotly_chart(fig_r, use_container_width=True)
            
        with col_t2:
            # Biểu đồ Wait Time
            fig_w = px.line(train_df, x='Episode', y='Average_Waiting_Time', title="Sự giảm dần của Thời Gian Chờ",
                            labels={'Average_Waiting_Time': 'Avg Wait Time (s)'}, color_discrete_sequence=['#EF553B'])
            train_df['Wait_Smooth'] = train_df['Average_Waiting_Time'].rolling(window=window_size).mean()
            fig_w.add_scatter(x=train_df['Episode'], y=train_df['Wait_Smooth'], mode='lines', name=f'Trung bình ({window_size} ep)', line=dict(color='white'))
            st.plotly_chart(fig_w, use_container_width=True)
            
        col_t3, col_t4 = st.columns(2)
        
        with col_t3:
            # Biểu đồ Loss
            fig_l = px.line(train_df, x='Episode', y='Loss', title="Sự hội tụ của Mạng Nơ-ron (Loss)",
                            labels={'Loss': 'Huber Loss'}, color_discrete_sequence=['#AB63FA'], log_y=True)
            st.plotly_chart(fig_l, use_container_width=True)
            
        with col_t4:
            # Biểu đồ Epsilon
            fig_e = px.line(train_df, x='Episode', y='Epsilon', title="Chiến lược Khám phá (Epsilon Decay)",
                            labels={'Epsilon': 'Epsilon (Xác suất khám phá ngẫu nhiên)'}, color_discrete_sequence=['#FFA15A'])
            fig_e.update_layout(yaxis_range=[0, 1.1])
            st.plotly_chart(fig_e, use_container_width=True)
            
    else:
        st.warning(f"Chưa tìm thấy file training tại: `{TRAIN_LOG_PATH}`. Vui lòng chạy `python trainer/trainer.py --sumo` trước.")

st.markdown("---")
st.caption("🚀 Phát triển bằng Streamlit. Sử dụng Dueling Deep Q-Network để tối ưu hoá tín hiệu giao thông.")
