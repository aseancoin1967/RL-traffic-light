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

# Đường dẫn file
TRAIN_LOG_PATH = "outputs/logs/train_log.csv"
EVAL_LOG_PATH  = "outputs/logs/evaluation_results.csv"

# Màu sắc theo kịch bản
SCENARIO_COLORS = {"low": "#00CC96", "med": "#FFA15A", "high": "#EF553B"}
SCENARIO_LABELS = {"low": "Đường Vắng (~240 xe/h)", "med": "Trung Bình (~600 xe/h)", "high": "Tắc Nghẽn (~1800 xe/h)"}

@st.cache_data
def load_data(path):
    if os.path.exists(path):
        return pd.read_csv(path)
    return None

# --- TABS ---
tab1, tab2 = st.tabs(["📊 Đánh Giá & So Sánh (Evaluation)", "📈 Quá Trình Huấn Luyện (Training)"])

# ============================================================
# TAB 1 — EVALUATION (Grouped Bar Chart đa kịch bản)
# ============================================================
with tab1:
    st.header("Kết Quả So Sánh: Dueling DQN vs Baseline (Fixed-Time)")
    eval_df = load_data(EVAL_LOG_PATH)

    if eval_df is not None:
        # Kiểm tra xem file có cột 'scenario' không (format mới multi-scenario)
        if "scenario" in eval_df.columns:
            scenarios = eval_df["scenario"].tolist()

            # --- METRIC CARDS tổng hợp ---
            avg_wait_dqn  = eval_df["dqn_wait"].mean()
            avg_wait_base = eval_df["baseline_wait"].mean()
            avg_rew_dqn   = eval_df["dqn_reward"].mean()
            avg_rew_base  = eval_df["baseline_reward"].mean()
            wait_reduction   = ((avg_wait_base - avg_wait_dqn) / avg_wait_base * 100) if avg_wait_base != 0 else 0
            reward_improvement = ((avg_rew_dqn - avg_rew_base) / abs(avg_rew_base) * 100) if avg_rew_base != 0 else 0

            col1, col2 = st.columns(2)
            with col1:
                st.metric("🏆 Cải thiện Reward (Trung bình)", f"{avg_rew_dqn:.3f}",
                          delta=f"+{reward_improvement:.1f}% so với Baseline")
            with col2:
                st.metric("⏱ Giảm Thời Gian Chờ (Trung bình)", f"{avg_wait_dqn:.0f}s",
                          delta=f"-{wait_reduction:.1f}% so với Baseline", delta_color="inverse")
                          
            # --- HIGH SCENARIO SPECIFIC METRICS ---
            st.markdown("### 🛑 Kịch bản Tắc Nghẽn (HIGH - 4000 xe/h)")
            high_df = eval_df[eval_df["scenario"] == "high"]
            if not high_df.empty:
                high_thru_dqn = float(high_df["dqn_throughput"].iloc[0])
                high_thru_base = float(high_df["baseline_throughput"].iloc[0])
                high_maxq_dqn = float(high_df["dqn_max_queue"].iloc[0])
                high_maxq_base = float(high_df["baseline_max_queue"].iloc[0])
                
                thru_diff = high_thru_dqn - high_thru_base
                maxq_diff = high_maxq_base - high_maxq_dqn
                
                col3, col4 = st.columns(2)
                with col3:
                    st.metric("🚗 Throughput (Số xe thoát được)", f"{int(high_thru_dqn)} xe",
                              delta=f"{'+' if thru_diff >= 0 else ''}{int(thru_diff)} xe so với Baseline")
                with col4:
                    st.metric("🛣️ Max Queue (Hàng đợi lớn nhất)", f"{int(high_maxq_dqn)} xe",
                              delta=f"-{int(maxq_diff)} xe so với Baseline", delta_color="inverse")
            
            # --- Embed Queue History Plot ---
            plot_path = "outputs/plots/queue_over_time_high.png"
            if os.path.exists(plot_path):
                st.image(plot_path, caption="Tiến trình xả hàng đợi tại kịch bản High", use_container_width=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # --- GROUPED BAR CHART: Reward theo kịch bản ---
            st.subheader("So Sánh Reward theo Kịch Bản (Cao hơn là tốt hơn)")
            fig_r = go.Figure()
            fig_r.add_trace(go.Bar(
                name="Dueling DQN (AI)", x=scenarios,
                y=eval_df["dqn_reward"].tolist(),
                marker_color="#00CC96",
                text=[f"{v:.3f}" for v in eval_df["dqn_reward"]],
                textposition="outside"
            ))
            fig_r.add_trace(go.Bar(
                name="Baseline (Cố định 30s)", x=scenarios,
                y=eval_df["baseline_reward"].tolist(),
                marker_color="#EF553B",
                text=[f"{v:.3f}" for v in eval_df["baseline_reward"]],
                textposition="outside"
            ))
            fig_r.update_layout(
                barmode="group", template="plotly_dark",
                xaxis_title="Kịch bản", yaxis_title="Avg Reward (normalized)",
                legend=dict(orientation="h", y=1.12),
                height=420
            )
            st.plotly_chart(fig_r, width="stretch")

            # --- GROUPED BAR CHART: Waiting Time theo kịch bản ---
            st.subheader("So Sánh Thời Gian Chờ theo Kịch Bản (Thấp hơn là tốt hơn)")
            fig_w = go.Figure()
            fig_w.add_trace(go.Bar(
                name="Dueling DQN (AI)", x=scenarios,
                y=eval_df["dqn_wait"].tolist(),
                marker_color="#636EFA",
                text=[f"{v:.0f}s" for v in eval_df["dqn_wait"]],
                textposition="outside"
            ))
            fig_w.add_trace(go.Bar(
                name="Baseline (Cố định 30s)", x=scenarios,
                y=eval_df["baseline_wait"].tolist(),
                marker_color="#FFA15A",
                text=[f"{v:.0f}s" for v in eval_df["baseline_wait"]],
                textposition="outside"
            ))
            fig_w.update_layout(
                barmode="group", template="plotly_dark",
                xaxis_title="Kịch bản", yaxis_title="Avg Waiting Time (giây)",
                legend=dict(orientation="h", y=1.12),
                height=420
            )
            st.plotly_chart(fig_w, width="stretch")

            # --- BẢNG CHI TIẾT ---
            st.subheader("Bảng So Sánh Chi Tiết")
            display_df = eval_df.copy()
            if "dqn_throughput" in display_df.columns:
                display_df.columns = ["Kịch bản", "DQN Reward", "DQN Wait (s)", "DQN Thru", "DQN MaxQ",
                                       "Base Reward", "Base Wait (s)", "Base Thru", "Base MaxQ",
                                       "Cải thiện Reward (%)", "Giảm Wait (%)"]
            else:
                display_df.columns = ["Kịch bản", "DQN Reward", "DQN Wait (s)",
                                       "Base Reward", "Base Wait (s)",
                                       "Cải thiện Reward (%)", "Giảm Wait (%)"]
            st.dataframe(display_df, width="stretch")

        else:
            # Format cũ (1 kịch bản) — backward compatible
            avg_dqn_r = eval_df["dqn_reward"].mean()
            avg_dqn_w = eval_df["dqn_wait"].mean()
            avg_base_r = eval_df["baseline_reward"].mean()
            avg_base_w = eval_df["baseline_wait"].mean()
            st.metric("DQN Reward", f"{avg_dqn_r:.2f}")
            st.metric("DQN Wait", f"{avg_dqn_w:.1f}s")
            with st.expander("Xem chi tiết"):
                st.dataframe(eval_df, width="stretch")
    else:
        st.warning(f"Chưa có dữ liệu đánh giá tại: `{EVAL_LOG_PATH}`")
        st.info("Sau khi train xong, hãy chạy: `python evaluate.py --sumo`")

# ============================================================
# TAB 2 — TRAINING (Reward + Loss + Epsilon, tô màu theo Scenario)
# ============================================================
with tab2:
    st.header("Quá Trình Học Của Mô Hình (Curriculum Training)")
    train_df = load_data(TRAIN_LOG_PATH)

    if train_df is not None:
        window_size = st.slider("Độ làm mịn biểu đồ (Rolling Window):", 1, 50, 10)

        has_scenario = "Scenario" in train_df.columns

        if has_scenario:
            st.info("✅ Log có cột **Scenario** — Hiển thị màu theo kịch bản curriculum")
            train_df["Scenario_label"] = train_df["Scenario"].map(SCENARIO_LABELS).fillna(train_df["Scenario"])

        col_t1, col_t2 = st.columns(2)

        with col_t1:
            train_df["Reward_Smooth"] = train_df["Total_Reward"].rolling(window=window_size).mean()
            if has_scenario:
                fig_r = px.scatter(train_df, x="Episode", y="Total_Reward",
                                   color="Scenario", color_discrete_map=SCENARIO_COLORS,
                                   title="Reward theo Episode (màu = kịch bản)",
                                   opacity=0.4, size_max=3)
                fig_r.add_scatter(x=train_df["Episode"], y=train_df["Reward_Smooth"],
                                  mode="lines", name=f"Trend ({window_size}ep)",
                                  line=dict(color="white", width=2))
            else:
                fig_r = px.line(train_df, x="Episode", y="Total_Reward",
                                title="Sự tiến bộ của Phần Thưởng (Reward)",
                                color_discrete_sequence=["#00CC96"])
                fig_r.add_scatter(x=train_df["Episode"], y=train_df["Reward_Smooth"],
                                  mode="lines", name=f"Trend ({window_size}ep)",
                                  line=dict(color="white"))
            fig_r.update_layout(template="plotly_dark")
            st.plotly_chart(fig_r, width="stretch")

        with col_t2:
            train_df["Wait_Smooth"] = train_df["Average_Waiting_Time"].rolling(window=window_size).mean()
            fig_w = px.line(train_df, x="Episode", y="Average_Waiting_Time",
                            title="Sự giảm dần của Thời Gian Chờ",
                            labels={"Average_Waiting_Time": "Avg Wait (s)"},
                            color_discrete_sequence=["#EF553B"])
            fig_w.add_scatter(x=train_df["Episode"], y=train_df["Wait_Smooth"],
                              mode="lines", name=f"Trend ({window_size}ep)",
                              line=dict(color="white"))
            fig_w.update_layout(template="plotly_dark")
            st.plotly_chart(fig_w, width="stretch")

        col_t3, col_t4 = st.columns(2)

        with col_t3:
            fig_l = px.line(train_df, x="Episode", y="Loss",
                            title="Sự hội tụ của Mạng Nơ-ron (Loss)",
                            labels={"Loss": "Huber Loss"},
                            color_discrete_sequence=["#AB63FA"], log_y=True)
            # Đánh dấu điểm chuyển Phase
            for phase_ep, label in [(151, "Phase 2"), (351, "Phase 3")]:
                if train_df["Episode"].max() >= phase_ep:
                    fig_l.add_vline(x=phase_ep, line_dash="dash", line_color="yellow",
                                    annotation_text=label, annotation_position="top right")
            fig_l.update_layout(template="plotly_dark")
            st.plotly_chart(fig_l, width="stretch")

        with col_t4:
            fig_e = px.line(train_df, x="Episode", y="Epsilon",
                            title="Chiến lược Khám phá (Epsilon Decay + Warm Restart)",
                            labels={"Epsilon": "Epsilon"},
                            color_discrete_sequence=["#FFA15A"])
            # Đánh dấu Warm Restart tại ep 351
            if train_df["Episode"].max() >= 351:
                fig_e.add_vline(x=351, line_dash="dash", line_color="#FFD700",
                                annotation_text="Warm Restart", annotation_position="top right")
            fig_e.update_layout(yaxis_range=[0, 1.1], template="plotly_dark")
            st.plotly_chart(fig_e, width="stretch")

        if has_scenario:
            st.subheader("Phân Bố Kịch Bản Training")
            sc_counts = train_df["Scenario"].value_counts().reset_index()
            sc_counts.columns = ["Kịch bản", "Số episodes"]
            fig_pie = px.pie(sc_counts, values="Số episodes", names="Kịch bản",
                             color="Kịch bản", color_discrete_map=SCENARIO_COLORS,
                             title="Tỷ lệ kịch bản đã học")
            fig_pie.update_layout(template="plotly_dark")
            st.plotly_chart(fig_pie, width="stretch")

    else:
        st.warning(f"Chưa có dữ liệu training tại: `{TRAIN_LOG_PATH}`")
        st.info("Hãy chạy: `python trainer/trainer.py --sumo`")

st.markdown("---")
st.caption("🚀 Phát triển bằng Streamlit · Dueling DQN + Curriculum Learning · Nhóm 14")
