import glob
import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


PARETO_LOG_PATH = "outputs/logs/pareto_results.csv"
LEGACY_EVAL_LOG_PATH = "outputs/logs/evaluation_results.csv"
TRAIN_LOG_GLOB = "outputs/logs/train*.csv"

SCENARIO_LABELS = {
    "test_reversal": "Unseen reversal",
    "test_burst": "Unseen burst",
    "test_peak": "Unseen peak",
    "high": "High saturated",
    "low": "Low",
    "med": "Medium",
    "asym_ns": "Asym NS",
    "asym_ew": "Asym EW",
}


def load_csv(path):
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


def is_dqn_controller(name):
    return not (name.startswith("Fixed") or name == "MaxPress")


def scenario_label(name):
    return SCENARIO_LABELS.get(name, name)


def format_mean_std(row, metric, decimals=1):
    mean = row.get(f"{metric}_mean")
    std = row.get(f"{metric}_std")
    if pd.isna(mean):
        return "-"
    if pd.isna(std):
        return f"{mean:.{decimals}f}"
    return f"{mean:.{decimals}f} +/- {std:.{decimals}f}"


def build_selected_summary(df, selected_controller):
    dqn = df[df["controller"] == selected_controller].copy()
    maxp = df[df["controller"] == "MaxPress"].copy()
    if dqn.empty or maxp.empty:
        return pd.DataFrame()

    merged = dqn.merge(maxp, on="scenario", suffixes=("_dqn", "_maxp"))
    rows = []
    for _, r in merged.iterrows():
        throughput_ratio = (
            r["throughput_mean_dqn"] / r["throughput_mean_maxp"] * 100
            if r["throughput_mean_maxp"] else 0.0
        )
        wait_delta = r["wait_mean_dqn"] - r["wait_mean_maxp"]
        pass_gate = (
            throughput_ratio >= 95.0
            and r["wait_mean_dqn"] <= r["wait_mean_maxp"]
            and r["pending_end_mean_dqn"] <= r["pending_end_mean_maxp"] + 1e-9
        )
        rows.append({
            "scenario": scenario_label(r["scenario"]),
            "throughput": f"{r['throughput_mean_dqn']:.0f}",
            "maxpress_throughput": f"{r['throughput_mean_maxp']:.0f}",
            "throughput_vs_maxpress": f"{throughput_ratio:.1f}%",
            "wait": f"{r['wait_mean_dqn']:.2f}s",
            "maxpress_wait": f"{r['wait_mean_maxp']:.2f}s",
            "wait_delta": f"{wait_delta:+.2f}s",
            "pending": f"{r['pending_end_mean_dqn']:.0f}",
            "gate": "PASS" if pass_gate else "CHECK",
        })
    return pd.DataFrame(rows)


st.set_page_config(
    page_title="Traffic RL Pareto Dashboard",
    layout="wide",
)

st.title("Traffic Signal RL - Pareto Dashboard")
st.caption("Main view for eval_pareto.py: DQN variants vs Fixed20/30/40 and MaxPressure.")

tab_eval, tab_train, tab_legacy = st.tabs([
    "Pareto evaluation",
    "Training logs",
    "Legacy evaluation",
])

with tab_eval:
    pareto_df = load_csv(PARETO_LOG_PATH)
    if pareto_df is None:
        st.warning(f"No Pareto CSV found at `{PARETO_LOG_PATH}`.")
        st.code(
            ".\\venv\\Scripts\\python.exe eval_pareto.py --mode pareto "
            "--seeds 0 1 2 3 4 "
            "--scenarios test_reversal test_burst test_peak high "
            "--models w0=outputs/models/dqn_final.pth w010=outputs/models/w010/dqn_final.pth",
            language="powershell",
        )
    else:
        pareto_df["scenario_label"] = pareto_df["scenario"].map(scenario_label)
        pareto_df["controller_type"] = pareto_df["controller"].apply(
            lambda c: "DQN" if is_dqn_controller(c) else "Baseline"
        )

        dqn_controllers = [c for c in pareto_df["controller"].unique() if is_dqn_controller(c)]
        scenarios = list(pareto_df["scenario"].unique())

        left, right = st.columns([1, 1])
        with left:
            selected_controller = st.selectbox(
                "DQN model",
                dqn_controllers,
                index=0 if dqn_controllers else None,
            )
        with right:
            selected_scenario = st.selectbox(
                "Pareto scenario",
                scenarios,
                format_func=scenario_label,
            )

        if dqn_controllers:
            summary_df = build_selected_summary(pareto_df, selected_controller)
            st.subheader("Pre-registered gate vs MaxPressure")
            st.caption(
                "PASS means throughput >= 95% of MaxPressure, wait <= MaxPressure, "
                "and pending_end is not higher."
            )
            st.dataframe(summary_df, width="stretch", hide_index=True)

            metric_row = pareto_df[
                (pareto_df["controller"] == selected_controller)
                & (pareto_df["scenario"] == selected_scenario)
            ]
            maxp_row = pareto_df[
                (pareto_df["controller"] == "MaxPress")
                & (pareto_df["scenario"] == selected_scenario)
            ]
            if not metric_row.empty and not maxp_row.empty:
                d = metric_row.iloc[0]
                m = maxp_row.iloc[0]
                c1, c2, c3, c4 = st.columns(4)
                c1.metric(
                    "Throughput",
                    f"{d['throughput_mean']:.0f}",
                    f"{d['throughput_mean'] - m['throughput_mean']:+.0f} vs MaxPress",
                )
                c2.metric(
                    "Wait",
                    f"{d['wait_mean']:.2f}s",
                    f"{d['wait_mean'] - m['wait_mean']:+.2f}s vs MaxPress",
                    delta_color="inverse",
                )
                c3.metric(
                    "Switch rate",
                    f"{d['switch_rate_mean']:.1f}%",
                    f"{d['switch_rate_mean'] - m['switch_rate_mean']:+.1f} pp",
                    delta_color="inverse",
                )
                c4.metric(
                    "Max queue",
                    f"{d['max_queue_mean']:.0f}",
                    f"{d['max_queue_mean'] - m['max_queue_mean']:+.0f} vs MaxPress",
                    delta_color="inverse",
                )

        st.subheader("Pareto frontier")
        scenario_df = pareto_df[pareto_df["scenario"] == selected_scenario].copy()
        fig = px.scatter(
            scenario_df,
            x="wait_mean",
            y="throughput_mean",
            color="controller",
            symbol="controller_type",
            size="max_queue_mean",
            hover_data=[
                "throughput_std",
                "wait_std",
                "switch_rate_mean",
                "avg_phase_mean",
                "pending_end_mean",
            ],
            labels={
                "wait_mean": "Average wait (s, lower is better)",
                "throughput_mean": "Throughput (higher is better)",
                "max_queue_mean": "Max queue",
            },
            height=520,
        )
        fig.update_traces(marker=dict(line=dict(width=1, color="white")))
        fig.update_layout(template="plotly_white")
        st.plotly_chart(fig, width="stretch")

        st.subheader("Throughput and wait by scenario")
        if dqn_controllers:
            controllers_to_compare = [
                selected_controller,
                "MaxPress",
                "Fixed20",
                "Fixed30",
                "Fixed40",
            ]
        else:
            controllers_to_compare = ["MaxPress", "Fixed20", "Fixed30", "Fixed40"]
        compare_df = pareto_df[pareto_df["controller"].isin(controllers_to_compare)].copy()
        compare_df["scenario_label"] = compare_df["scenario"].map(scenario_label)

        fig2 = go.Figure()
        for ctrl in controllers_to_compare:
            sub = compare_df[compare_df["controller"] == ctrl]
            fig2.add_trace(go.Bar(
                name=f"{ctrl} throughput",
                x=sub["scenario_label"],
                y=sub["throughput_mean"],
            ))
        fig2.update_layout(
            barmode="group",
            height=390,
            yaxis_title="Throughput",
            template="plotly_white",
        )
        st.plotly_chart(fig2, width="stretch")

        fig3 = go.Figure()
        for ctrl in controllers_to_compare:
            sub = compare_df[compare_df["controller"] == ctrl]
            fig3.add_trace(go.Bar(
                name=f"{ctrl} wait",
                x=sub["scenario_label"],
                y=sub["wait_mean"],
            ))
        fig3.update_layout(
            barmode="group",
            height=390,
            yaxis_title="Average wait (s)",
            template="plotly_white",
        )
        st.plotly_chart(fig3, width="stretch")

        with st.expander("Raw Pareto CSV"):
            st.dataframe(pareto_df, width="stretch")

with tab_train:
    train_logs = sorted(glob.glob(TRAIN_LOG_GLOB))
    if not train_logs:
        st.warning("No training logs found under `outputs/logs/train*.csv`.")
    else:
        labels = [os.path.basename(p) for p in train_logs]
        selected_log = st.selectbox("Training log", train_logs, format_func=os.path.basename)
        train_df = load_csv(selected_log)
        st.caption(f"Loaded `{selected_log}`")

        if train_df is not None:
            c1, c2, c3 = st.columns(3)
            c1.metric("Episodes", f"{len(train_df)}")
            if "Total_Reward" in train_df:
                c2.metric("Last reward", f"{train_df['Total_Reward'].iloc[-1]:.2f}")
            if "Average_Waiting_Time" in train_df:
                c3.metric("Last avg wait", f"{train_df['Average_Waiting_Time'].iloc[-1]:.2f}s")

            smooth = st.slider("Rolling window", 1, 50, 10)
            plot_df = train_df.copy()
            if "Total_Reward" in plot_df:
                plot_df["Reward_Smooth"] = plot_df["Total_Reward"].rolling(smooth).mean()
                fig_r = px.line(
                    plot_df,
                    x="Episode",
                    y=["Total_Reward", "Reward_Smooth"],
                    title="Reward during training",
                    height=360,
                )
                st.plotly_chart(fig_r, width="stretch")

            if "Average_Waiting_Time" in plot_df:
                plot_df["Wait_Smooth"] = plot_df["Average_Waiting_Time"].rolling(smooth).mean()
                fig_w = px.line(
                    plot_df,
                    x="Episode",
                    y=["Average_Waiting_Time", "Wait_Smooth"],
                    title="Average wait during training",
                    height=360,
                )
                st.plotly_chart(fig_w, width="stretch")

            if "Scenario" in plot_df.columns:
                st.subheader("Training scenario distribution")
                counts = plot_df["Scenario"].value_counts().reset_index()
                counts.columns = ["scenario", "episodes"]
                st.plotly_chart(px.pie(counts, names="scenario", values="episodes"), width="stretch")

            with st.expander("Raw training log"):
                st.dataframe(train_df, width="stretch")

with tab_legacy:
    legacy_df = load_csv(LEGACY_EVAL_LOG_PATH)
    st.caption(
        "`evaluate.py` is the older DQN-vs-Fixed30 view. "
        "Use the Pareto tab for the current research result."
    )
    if legacy_df is None:
        st.info(f"No legacy CSV found at `{LEGACY_EVAL_LOG_PATH}`.")
    else:
        st.dataframe(legacy_df, width="stretch")
