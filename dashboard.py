from __future__ import annotations

import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from workforce_intelligence import AppConfig, WorkforceIntelligencePlatform


st.set_page_config(page_title="Workforce Intelligence Platform", layout="wide")
platform = WorkforceIntelligencePlatform(AppConfig())


@st.cache_data
def load_table(name: str) -> pd.DataFrame:
    return platform.read_sql(f"SELECT * FROM {name}")


sessions = load_table("module0_attendance_sessions")
employee_day = load_table("module1_employee_day")
employee_summary = load_table("module1_employee_summary")
site_summary = load_table("module1_site_summary")
overtime = load_table("module3_overtime_predictions")
attrition = load_table("module5_attrition_scores")
engagement = load_table("module6_engagement_scores")
anomalies = load_table("module7_anomalies")
fraud = load_table("module9_fraud_alerts")
forecasts = load_table("module8_forecasts")
clusters = load_table("module4_behavior_clusters")
shift_errors = load_table("module0_cleaned_punches")
shift_errors = shift_errors[shift_errors["HasShiftError"] == 1]

st.title("Workforce Intelligence Platform")

shift_error_rate = 100 * len(shift_errors) / max(1, len(load_table("module0_cleaned_punches")))
st.warning(f"ShiftError alert: {len(shift_errors):,} punches blocked by shift-not-found issues ({shift_error_rate:.2f}%).")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Employees", f"{sessions['EmployeeId'].nunique():,}")
col2.metric("Daily Sessions", f"{len(sessions):,}")
col3.metric("Avg Work Hours", f"{sessions['WorkHours'].mean():.2f}")
col4.metric("Anomaly Alerts", f"{int(anomalies['AnomalyFlag'].sum()):,}")

st.subheader("Attendance Heatmap")
site_filter = st.selectbox("DeviceName filter", ["ALL"] + sorted(sessions["SessionSite"].dropna().unique().tolist()))
heatmap_data = employee_day.copy()
if site_filter != "ALL":
    heatmap_data = heatmap_data[heatmap_data["SessionSite"] == site_filter]
heatmap_data["EmployeeId"] = heatmap_data["EmployeeId"].astype(str)
heatmap_chart = (
    alt.Chart(heatmap_data)
    .mark_rect()
    .encode(
        x=alt.X("monthdate(PunchDate):T", title="Date"),
        y=alt.Y("EmployeeId:N", sort="-x"),
        color=alt.Color("AttendanceFlag:Q", scale=alt.Scale(domain=[0, 1], range=["#f03b20", "#31a354"])),
        tooltip=["EmployeeId", "PunchDate", "AttendanceStatus", "SessionSite", "WorkHours"],
    )
    .properties(height=500)
)
st.altair_chart(heatmap_chart, use_container_width=True)

left, right = st.columns(2)

with left:
    st.subheader("Overtime Probability Leaderboard")
    leaderboard = overtime.sort_values("OvertimeProbability", ascending=False).head(20)
    st.dataframe(leaderboard[["EmployeeId", "PunchDate", "SessionSite", "OvertimeProbability", "PredictedOvertimeFlag"]], use_container_width=True)

    st.subheader("Attrition Risk Table")
    risk_cols = [col for col in attrition.columns if col.startswith("Probability_")]
    st.dataframe(
        attrition.sort_values(risk_cols[-1] if risk_cols else "EmployeeId", ascending=False).head(25),
        use_container_width=True,
    )

    st.subheader("Engagement Score Distribution")
    eng_chart = alt.Chart(engagement).mark_bar().encode(
        x=alt.X("EngagementBucket:N", sort=["Needs Attention", "Average", "Good", "Excellent"]),
        y="count()",
        color="ScoreQuality:N",
    )
    st.altair_chart(eng_chart, use_container_width=True)
    st.dataframe(engagement[["EmployeeId", "EngagementScore", "EngagementBucket", "ScoreQuality"]].sort_values("EngagementScore", ascending=False).head(20), use_container_width=True)

with right:
    st.subheader("Anomaly Feed")
    st.dataframe(
        anomalies[anomalies["AnomalyFlag"] == 1]
        .sort_values(["RiskLevel", "PunchDate"], ascending=[True, False])
        .head(30),
        use_container_width=True,
    )

    st.subheader("Fraud Feed")
    st.dataframe(fraud.sort_values(["RiskLevel", "AlertDate"], ascending=[True, False]).head(30), use_container_width=True)

    st.subheader("Forecast Chart")
    forecast_site = st.selectbox("Forecast site", sorted(forecasts["Site"].unique().tolist()), index=0)
    forecast_view = forecasts[forecasts["Site"] == forecast_site]
    forecast_chart = alt.Chart(forecast_view).mark_line(point=True).encode(
        x="ForecastDate:T",
        y="PredictedAttendance:Q",
        tooltip=["ForecastDate", "PredictedAttendance", "Lower95CI", "Upper95CI", "TrendComponent", "ActualAttendance"],
    )
    st.altair_chart(forecast_chart, use_container_width=True)

st.subheader("Behavior Cluster Scatter")
cluster_chart = alt.Chart(clusters).mark_circle(size=90).encode(
    x="PCA_X:Q",
    y="PCA_Y:Q",
    color="SegmentLabel:N",
    shape="PrimaryDevice:N",
    tooltip=["EmployeeId", "ClusterId", "SegmentLabel", "MobilePunchRatio", "MultiSiteFreq", "PrimaryDevice"],
)
st.altair_chart(cluster_chart, use_container_width=True)

st.subheader("Site KPIs")
st.dataframe(site_summary, use_container_width=True)
