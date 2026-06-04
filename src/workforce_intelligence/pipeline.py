from __future__ import annotations

import gc
import math
import os
import re
import sqlite3
from dataclasses import asdict
from pathlib import Path
from typing import Any

import faiss
import holidays
import numpy as np
import pandas as pd
import shap
from catboost import CatBoostClassifier
from prophet import Prophet
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import TimeSeriesSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from .config import AppConfig


SHIFT_ERROR_MESSAGE = "Shift not found in SaaS_Attendance_EmployeeShift"
MOBILE_SOURCE = "MOBILE"
VISIT_DIRECTIONS = {"VISIT-IN", "VISIT-OUT"}


def safe_div(numerator: float, denominator: float) -> float:
    if denominator in (0, 0.0) or pd.isna(denominator):
        return 0.0
    return float(numerator) / float(denominator)


def minutes_from_timestamp(series: pd.Series) -> pd.Series:
    ts = pd.to_datetime(series, errors="coerce")
    return ts.dt.hour * 60 + ts.dt.minute + (ts.dt.second / 60.0)


def hhmm_from_minutes(value: float) -> str | None:
    if pd.isna(value):
        return None
    total = int(round(float(value)))
    total = max(0, min(total, (24 * 60) - 1))
    return f"{total // 60:02d}:{total % 60:02d}"


def parse_hhmm(value: str) -> int:
    hour, minute = value.split(":", 1)
    return int(hour) * 60 + int(minute)


def minmax_scale(series: pd.Series, invert: bool = False) -> pd.Series:
    clean = series.astype(float).replace([np.inf, -np.inf], np.nan).fillna(series.astype(float).median())
    if clean.nunique(dropna=False) <= 1:
        result = pd.Series(1.0, index=clean.index)
    else:
        scaler = MinMaxScaler()
        result = pd.Series(scaler.fit_transform(clean.to_frame()).ravel(), index=clean.index)
    if invert:
        result = 1 - result
    return result.clip(0, 1)


def mode_or_default(series: pd.Series, default: str = "UNKNOWN") -> str:
    non_null = series.dropna()
    if non_null.empty:
        return default
    mode = non_null.mode()
    if mode.empty:
        return str(non_null.iloc[0])
    return str(mode.iloc[0])


def linear_slope(values: pd.Series) -> float:
    clean = values.astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    if len(clean) < 2:
        return 0.0
    x = np.arange(len(clean), dtype=float)
    slope, _ = np.polyfit(x, clean.to_numpy(), 1)
    return float(slope)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlambda / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def classify_site(site: str, config: AppConfig) -> str:
    if site in config.factory_sites:
        return "FACTORY_DEPOT"
    if site in config.office_sites:
        return "OFFICE"
    if site == "MOBILE":
        return "MOBILE"
    return "OTHER"


class WorkforceIntelligencePlatform:
    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or AppConfig()

    def get_connection(self) -> sqlite3.Connection:
        return sqlite3.connect(self.config.sqlite_path)

    def write_table(self, name: str, frame: pd.DataFrame, if_exists: str = "replace") -> None:
        with self.get_connection() as conn:
            frame.to_sql(name, conn, if_exists=if_exists, index=False)

    def read_table(self, name: str) -> pd.DataFrame:
        with self.get_connection() as conn:
            return pd.read_sql_query(f"SELECT * FROM {name}", conn, parse_dates=["PunchDate", "LoginTime", "LogoutTime", "ForecastDate", "AlertDate"],)

    def read_sql(self, query: str, params: tuple[Any, ...] | None = None) -> pd.DataFrame:
        with self.get_connection() as conn:
            return pd.read_sql_query(query, conn, params=params or ())

    def load_raw_data(self) -> pd.DataFrame:
        df = pd.read_excel(self.config.raw_data_path)
        df["PunchTime"] = pd.to_datetime(df["PunchTime"], errors="coerce")
        df["PunchDate"] = pd.to_datetime(df["PunchDate"], errors="coerce").dt.normalize()
        df["ProcessedDate"] = pd.to_datetime(df["ProcessedDate"], errors="coerce")
        df["CreatedDate"] = pd.to_datetime(df["CreatedDate"], errors="coerce")
        df["Direction"] = df["Direction"].astype("string").str.upper()
        df["PunchSource"] = df["PunchSource"].astype("string")
        df["DeviceName"] = df["DeviceName"].fillna("UNKNOWN")
        df["RawPayload"] = df["RawPayload"].astype("string")
        return df

    def run_module0(self) -> dict[str, Any]:
        raw = self.load_raw_data()
        original_rows = len(raw)
        exact_duplicates = int(raw.duplicated().sum())
        raw = raw.drop_duplicates().copy()

        duplicate_raw_punch_ids = int(raw["RawPunchId"].duplicated().sum())
        if duplicate_raw_punch_ids:
            raw = raw.sort_values(["RawPunchId", "CreatedDate", "PunchTime"]).drop_duplicates("RawPunchId", keep="first")

        null_employee_rows = int(raw["EmployeeId"].isna().sum())
        raw = raw[raw["EmployeeId"].notna()].copy()
        raw["EmployeeId"] = raw["EmployeeId"].astype(int)

        raw["HasShiftError"] = (raw["IsProcessed"] == 3) & (raw["ProcessingError"] == SHIFT_ERROR_MESSAGE)
        shift_error_punches_raw = int(raw["HasShiftError"].sum())
        raw["IsMobile"] = raw["PunchSource"].eq(MOBILE_SOURCE)
        raw["NormalizedPunchSource"] = np.where(raw["IsMobile"], "MOBILE", "DEVICE")
        raw["Direction"] = raw["Direction"].fillna("")
        raw["IsVisitPunch"] = raw["Direction"].isin(VISIT_DIRECTIONS)

        raw = raw.sort_values(["EmployeeId", "PunchTime", "RawPunchId"]).reset_index(drop=True)
        rapid_minutes = raw.groupby("EmployeeId")["PunchTime"].diff().dt.total_seconds().div(60)
        raw["RapidFireDeltaMinutes"] = rapid_minutes
        raw["RapidFireCollapsed"] = rapid_minutes.notna() & rapid_minutes.le(2)
        rapid_fire_removed = int(raw["RapidFireCollapsed"].sum())
        cleaned = raw[~raw["RapidFireCollapsed"]].copy()

        regular = cleaned[~cleaned["IsVisitPunch"]].copy()
        visit = cleaned[cleaned["IsVisitPunch"]].copy()

        site_counts = (
            regular.groupby(["EmployeeId", "PunchDate", "DeviceName"])
            .size()
            .reset_index(name="PunchCount")
            .sort_values(["EmployeeId", "PunchDate", "PunchCount", "DeviceName"], ascending=[True, True, False, True])
        )
        primary_site = (
            site_counts.drop_duplicates(["EmployeeId", "PunchDate"])[["EmployeeId", "PunchDate", "DeviceName"]]
            .rename(columns={"DeviceName": "SessionSite"})
        )

        daily_source_mix = (
            regular.groupby(["EmployeeId", "PunchDate"])["NormalizedPunchSource"]
            .nunique()
            .reset_index(name="UniquePunchSources")
        )
        daily_source_value = (
            regular.groupby(["EmployeeId", "PunchDate"])["NormalizedPunchSource"]
            .agg(lambda s: "MIXED" if s.nunique() > 1 else s.iloc[0])
            .reset_index(name="PunchSource")
        )

        sessions = (
            regular.groupby(["EmployeeId", "PunchDate"])
            .agg(
                LoginTime=("PunchTime", "min"),
                LogoutTime=("PunchTime", "max"),
                TotalPunches=("RawPunchId", "size"),
                WorkHours=("PunchTime", lambda s: round((s.max() - s.min()).total_seconds() / 3600.0, 2)),
                HasShiftError=("HasShiftError", "max"),
                DevicePunchCount=("IsMobile", lambda s: int((~s).sum())),
                MobilePunchCount=("IsMobile", "sum"),
            )
            .reset_index()
        )
        sessions = sessions.merge(primary_site, on=["EmployeeId", "PunchDate"], how="left")
        sessions = sessions.merge(daily_source_value, on=["EmployeeId", "PunchDate"], how="left")
        sessions = sessions.merge(daily_source_mix, on=["EmployeeId", "PunchDate"], how="left")
        sessions["SessionSite"] = sessions["SessionSite"].fillna("UNKNOWN")
        sessions["IsVisitPunch"] = False
        sessions["AttendanceStatus"] = np.where(sessions["TotalPunches"] == 1, "MISSING_PAIR", "COMPLETE")
        sessions.loc[sessions["AttendanceStatus"] == "MISSING_PAIR", "WorkHours"] = 0.0
        sessions["SiteType"] = sessions["SessionSite"].map(lambda x: classify_site(x, self.config))

        visit_summary = (
            visit.groupby(["EmployeeId", "PunchDate"])
            .agg(
                VisitPunchCount=("RawPunchId", "size"),
                VisitStartTime=("PunchTime", "min"),
                VisitEndTime=("PunchTime", "max"),
            )
            .reset_index()
        )

        validation = {
            "original_rows": original_rows,
            "exact_duplicates_removed": exact_duplicates,
            "duplicate_raw_punch_ids_guarded": duplicate_raw_punch_ids,
            "rapid_fire_removed": rapid_fire_removed,
            "null_employee_rows_removed": null_employee_rows,
            "unique_employees": int(cleaned["EmployeeId"].nunique()),
            "session_count": int(len(sessions)),
            "shift_error_punches": shift_error_punches_raw,
            "visit_punches": int(cleaned["IsVisitPunch"].sum()),
        }

        validation_df = pd.DataFrame(
            [{"metric": key, "value": value} for key, value in validation.items()]
        )

        self.write_table("module0_cleaned_punches", cleaned)
        self.write_table("module0_attendance_sessions", sessions)
        self.write_table("module0_visit_summary", visit_summary)
        self.write_table("module0_validation", validation_df)

        return {
            "cleaned_punches": cleaned,
            "sessions": sessions,
            "visit_summary": visit_summary,
            "validation": validation,
        }

    def validate_module0_checkpoint(self, validation: dict[str, Any]) -> None:
        employees_ok = validation["unique_employees"] == 282
        sessions_ok = 50800 <= validation["session_count"] <= 50950
        shift_ok = validation["shift_error_punches"] == 5453
        if not (employees_ok and sessions_ok and shift_ok):
            raise ValueError(f"Module 0 validation failed: {validation}")

    def _attendance_calendar(self, sessions: pd.DataFrame) -> pd.DataFrame:
        employees = pd.DataFrame({"EmployeeId": sorted(sessions["EmployeeId"].unique())})
        dates = pd.DataFrame(
            {"PunchDate": pd.date_range(sessions["PunchDate"].min(), sessions["PunchDate"].max(), freq="D")}
        )
        employees["key"] = 1
        dates["key"] = 1
        calendar = employees.merge(dates, on="key").drop(columns="key")
        return calendar

    def run_module1(self, cleaned_punches: pd.DataFrame, sessions: pd.DataFrame) -> dict[str, pd.DataFrame]:
        regular_punches = cleaned_punches[~cleaned_punches["IsVisitPunch"]].copy()
        session_daily = sessions.copy()
        session_daily["LoginMinutes"] = minutes_from_timestamp(session_daily["LoginTime"])
        session_daily["LogoutMinutes"] = minutes_from_timestamp(session_daily["LogoutTime"])

        shift_start = parse_hhmm(self.config.default_shift_start)
        shift_end = parse_hhmm(self.config.default_shift_end)

        session_daily["LateArrivalFlag"] = (
            (~session_daily["HasShiftError"]) & (session_daily["LoginMinutes"] > shift_start)
        )
        session_daily["EarlyDepartureFlag"] = (
            (~session_daily["HasShiftError"]) & (session_daily["LogoutMinutes"] < shift_end)
        )

        multisite = (
            regular_punches.groupby(["EmployeeId", "PunchDate"])["DeviceName"]
            .nunique()
            .reset_index(name="DistinctSites")
        )
        multisite["MultiSiteFlag"] = multisite["DistinctSites"] > 2
        session_daily = session_daily.merge(multisite, on=["EmployeeId", "PunchDate"], how="left")
        session_daily["DistinctSites"] = session_daily["DistinctSites"].fillna(1).astype(int)
        session_daily["MultiSiteFlag"] = session_daily["MultiSiteFlag"].fillna(False)

        calendar = self._attendance_calendar(session_daily)
        employee_day = calendar.merge(session_daily, on=["EmployeeId", "PunchDate"], how="left")
        employee_day["AttendanceFlag"] = employee_day["LoginTime"].notna().astype(int)
        employee_day["AttendanceStatus"] = employee_day["AttendanceStatus"].fillna("ABSENT")
        employee_day["HasShiftError"] = employee_day["HasShiftError"].fillna(False)
        employee_day["LateArrivalFlag"] = employee_day["LateArrivalFlag"].fillna(False)
        employee_day["EarlyDepartureFlag"] = employee_day["EarlyDepartureFlag"].fillna(False)
        employee_day["DistinctSites"] = employee_day["DistinctSites"].fillna(0).astype(int)
        employee_day["MultiSiteFlag"] = employee_day["MultiSiteFlag"].fillna(False)
        employee_day["PunchSource"] = employee_day["PunchSource"].fillna("NONE")
        employee_day["SessionSite"] = employee_day["SessionSite"].fillna("ABSENT")
        employee_day["WorkHours"] = employee_day["WorkHours"].fillna(0.0)
        employee_day["SiteType"] = employee_day["SiteType"].fillna("ABSENT")

        employee_day = employee_day.sort_values(["EmployeeId", "PunchDate"])
        employee_day["AbsentFlag"] = (employee_day["AttendanceFlag"] == 0).astype(int)
        employee_day["RollingAbsentRate4W"] = (
            employee_day.groupby("EmployeeId")["AbsentFlag"].transform(lambda s: s.rolling(28, min_periods=7).mean())
        )
        employee_day["RollingAbsentRate12W"] = (
            employee_day.groupby("EmployeeId")["AbsentFlag"].transform(lambda s: s.rolling(84, min_periods=14).mean())
        )
        employee_day["WeekStart"] = employee_day["PunchDate"] - pd.to_timedelta(employee_day["PunchDate"].dt.dayofweek, unit="D")
        employee_day["MonthStart"] = employee_day["PunchDate"].dt.to_period("M").dt.to_timestamp()

        employee_punch_metrics = (
            regular_punches.groupby("EmployeeId")
            .agg(
                TotalPunchRecords=("RawPunchId", "size"),
                ShiftErrorPunches=("HasShiftError", "sum"),
                MobilePunches=("IsMobile", "sum"),
                DevicePunches=("IsMobile", lambda s: int((~s).sum())),
            )
            .reset_index()
        )

        employee_summary = (
            employee_day.groupby("EmployeeId")
            .agg(
                PresentDays=("AttendanceFlag", "sum"),
                AbsentDays=("AbsentFlag", "sum"),
                AttendanceRate=("AttendanceFlag", "mean"),
                AvgWorkHours=("WorkHours", lambda s: round(s[s > 0].mean() if (s > 0).any() else 0.0, 2)),
                LateArrivalRate=("LateArrivalFlag", "mean"),
                EarlyDepartureRate=("EarlyDepartureFlag", "mean"),
                MultiSiteDays=("MultiSiteFlag", "sum"),
                AbsenteeismTrend4W=("RollingAbsentRate4W", "last"),
                AbsenteeismTrend12W=("RollingAbsentRate12W", "last"),
                PrimarySite=("SessionSite", lambda s: mode_or_default(s[s != "ABSENT"], "UNKNOWN")),
            )
            .reset_index()
        )
        employee_summary = employee_summary.merge(employee_punch_metrics, on="EmployeeId", how="left")
        employee_summary["ShiftErrorRatePct"] = (
            safe_div(1, 1) * 0.0
        )
        employee_summary["ShiftErrorRatePct"] = employee_summary.apply(
            lambda row: round(100 * safe_div(row["ShiftErrorPunches"], row["TotalPunchRecords"]), 2),
            axis=1,
        )
        employee_summary["MobileVsDeviceRatio"] = employee_summary.apply(
            lambda row: round(safe_div(row["MobilePunches"], row["DevicePunches"]), 4),
            axis=1,
        )
        employee_summary["AttendanceRatePct"] = (employee_summary["AttendanceRate"] * 100).round(2)
        employee_summary["LateArrivalRatePct"] = (employee_summary["LateArrivalRate"] * 100).round(2)
        employee_summary["EarlyDepartureRatePct"] = (employee_summary["EarlyDepartureRate"] * 100).round(2)
        employee_summary["EmployeeSiteRank"] = (
            employee_summary.groupby("PrimarySite")["AttendanceRatePct"].rank(method="dense", ascending=False).astype(int)
        )

        site_employee_counts = (
            session_daily.groupby("SessionSite")["EmployeeId"].nunique().reset_index(name="DistinctEmployees")
        )
        site_summary = (
            session_daily.groupby("SessionSite")
            .agg(
                AttendanceDays=("EmployeeId", "size"),
                AvgWorkHours=("WorkHours", "mean"),
                LateArrivalRate=("LateArrivalFlag", "mean"),
                EarlyDepartureRate=("EarlyDepartureFlag", "mean"),
                MultiSiteDays=("MultiSiteFlag", "sum"),
                ShiftErrorRatePct=("HasShiftError", "mean"),
            )
            .reset_index()
        )
        site_summary = site_summary.merge(site_employee_counts, on="SessionSite", how="left")
        day_count = max(1, employee_day["PunchDate"].nunique())
        site_summary["AttendanceRatePct"] = site_summary.apply(
            lambda row: round(100 * safe_div(row["AttendanceDays"], row["DistinctEmployees"] * day_count), 2),
            axis=1,
        )
        site_summary["LateArrivalRatePct"] = (site_summary["LateArrivalRate"] * 100).round(2)
        site_summary["EarlyDepartureRatePct"] = (site_summary["EarlyDepartureRate"] * 100).round(2)
        site_summary["ShiftErrorRatePct"] = (site_summary["ShiftErrorRatePct"] * 100).round(2)
        site_summary["AvgWorkHours"] = site_summary["AvgWorkHours"].round(2)

        period_summary = (
            employee_day.assign(Level="OVERALL", Site="OVERALL")
            .groupby(["Level", "Site", "WeekStart"])
            .agg(AttendanceCount=("AttendanceFlag", "sum"), AttendanceRate=("AttendanceFlag", "mean"))
            .reset_index()
        )
        monthly_summary = (
            employee_day.assign(Level="OVERALL", Site="OVERALL")
            .groupby(["Level", "Site", "MonthStart"])
            .agg(AttendanceCount=("AttendanceFlag", "sum"), AttendanceRate=("AttendanceFlag", "mean"))
            .reset_index()
        )
        site_daily_summary = (
            session_daily.groupby(["PunchDate", "SessionSite"])
            .agg(
                AttendanceCount=("EmployeeId", "nunique"),
                AvgWorkHours=("WorkHours", "mean"),
                ShiftErrorRatePct=("HasShiftError", "mean"),
            )
            .reset_index()
            .rename(columns={"SessionSite": "Site"})
        )
        site_daily_summary["ShiftErrorRatePct"] = (site_daily_summary["ShiftErrorRatePct"] * 100).round(2)
        site_daily_summary["AvgWorkHours"] = site_daily_summary["AvgWorkHours"].round(2)

        self.write_table("module1_employee_day", employee_day)
        self.write_table("module1_employee_summary", employee_summary)
        self.write_table("module1_site_summary", site_summary)
        self.write_table("module1_weekly_summary", period_summary)
        self.write_table("module1_monthly_summary", monthly_summary)
        self.write_table("module1_site_daily_summary", site_daily_summary)

        return {
            "employee_day": employee_day,
            "employee_summary": employee_summary,
            "site_summary": site_summary,
            "weekly_summary": period_summary,
            "monthly_summary": monthly_summary,
        }

    def _site_overtime_threshold(self, site: str) -> float:
        if site in self.config.factory_sites:
            return self.config.factory_overtime_threshold
        return self.config.office_overtime_threshold

    def run_module2(self, sessions: pd.DataFrame) -> dict[str, pd.DataFrame]:
        model_data = sessions[sessions["AttendanceStatus"] == "COMPLETE"].copy()
        model_data = model_data.sort_values(["EmployeeId", "PunchDate"]).reset_index(drop=True)
        model_data["OvertimeFlag"] = model_data.apply(
            lambda row: int(row["WorkHours"] > self._site_overtime_threshold(row["SessionSite"])),
            axis=1,
        )
        model_data["RollingWorkHours7d"] = (
            model_data.groupby("EmployeeId")["WorkHours"].transform(lambda s: s.shift(1).rolling(7, min_periods=2).mean())
        )
        model_data["RollingWorkHours30d"] = (
            model_data.groupby("EmployeeId")["WorkHours"].transform(lambda s: s.shift(1).rolling(30, min_periods=5).mean())
        )
        model_data["HistoricalOvertimeCount"] = (
            model_data.groupby("EmployeeId")["OvertimeFlag"].cumsum().shift(1).fillna(0)
        )
        model_data["DayOfWeek"] = model_data["PunchDate"].dt.day_name()
        model_data["Month"] = model_data["PunchDate"].dt.month.astype(str)
        model_data["TargetWorkHours"] = model_data.groupby("EmployeeId")["WorkHours"].shift(-1)
        model_data["TargetDate"] = model_data.groupby("EmployeeId")["PunchDate"].shift(-1)
        model_data["TargetStatus"] = model_data.groupby("EmployeeId")["AttendanceStatus"].shift(-1)
        model_data = model_data[
            model_data["TargetWorkHours"].notna() & model_data["TargetStatus"].eq("COMPLETE")
        ].copy()

        feature_cols = [
            "RollingWorkHours7d",
            "RollingWorkHours30d",
            "DayOfWeek",
            "Month",
            "SessionSite",
            "PunchSource",
            "TotalPunches",
            "HasShiftError",
            "HistoricalOvertimeCount",
        ]
        train_mask = model_data["TargetDate"] <= pd.Timestamp("2025-10-31")
        test_mask = (model_data["TargetDate"] >= pd.Timestamp("2025-11-01")) & (
            model_data["TargetDate"] <= pd.Timestamp("2025-12-31")
        )
        train_df = model_data[train_mask].copy()
        test_df = model_data[test_mask].copy()

        def encode_features(frame: pd.DataFrame) -> pd.DataFrame:
            encoded = frame[feature_cols].copy()
            for col in ["DayOfWeek", "Month", "SessionSite", "PunchSource"]:
                encoded[col] = encoded[col].astype("category").cat.codes
            encoded["RollingWorkHours7d"] = encoded["RollingWorkHours7d"].fillna(encoded["RollingWorkHours7d"].median())
            encoded["RollingWorkHours30d"] = encoded["RollingWorkHours30d"].fillna(encoded["RollingWorkHours30d"].median())
            encoded["HistoricalOvertimeCount"] = encoded["HistoricalOvertimeCount"].fillna(0)
            encoded["HasShiftError"] = encoded["HasShiftError"].astype(int)
            return encoded

        regressor = RandomForestRegressor(
            n_estimators=20,
            max_depth=8,
            min_samples_leaf=2,
            max_features="sqrt",
            n_jobs=-1,
            random_state=self.config.random_state,
        )

        cv = TimeSeriesSplit(n_splits=5)
        cv_rows: list[dict[str, Any]] = []
        train_sorted = train_df.sort_values("TargetDate").reset_index(drop=True)
        if len(train_sorted) > 15000:
            sample_idx = np.linspace(0, len(train_sorted) - 1, 15000, dtype=int)
            train_sorted = train_sorted.iloc[sample_idx].reset_index(drop=True)
        if len(train_df) > 20000:
            sample_idx = np.linspace(0, len(train_df) - 1, 20000, dtype=int)
            train_df = train_df.iloc[sample_idx].reset_index(drop=True)
        if len(train_sorted) > 20:
            for fold_idx, (train_idx, val_idx) in enumerate(cv.split(train_sorted), start=1):
                fold_train = train_sorted.iloc[train_idx]
                fold_val = train_sorted.iloc[val_idx]
                regressor.fit(encode_features(fold_train), fold_train["TargetWorkHours"])
                fold_pred = regressor.predict(encode_features(fold_val))
                cv_rows.append(
                    {
                        "Fold": fold_idx,
                        "MAE": round(mean_absolute_error(fold_val["TargetWorkHours"], fold_pred), 4),
                        "RMSE": round(math.sqrt(mean_squared_error(fold_val["TargetWorkHours"], fold_pred)), 4),
                        "R2": round(r2_score(fold_val["TargetWorkHours"], fold_pred), 4),
                    }
                )

        regressor.fit(encode_features(train_df), train_df["TargetWorkHours"])
        test_pred = regressor.predict(encode_features(test_df)) if not test_df.empty else np.array([])
        predictions = test_df[
            ["EmployeeId", "PunchDate", "TargetDate", "SessionSite", "PunchSource", "TotalPunches", "HasShiftError"]
        ].copy()
        predictions["ActualWorkHours"] = test_df["TargetWorkHours"].to_numpy()
        predictions["PredictedWorkHours"] = np.round(test_pred, 2) if len(test_pred) else []

        metrics = pd.DataFrame(
            [
                {
                    "Dataset": "NOV_DEC_2025_TEST",
                    "MAE": round(mean_absolute_error(test_df["TargetWorkHours"], test_pred), 4) if len(test_pred) else None,
                    "RMSE": round(math.sqrt(mean_squared_error(test_df["TargetWorkHours"], test_pred)), 4) if len(test_pred) else None,
                    "R2": round(r2_score(test_df["TargetWorkHours"], test_pred), 4) if len(test_pred) else None,
                }
            ]
        )
        cv_metrics = pd.DataFrame(cv_rows)

        self.write_table("module2_workhour_predictions", predictions)
        self.write_table("module2_workhour_metrics", metrics)
        self.write_table("module2_workhour_cv_metrics", cv_metrics)

        return {"predictions": predictions, "metrics": metrics, "cv_metrics": cv_metrics}

    def run_module3(self, sessions: pd.DataFrame, employee_day: pd.DataFrame) -> dict[str, pd.DataFrame]:
        overtime = sessions[sessions["AttendanceStatus"] == "COMPLETE"].copy()
        overtime = overtime.sort_values(["EmployeeId", "PunchDate"]).reset_index(drop=True)
        overtime["LoginMinutes"] = minutes_from_timestamp(overtime["LoginTime"])
        overtime["OvertimeFlag"] = overtime.apply(
            lambda row: int(row["WorkHours"] > self._site_overtime_threshold(row["SessionSite"])),
            axis=1,
        )
        overtime["AvgLoginTime30d"] = (
            overtime.groupby("EmployeeId")["LoginMinutes"].transform(lambda s: s.shift(1).rolling(30, min_periods=5).mean())
        )
        overtime["AvgWorkHours30d"] = (
            overtime.groupby("EmployeeId")["WorkHours"].transform(lambda s: s.shift(1).rolling(30, min_periods=5).mean())
        )
        overtime["PreviousOvertimeCount"] = (
            overtime.groupby("EmployeeId")["OvertimeFlag"].cumsum().shift(1).fillna(0)
        )

        attendance_cv = employee_day.sort_values(["EmployeeId", "PunchDate"]).copy()
        attendance_cv["AttendanceRollingMean30d"] = (
            attendance_cv.groupby("EmployeeId")["AttendanceFlag"].transform(lambda s: s.shift(1).rolling(30, min_periods=5).mean())
        )
        attendance_cv["AttendanceRollingStd30d"] = (
            attendance_cv.groupby("EmployeeId")["AttendanceFlag"].transform(lambda s: s.shift(1).rolling(30, min_periods=5).std())
        )
        attendance_cv["AttendanceConsistencyCV"] = attendance_cv.apply(
            lambda row: safe_div(row["AttendanceRollingStd30d"], row["AttendanceRollingMean30d"]),
            axis=1,
        )
        overtime = overtime.merge(
            attendance_cv[["EmployeeId", "PunchDate", "AttendanceConsistencyCV"]],
            on=["EmployeeId", "PunchDate"],
            how="left",
        )
        overtime["Weekday"] = overtime["PunchDate"].dt.day_name()
        overtime["Month"] = overtime["PunchDate"].dt.month.astype(str)

        feature_cols = [
            "AvgLoginTime30d",
            "AvgWorkHours30d",
            "PreviousOvertimeCount",
            "AttendanceConsistencyCV",
            "SessionSite",
            "PunchSource",
            "Weekday",
            "Month",
        ]
        model_df = overtime.dropna(subset=["OvertimeFlag"]).copy()
        train_mask = model_df["PunchDate"] <= pd.Timestamp("2025-10-31")
        test_mask = (model_df["PunchDate"] >= pd.Timestamp("2025-11-01")) & (
            model_df["PunchDate"] <= pd.Timestamp("2025-12-31")
        )
        train_df = model_df[train_mask].copy()
        test_df = model_df[test_mask].copy()

        X_train = pd.get_dummies(train_df[feature_cols], columns=["SessionSite", "PunchSource", "Weekday", "Month"], dummy_na=True)
        X_test = pd.get_dummies(test_df[feature_cols], columns=["SessionSite", "PunchSource", "Weekday", "Month"], dummy_na=True)
        X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

        model = XGBClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            tree_method="hist",
            random_state=self.config.random_state,
            eval_metric="logloss",
        )
        model.fit(X_train, train_df["OvertimeFlag"])
        proba = model.predict_proba(X_test)[:, 1] if not X_test.empty else np.array([])
        pred = (proba >= 0.5).astype(int) if len(proba) else np.array([])

        predictions = test_df[
            ["EmployeeId", "PunchDate", "SessionSite", "PunchSource", "WorkHours", "OvertimeFlag"]
        ].copy()
        predictions["OvertimeProbability"] = np.round(proba, 4) if len(proba) else []
        predictions["PredictedOvertimeFlag"] = pred

        shap_sample = X_test.head(200) if len(X_test) else X_train.head(200)
        if not shap_sample.empty:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(shap_sample)
            if isinstance(shap_values, list):
                shap_values = shap_values[0]
            shap_importance = pd.DataFrame(
                {
                    "Feature": shap_sample.columns,
                    "MeanAbsSHAP": np.abs(shap_values).mean(axis=0),
                }
            ).sort_values("MeanAbsSHAP", ascending=False)
        else:
            shap_importance = pd.DataFrame(columns=["Feature", "MeanAbsSHAP"])

        metrics = pd.DataFrame(
            [
                {
                    "Dataset": "NOV_DEC_2025_TEST",
                    "F1": round(f1_score(test_df["OvertimeFlag"], pred), 4) if len(pred) else None,
                    "ROC_AUC": round(roc_auc_score(test_df["OvertimeFlag"], proba), 4)
                    if len(proba) and test_df["OvertimeFlag"].nunique() > 1
                    else None,
                }
            ]
        )

        self.write_table("module3_overtime_predictions", predictions)
        self.write_table("module3_overtime_metrics", metrics)
        self.write_table("module3_overtime_shap", shap_importance)

        return {"predictions": predictions, "metrics": metrics, "shap": shap_importance}

    def run_module4(
        self,
        sessions: pd.DataFrame,
        cleaned_punches: pd.DataFrame,
        employee_summary: pd.DataFrame,
        employee_day: pd.DataFrame,
    ) -> dict[str, pd.DataFrame]:
        complete = sessions[sessions["AttendanceStatus"] == "COMPLETE"].copy()
        complete["LoginMinutes"] = minutes_from_timestamp(complete["LoginTime"])

        overtime_flag = complete.apply(
            lambda row: int(row["WorkHours"] > self._site_overtime_threshold(row["SessionSite"])),
            axis=1,
        )
        complete["OvertimeFlag"] = overtime_flag

        visit_ratio = (
            cleaned_punches.groupby("EmployeeId")["IsVisitPunch"].mean().reset_index(name="VisitPunchRatio")
        )
        mobile_ratio = (
            cleaned_punches.groupby("EmployeeId")["IsMobile"].mean().reset_index(name="MobilePunchRatio")
        )
        primary_device = (
            cleaned_punches.groupby("EmployeeId")["DeviceName"]
            .agg(lambda s: mode_or_default(s, "UNKNOWN"))
            .reset_index(name="PrimaryDevice")
        )
        late_freq = employee_day.groupby("EmployeeId")["LateArrivalFlag"].mean().reset_index(name="LateArrivalFreq")
        multisite_freq = employee_day.groupby("EmployeeId")["MultiSiteFlag"].mean().reset_index(name="MultiSiteFreq")

        features = (
            complete.groupby("EmployeeId")
            .agg(
                AvgLoginTime=("LoginMinutes", "mean"),
                LoginVariance=("LoginMinutes", "std"),
                AttendancePct=("EmployeeId", "size"),
                OvertimeFreq=("OvertimeFlag", "mean"),
                WorkHourVariance=("WorkHours", "std"),
            )
            .reset_index()
        )
        features = features.merge(employee_summary[["EmployeeId", "AttendanceRatePct"]], on="EmployeeId", how="left")
        features = features.merge(visit_ratio, on="EmployeeId", how="left")
        features = features.merge(mobile_ratio, on="EmployeeId", how="left")
        features = features.merge(primary_device, on="EmployeeId", how="left")
        features = features.merge(late_freq, on="EmployeeId", how="left")
        features = features.merge(multisite_freq, on="EmployeeId", how="left")
        features["AttendancePct"] = features["AttendanceRatePct"] / 100.0
        features = features.drop(columns=["AttendanceRatePct"])
        features = features.fillna(
            {
                "LoginVariance": 0.0,
                "WorkHourVariance": 0.0,
                "VisitPunchRatio": 0.0,
                "MobilePunchRatio": 0.0,
                "LateArrivalFreq": 0.0,
                "MultiSiteFreq": 0.0,
                "PrimaryDevice": "UNKNOWN",
            }
        )

        numeric_cols = [
            "AvgLoginTime",
            "LoginVariance",
            "AttendancePct",
            "OvertimeFreq",
            "WorkHourVariance",
            "LateArrivalFreq",
            "MobilePunchRatio",
            "MultiSiteFreq",
            "VisitPunchRatio",
        ]

        scaled = StandardScaler().fit_transform(features[numeric_cols])
        k_scores: list[dict[str, Any]] = []
        best_k = 4
        best_score = -1.0
        for k in range(4, 7):
            model = KMeans(n_clusters=k, random_state=self.config.random_state, n_init=20)
            labels = model.fit_predict(scaled)
            score = silhouette_score(scaled, labels)
            inertia = float(model.inertia_)
            k_scores.append({"k": k, "silhouette_score": round(score, 4), "inertia": round(inertia, 4)})
            if score > best_score:
                best_score = score
                best_k = k

        kmeans = KMeans(n_clusters=best_k, random_state=self.config.random_state, n_init=20)
        cluster_ids = kmeans.fit_predict(scaled)
        pca = PCA(n_components=2, random_state=self.config.random_state)
        coords = pca.fit_transform(scaled)

        cluster_frame = features.copy()
        cluster_frame["ClusterId"] = cluster_ids
        cluster_frame["PCA_X"] = coords[:, 0]
        cluster_frame["PCA_Y"] = coords[:, 1]

        distances = kmeans.transform(scaled)
        cluster_frame["DistanceToCentroid"] = distances[np.arange(len(cluster_frame)), cluster_ids]
        cluster_frame["ClusterStability"] = minmax_scale(cluster_frame["DistanceToCentroid"], invert=True)

        cluster_profiles = (
            cluster_frame.groupby("ClusterId")
            .agg(
                MobilePunchRatio=("MobilePunchRatio", "mean"),
                MultiSiteFreq=("MultiSiteFreq", "mean"),
                OvertimeFreq=("OvertimeFreq", "mean"),
                AttendancePct=("AttendancePct", "mean"),
                LateArrivalFreq=("LateArrivalFreq", "mean"),
            )
            .reset_index()
        )
        labels_map: dict[int, str] = {}
        for row in cluster_profiles.to_dict(orient="records"):
            if row["MobilePunchRatio"] > 0.55 and row["MultiSiteFreq"] > 0.1:
                labels_map[row["ClusterId"]] = "Field Mobile Workforce"
            elif row["OvertimeFreq"] > 0.35:
                labels_map[row["ClusterId"]] = "Extended Hours Operations"
            elif row["AttendancePct"] > 0.82 and row["LateArrivalFreq"] < 0.1:
                labels_map[row["ClusterId"]] = "Stable Core Staff"
            elif row["AttendancePct"] < 0.7 or row["LateArrivalFreq"] > 0.2:
                labels_map[row["ClusterId"]] = "Irregular Attendance Watchlist"
            else:
                labels_map[row["ClusterId"]] = "Hybrid Workforce"
        cluster_frame["SegmentLabel"] = cluster_frame["ClusterId"].map(labels_map)

        k_metrics = pd.DataFrame(k_scores)
        self.write_table("module4_behavior_clusters", cluster_frame)
        self.write_table("module4_cluster_selection", k_metrics)

        return {"clusters": cluster_frame, "k_metrics": k_metrics}

    def run_module5(
        self,
        employee_day: pd.DataFrame,
        employee_summary: pd.DataFrame,
        clusters: pd.DataFrame,
        sessions: pd.DataFrame,
    ) -> dict[str, pd.DataFrame]:
        monthly = (
            employee_day.groupby(["EmployeeId", "MonthStart"])
            .agg(
                AttendanceRate=("AttendanceFlag", "mean"),
                ShiftErrorDays=("HasShiftError", "sum"),
            )
            .reset_index()
        )
        monthly_overtime = sessions[sessions["AttendanceStatus"] == "COMPLETE"].copy()
        monthly_overtime["OvertimeFlag"] = monthly_overtime.apply(
            lambda row: int(row["WorkHours"] > self._site_overtime_threshold(row["SessionSite"])),
            axis=1,
        )
        monthly_overtime["MonthStart"] = monthly_overtime["PunchDate"].dt.to_period("M").dt.to_timestamp()
        monthly_overtime = (
            monthly_overtime.groupby(["EmployeeId", "MonthStart"])
            .agg(OvertimeRate=("OvertimeFlag", "mean"), AvgWorkHours=("WorkHours", "mean"), MobileRatio=("MobilePunchCount", "mean"))
            .reset_index()
        )

        feature_rows: list[dict[str, Any]] = []
        attendance_rates = employee_summary["AttendanceRatePct"]
        absent_metric = 100 - attendance_rates
        absent_threshold = absent_metric.mean() + (2 * absent_metric.std(ddof=0))

        for employee_id in sorted(employee_day["EmployeeId"].unique()):
            emp_day = employee_day[employee_day["EmployeeId"] == employee_id].sort_values("PunchDate")
            emp_month = monthly[monthly["EmployeeId"] == employee_id].sort_values("MonthStart")
            emp_ot = monthly_overtime[monthly_overtime["EmployeeId"] == employee_id].sort_values("MonthStart")
            emp_sessions = sessions[sessions["EmployeeId"] == employee_id].sort_values("PunchDate")

            attendance_cv = safe_div(emp_day["AttendanceFlag"].std(ddof=0), emp_day["AttendanceFlag"].mean())
            absenteeism_slope = linear_slope(1 - emp_month["AttendanceRate"])
            overtime_trend = linear_slope(emp_ot["OvertimeRate"]) if not emp_ot.empty else 0.0
            avg_30 = emp_sessions[emp_sessions["PunchDate"] >= pd.Timestamp("2025-12-02")]["WorkHours"].mean()
            avg_90 = emp_sessions[emp_sessions["PunchDate"] >= pd.Timestamp("2025-10-03")]["WorkHours"].mean()
            workhour_delta = float((avg_30 if not pd.isna(avg_30) else 0.0) - (avg_90 if not pd.isna(avg_90) else 0.0))
            shift_error_streak = 0
            current_streak = 0
            for has_error in emp_day["HasShiftError"].tolist():
                current_streak = current_streak + 1 if has_error else 0
                shift_error_streak = max(shift_error_streak, current_streak)

            last_30 = emp_sessions[emp_sessions["PunchDate"] >= pd.Timestamp("2025-12-02")]
            prev_30 = emp_sessions[(emp_sessions["PunchDate"] >= pd.Timestamp("2025-11-02")) & (emp_sessions["PunchDate"] < pd.Timestamp("2025-12-02"))]
            mobile_ratio_change = safe_div(last_30["MobilePunchCount"].sum(), max(1, last_30["TotalPunches"].sum())) - safe_div(
                prev_30["MobilePunchCount"].sum(), max(1, prev_30["TotalPunches"].sum())
            )

            absent_pct = float(absent_metric[employee_summary["EmployeeId"] == employee_id].iloc[0])
            declining_three_months = False
            if len(emp_month) >= 4:
                recent = emp_month["AttendanceRate"].tail(4).tolist()
                declining_three_months = recent[0] > recent[1] > recent[2] > recent[3]

            trigger_absent = absent_pct > absent_threshold
            trigger_decline = declining_three_months
            trigger_shift = shift_error_streak >= 30
            trigger_overtime = overtime_trend > 0.02 and workhour_delta < -0.1
            risk_score = int(trigger_absent) + int(trigger_decline) + int(trigger_shift) + int(trigger_overtime)
            if trigger_shift or risk_score >= 2:
                label = "High"
            elif risk_score == 1:
                label = "Medium"
            else:
                label = "Low"

            feature_rows.append(
                {
                    "EmployeeId": employee_id,
                    "AbsenteeismTrendSlope": absenteeism_slope,
                    "AttendanceConsistencyCV": attendance_cv,
                    "OvertimeTrendDirection": overtime_trend,
                    "WorkHourTrendDelta": workhour_delta,
                    "ShiftErrorPersistenceDays": shift_error_streak,
                    "MobilePunchRatioChangeTrend": mobile_ratio_change,
                    "TriggerHighAbsence": int(trigger_absent),
                    "TriggerAttendanceDecline": int(trigger_decline),
                    "TriggerPersistentShiftError": int(trigger_shift),
                    "AttritionRiskLabel": label,
                }
            )

        attrition = pd.DataFrame(feature_rows)
        attrition = attrition.merge(
            clusters[["EmployeeId", "ClusterId", "SegmentLabel"]], on="EmployeeId", how="left"
        )
        attrition["ClusterId"] = attrition["ClusterId"].fillna(-1).astype(int).astype(str)
        attrition["SegmentLabel"] = attrition["SegmentLabel"].fillna("Unknown")

        train_df, test_df = train_test_split(
            attrition,
            test_size=0.2,
            random_state=self.config.random_state,
            stratify=attrition["AttritionRiskLabel"],
        )
        feature_cols = [
            "AbsenteeismTrendSlope",
            "AttendanceConsistencyCV",
            "OvertimeTrendDirection",
            "WorkHourTrendDelta",
            "ShiftErrorPersistenceDays",
            "MobilePunchRatioChangeTrend",
            "TriggerHighAbsence",
            "TriggerAttendanceDecline",
            "TriggerPersistentShiftError",
            "ClusterId",
            "SegmentLabel",
        ]
        categorical = ["ClusterId", "SegmentLabel"]
        train_pool = train_df[feature_cols].copy()
        test_pool = test_df[feature_cols].copy()

        model = CatBoostClassifier(
            loss_function="MultiClass",
            iterations=120,
            depth=5,
            learning_rate=0.05,
            verbose=False,
            random_seed=self.config.random_state,
        )
        model.fit(train_pool, train_df["AttritionRiskLabel"], cat_features=categorical)
        test_pred = model.predict(test_pool).ravel()
        test_proba = model.predict_proba(test_pool)
        class_labels = list(model.classes_)

        full_proba = model.predict_proba(attrition[feature_cols])
        full_pred = model.predict(attrition[feature_cols]).ravel()
        scored = attrition.copy()
        for idx, class_name in enumerate(class_labels):
            scored[f"Probability_{class_name}"] = full_proba[:, idx]
        scored["PredictedAttritionRisk"] = full_pred

        macro_f1 = f1_score(test_df["AttritionRiskLabel"], test_pred, average="macro")
        try:
            roc_auc = roc_auc_score(
                pd.get_dummies(test_df["AttritionRiskLabel"]),
                test_proba,
                average="macro",
                multi_class="ovr",
            )
        except ValueError:
            roc_auc = None
        metrics = pd.DataFrame([{"F1Macro": round(macro_f1, 4), "ROCAUC": round(roc_auc, 4) if roc_auc else None}])

        self.write_table("module5_attrition_scores", scored)
        self.write_table("module5_attrition_metrics", metrics)

        return {"scores": scored, "metrics": metrics}

    def run_module6(
        self,
        employee_summary: pd.DataFrame,
        clusters: pd.DataFrame,
        sessions: pd.DataFrame,
        employee_day: pd.DataFrame,
    ) -> dict[str, pd.DataFrame]:
        engagement = employee_summary.merge(
            clusters[["EmployeeId", "ClusterStability"]], on="EmployeeId", how="left"
        )
        engagement["HasShiftErrorEmployee"] = engagement["ShiftErrorPunches"] > 0

        overtime_freq = (
            sessions.assign(
                OvertimeFlag=sessions.apply(
                    lambda row: int(row["WorkHours"] > self._site_overtime_threshold(row["SessionSite"])),
                    axis=1,
                )
            )
            .groupby("EmployeeId")["OvertimeFlag"]
            .mean()
            .reset_index(name="OvertimeFreq")
        )
        punctuality = (
            employee_day.groupby("EmployeeId")[["LateArrivalFlag", "EarlyDepartureFlag"]]
            .mean()
            .reset_index()
        )
        punctuality["PunctualityIndex"] = 1 - (
            (punctuality["LateArrivalFlag"] + punctuality["EarlyDepartureFlag"]) / 2
        )
        engagement = engagement.merge(overtime_freq, on="EmployeeId", how="left")
        engagement = engagement.merge(punctuality[["EmployeeId", "PunctualityIndex"]], on="EmployeeId", how="left")
        engagement["TargetHours"] = engagement["PrimarySite"].map(self._site_overtime_threshold)
        engagement["WorkHoursAdherence"] = 1 - (
            (engagement["AvgWorkHours"] - engagement["TargetHours"]).abs() / engagement["TargetHours"].replace(0, np.nan)
        )
        engagement["AttendanceConsistency"] = 1 - (
            employee_day.groupby("EmployeeId")["AttendanceFlag"].std(ddof=0).reset_index(drop=True)
            / employee_day.groupby("EmployeeId")["AttendanceFlag"].mean().replace(0, np.nan).reset_index(drop=True)
        )
        engagement["PresenceRate"] = engagement["AttendanceRate"]
        engagement["OvertimeHealth"] = 1 - engagement["OvertimeFreq"].fillna(0)
        engagement["ClusterStability"] = engagement["ClusterStability"].fillna(0.5)
        engagement["AttendanceConsistency"] = engagement["AttendanceConsistency"].fillna(0.5)
        engagement["PunctualityIndex"] = engagement["PunctualityIndex"].fillna(0.5)
        engagement["WorkHoursAdherence"] = engagement["WorkHoursAdherence"].fillna(0.5).clip(0, 1)

        component_map = {
            "AttendanceConsistency": self.config.engagement_attendance_consistency,
            "WorkHoursAdherence": self.config.engagement_workhours_adherence,
            "OvertimeHealth": self.config.engagement_overtime_frequency,
            "PresenceRate": self.config.engagement_presence_rate,
            "PunctualityIndex": self.config.engagement_punctuality,
            "ClusterStability": self.config.engagement_cluster_stability,
        }

        rows: list[dict[str, Any]] = []
        for row in engagement.to_dict(orient="records"):
            weights = component_map.copy()
            quality = "FULL"
            if row["HasShiftErrorEmployee"]:
                quality = "PARTIAL"
                redistributed = weights.pop("PunctualityIndex")
                remaining_total = sum(weights.values())
                for key in list(weights):
                    weights[key] += redistributed * (weights[key] / remaining_total)
            total_score = sum(float(row[key]) * weight for key, weight in weights.items())
            row["RawEngagementScore"] = total_score
            row["ScoreQuality"] = quality
            rows.append(row)

        engagement_scored = pd.DataFrame(rows)
        engagement_scored["EngagementScore"] = (
            minmax_scale(engagement_scored["RawEngagementScore"]) * 100
        ).round(2)
        engagement_scored["EngagementBucket"] = pd.cut(
            engagement_scored["EngagementScore"],
            bins=[-0.1, 50, 65, 80, 100],
            labels=["Needs Attention", "Average", "Good", "Excellent"],
        ).astype(str)

        self.write_table("module6_engagement_scores", engagement_scored)
        return {"scores": engagement_scored}

    def run_module7(self, sessions: pd.DataFrame) -> dict[str, pd.DataFrame]:
        anomaly = sessions.copy()
        anomaly["LoginMinutes"] = minutes_from_timestamp(anomaly["LoginTime"])
        anomaly["LogoutMinutes"] = minutes_from_timestamp(anomaly["LogoutTime"])
        anomaly["IsEarlyMorning"] = ((anomaly["LoginMinutes"] < 360) | (anomaly["LogoutMinutes"] < 360)).astype(int)

        employee_baseline = (
            anomaly.groupby("EmployeeId")
            .agg(
                MeanLogin=("LoginMinutes", "mean"),
                StdLogin=("LoginMinutes", lambda s: s.std(ddof=0)),
                MeanWorkHours=("WorkHours", "mean"),
                StdWorkHours=("WorkHours", lambda s: s.std(ddof=0)),
                MeanPunches=("TotalPunches", "mean"),
                StdPunches=("TotalPunches", lambda s: s.std(ddof=0)),
            )
            .reset_index()
        )
        anomaly = anomaly.merge(employee_baseline, on="EmployeeId", how="left")
        anomaly["AbnormalLogin"] = (
            (anomaly["LoginMinutes"] - anomaly["MeanLogin"]).abs()
            > 2 * anomaly["StdLogin"].replace(0, np.nan).fillna(60)
        )
        anomaly["WorkHourSpike"] = (
            anomaly["WorkHours"] > anomaly["MeanWorkHours"] + 2 * anomaly["StdWorkHours"].replace(0, np.nan).fillna(2)
        )
        anomaly["PunchCountOutlier"] = (
            anomaly["TotalPunches"] > anomaly["MeanPunches"] + 2 * anomaly["StdPunches"].replace(0, np.nan).fillna(2)
        )

        anomaly = anomaly.sort_values(["EmployeeId", "PunchDate"]).reset_index(drop=True)
        prior_mobile_ratio = (
            anomaly.groupby("EmployeeId")["PunchSource"]
            .transform(lambda s: s.shift(1).eq("MOBILE").rolling(30, min_periods=5).mean())
            .fillna(0)
        )
        anomaly["SuddenMobileSwitch"] = (prior_mobile_ratio < 0.1) & anomaly["PunchSource"].eq("MOBILE")

        def fit_isolation(frame: pd.DataFrame, contamination: float) -> pd.Series:
            if frame.empty:
                return pd.Series(dtype=float)
            features = frame[["LoginMinutes", "WorkHours", "TotalPunches"]].fillna(0)
            model = IsolationForest(
                contamination=contamination,
                random_state=self.config.random_state,
                n_estimators=200,
            )
            model.fit(features)
            score = -model.decision_function(features)
            return pd.Series(score, index=frame.index)

        mobile_mask = anomaly["PunchSource"].eq("MOBILE")
        anomaly["AnomalyScore"] = 0.0
        anomaly.loc[mobile_mask, "AnomalyScore"] = fit_isolation(
            anomaly[mobile_mask], self.config.contamination_mobile
        )
        anomaly.loc[~mobile_mask, "AnomalyScore"] = fit_isolation(
            anomaly[~mobile_mask], self.config.contamination_essl
        )
        threshold = anomaly["AnomalyScore"].quantile(0.9)
        anomaly["AnomalyFlag"] = (
            (anomaly["AnomalyScore"] >= threshold)
            | anomaly["AbnormalLogin"]
            | anomaly["WorkHourSpike"]
            | anomaly["PunchCountOutlier"]
            | anomaly["IsEarlyMorning"].eq(1)
            | anomaly["SuddenMobileSwitch"]
        )

        def category_for_row(row: pd.Series) -> str:
            if row["IsEarlyMorning"] == 1:
                return "NightOrEarlyMorningPunch"
            if row["SuddenMobileSwitch"]:
                return "ESSLToMobileSwitch"
            if row["AbnormalLogin"]:
                return "AbnormalLoginTime"
            if row["WorkHourSpike"]:
                return "WorkHourSpike"
            if row["PunchCountOutlier"]:
                return "PunchCountOutlier"
            return "GeneralOutlier"

        anomaly["AnomalyCategory"] = anomaly.apply(category_for_row, axis=1)
        anomaly["RiskLevel"] = np.select(
            [
                anomaly["AnomalyScore"] >= anomaly["AnomalyScore"].quantile(0.97),
                anomaly["AnomalyFlag"],
            ],
            ["High", "Medium"],
            default="Low",
        )
        result = anomaly[
            [
                "EmployeeId",
                "PunchDate",
                "SessionSite",
                "PunchSource",
                "AnomalyScore",
                "AnomalyFlag",
                "AnomalyCategory",
                "RiskLevel",
                "LoginTime",
                "LogoutTime",
                "TotalPunches",
                "WorkHours",
            ]
        ].copy()

        self.write_table("module7_anomalies", result)
        return {"anomalies": result}

    def _west_bengal_holiday_rows(self) -> pd.DataFrame:
        holidays_map = {
            "2025-01-23": "Netaji Jayanti",
            "2025-02-03": "Saraswati Puja",
            "2025-03-14": "Dol Jatra",
            "2025-04-14": "Poila Boishakh",
            "2025-05-09": "Rabindra Jayanti",
            "2025-09-29": "Durga Puja Saptami",
            "2025-09-30": "Durga Puja Ashtami",
            "2025-10-01": "Durga Puja Navami",
            "2025-10-02": "Durga Puja Dashami",
            "2025-10-20": "Kali Puja",
            "2025-11-05": "Jagaddhatri Puja",
        }
        return pd.DataFrame({"ds": pd.to_datetime(list(holidays_map.keys())), "holiday": list(holidays_map.values())})

    def run_module8(self, sessions: pd.DataFrame) -> dict[str, pd.DataFrame]:
        daily = (
            sessions.groupby(["PunchDate", "SessionSite"])["EmployeeId"]
            .nunique()
            .reset_index(name="AttendanceCount")
            .rename(columns={"PunchDate": "ds", "AttendanceCount": "y", "SessionSite": "Site"})
        )
        aggregate = (
            sessions.groupby("PunchDate")["EmployeeId"].nunique().reset_index(name="y").rename(columns={"PunchDate": "ds"})
        )
        aggregate["Site"] = "OVERALL"
        training_data = pd.concat([aggregate, daily], ignore_index=True)

        india = holidays.country_holidays("IN", years=[2025])
        india_df = pd.DataFrame({"ds": pd.to_datetime(list(india.keys())), "holiday": list(india.values())})
        holiday_df = pd.concat([india_df, self._west_bengal_holiday_rows()], ignore_index=True)
        wb_set = set(self._west_bengal_holiday_rows()["ds"].dt.normalize().tolist())

        forecasts: list[pd.DataFrame] = []
        for site, site_df in training_data.groupby("Site"):
            full_dates = pd.DataFrame({"ds": pd.date_range(site_df["ds"].min(), site_df["ds"].max(), freq="D")})
            site_full = full_dates.merge(site_df[["ds", "y"]], on="ds", how="left").fillna({"y": 0})
            site_full["is_wb_holiday"] = site_full["ds"].isin(wb_set).astype(int)

            train_df = site_full[site_full["ds"] <= pd.Timestamp("2025-10-31")].copy()
            future_df = site_full.copy()
            model = Prophet(
                weekly_seasonality=True,
                yearly_seasonality=True,
                daily_seasonality=False,
                interval_width=0.95,
                holidays=holiday_df,
                changepoint_prior_scale=0.05,
            )
            model.add_regressor("is_wb_holiday")
            model.fit(train_df)
            forecast = model.predict(future_df[["ds", "is_wb_holiday"]])
            output = future_df.merge(
                forecast[["ds", "yhat", "yhat_lower", "yhat_upper", "trend"]],
                on="ds",
                how="left",
            )
            output = output[(output["ds"] >= pd.Timestamp("2025-11-01")) & (output["ds"] <= pd.Timestamp("2025-12-31"))].copy()
            output["Site"] = site
            output = output.rename(
                columns={
                    "ds": "ForecastDate",
                    "yhat": "PredictedAttendance",
                    "yhat_lower": "Lower95CI",
                    "yhat_upper": "Upper95CI",
                    "trend": "TrendComponent",
                    "y": "ActualAttendance",
                }
            )
            forecasts.append(output)

        forecast_df = pd.concat(forecasts, ignore_index=True)
        forecast_df["PredictedAttendance"] = forecast_df["PredictedAttendance"].round(2)
        forecast_df["Lower95CI"] = forecast_df["Lower95CI"].round(2)
        forecast_df["Upper95CI"] = forecast_df["Upper95CI"].round(2)
        forecast_df["TrendComponent"] = forecast_df["TrendComponent"].round(2)

        self.write_table("module8_forecasts", forecast_df)
        return {"forecasts": forecast_df}

    def run_module9(self, cleaned_punches: pd.DataFrame) -> dict[str, pd.DataFrame]:
        alerts: list[dict[str, Any]] = []
        device_punches = cleaned_punches[~cleaned_punches["IsMobile"]].copy()
        device_punches["PayloadEmployeeId"] = (
            device_punches["RawPayload"].fillna("").astype(str).str.extract(r"^(\d+)")
        )
        payload_time = pd.to_datetime(
            device_punches["RawPayload"].fillna("").astype(str).str.extract(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")[0],
            errors="coerce",
        )
        device_punches["PayloadTime"] = payload_time

        for row in device_punches[
            device_punches["PayloadEmployeeId"].notna()
            & (device_punches["PayloadEmployeeId"].astype(int) != device_punches["EmployeeId"])
        ].to_dict(orient="records"):
            alerts.append(
                {
                    "AlertDate": row["PunchDate"],
                    "EmployeeId": row["EmployeeId"],
                    "RawPunchId": row["RawPunchId"],
                    "AlertType": "RawPayloadEmployeeMismatch",
                    "RiskLevel": "High",
                    "Details": f"Payload employee {row['PayloadEmployeeId']} differs from EmployeeId {row['EmployeeId']}",
                }
            )

        time_mismatch = device_punches[
            device_punches["PayloadTime"].notna()
            & ((device_punches["PayloadTime"] - device_punches["PunchTime"]).abs().dt.total_seconds() > 60)
        ]
        for row in time_mismatch.to_dict(orient="records"):
            alerts.append(
                {
                    "AlertDate": row["PunchDate"],
                    "EmployeeId": row["EmployeeId"],
                    "RawPunchId": row["RawPunchId"],
                    "AlertType": "RawPayloadTimestampMismatch",
                    "RiskLevel": "Medium",
                    "Details": "Payload timestamp differs from punch time by more than 60 seconds",
                }
            )

        mobile = cleaned_punches[cleaned_punches["IsMobile"]].copy()
        mobile_missing = mobile[
            mobile["Latitude"].isna()
            | mobile["Longitude"].isna()
            | mobile["LocationAddress"].isna()
            | mobile["Stamp"].isna()
        ]
        for row in mobile_missing.to_dict(orient="records"):
            alerts.append(
                {
                    "AlertDate": row["PunchDate"],
                    "EmployeeId": row["EmployeeId"],
                    "RawPunchId": row["RawPunchId"],
                    "AlertType": "MobileMissingGeoIntegrity",
                    "RiskLevel": "High",
                    "Details": "Mobile punch is missing one or more geo or stamp fields",
                }
            )

        mobile = mobile.sort_values(["EmployeeId", "PunchTime"]).reset_index(drop=True)
        mobile["PrevLat"] = mobile.groupby("EmployeeId")["Latitude"].shift(1)
        mobile["PrevLon"] = mobile.groupby("EmployeeId")["Longitude"].shift(1)
        mobile["PrevTime"] = mobile.groupby("EmployeeId")["PunchTime"].shift(1)
        travel_candidates = mobile[
            mobile["PrevLat"].notna()
            & mobile["PrevLon"].notna()
            & mobile["Latitude"].notna()
            & mobile["Longitude"].notna()
        ].copy()
        if not travel_candidates.empty:
            travel_candidates["DistanceKm"] = travel_candidates.apply(
                lambda row: haversine_km(row["PrevLat"], row["PrevLon"], row["Latitude"], row["Longitude"]),
                axis=1,
            )
            travel_candidates["HoursSincePrev"] = (
                (travel_candidates["PunchTime"] - travel_candidates["PrevTime"]).dt.total_seconds() / 3600.0
            )
            impossible = travel_candidates[
                (travel_candidates["HoursSincePrev"] <= 2) & (travel_candidates["DistanceKm"] >= 50)
            ]
            for row in impossible.to_dict(orient="records"):
                alerts.append(
                    {
                        "AlertDate": row["PunchDate"],
                        "EmployeeId": row["EmployeeId"],
                        "RawPunchId": row["RawPunchId"],
                        "AlertType": "ImpossibleTravel",
                        "RiskLevel": "High",
                        "Details": f"Mobile punches imply {row['DistanceKm']:.1f} km travel within {row['HoursSincePrev']:.2f} hours",
                    }
                )

        device_hop = cleaned_punches[~cleaned_punches["IsVisitPunch"]].copy()
        device_hop = device_hop.sort_values(["EmployeeId", "PunchTime"])
        device_hop["PrevDevice"] = device_hop.groupby("EmployeeId")["DeviceName"].shift(1)
        device_hop["PrevPunchTime"] = device_hop.groupby("EmployeeId")["PunchTime"].shift(1)
        hops = device_hop[
            device_hop["PrevDevice"].notna()
            & (device_hop["DeviceName"] != device_hop["PrevDevice"])
            & ((device_hop["PunchTime"] - device_hop["PrevPunchTime"]).dt.total_seconds() <= 300)
        ]
        for row in hops.to_dict(orient="records"):
            alerts.append(
                {
                    "AlertDate": row["PunchDate"],
                    "EmployeeId": row["EmployeeId"],
                    "RawPunchId": row["RawPunchId"],
                    "AlertType": "RapidDeviceSwitch",
                    "RiskLevel": "Medium",
                    "Details": f"Punch switched from {row['PrevDevice']} to {row['DeviceName']} within five minutes",
                }
            )

        alerts_df = pd.DataFrame(alerts)
        if alerts_df.empty:
            alerts_df = pd.DataFrame(columns=["AlertDate", "EmployeeId", "RawPunchId", "AlertType", "RiskLevel", "Details"])

        self.write_table("module9_fraud_alerts", alerts_df)
        return {"alerts": alerts_df}

    def build_nlq_index(self) -> tuple[faiss.IndexFlatL2, pd.DataFrame, Any]:
        from sklearn.feature_extraction.text import TfidfVectorizer

        sessions = self.read_sql("SELECT * FROM module0_attendance_sessions")
        sessions["summary_text"] = sessions.apply(
            lambda row: (
                f"Employee {row['EmployeeId']} on {row['PunchDate']} at {row['SessionSite']} "
                f"source {row['PunchSource']} status {row['AttendanceStatus']} "
                f"work hours {row['WorkHours']} punches {row['TotalPunches']} "
                f"shift error {row['HasShiftError']}"
            ),
            axis=1,
        )
        vectorizer = TfidfVectorizer(max_features=512)
        matrix = vectorizer.fit_transform(sessions["summary_text"]).astype(np.float32).toarray()
        index = faiss.IndexFlatL2(matrix.shape[1])
        index.add(matrix)
        return index, sessions, vectorizer

    def answer_nlq(self, question: str, top_k: int = 5) -> dict[str, Any]:
        index, sessions, vectorizer = self.build_nlq_index()
        query = vectorizer.transform([question]).astype(np.float32).toarray()
        _, ids = index.search(query, min(top_k, len(sessions)))
        supporting = sessions.iloc[ids[0]].copy()
        answer = (
            f"Retrieved {len(supporting)} most relevant attendance summaries. "
            f"Average work hours in the retrieved set is {supporting['WorkHours'].mean():.2f}, "
            f"with {int((supporting['AttendanceStatus'] == 'MISSING_PAIR').sum())} missing-pair days "
            f"and {int(supporting['HasShiftError'].astype(str).isin(['1', 'True', 'true']).sum())} shift-error sessions."
        )
        return {
            "answer": answer,
            "supporting_rows": supporting[
                ["EmployeeId", "PunchDate", "SessionSite", "PunchSource", "AttendanceStatus", "WorkHours", "HasShiftError"]
            ].to_dict(orient="records"),
        }

    def write_metadata(self) -> None:
        metadata = pd.DataFrame(
            [
                {"key": "config", "value": str(asdict(self.config))},
                {"key": "raw_data_path", "value": str(self.config.raw_data_path)},
                {"key": "sqlite_path", "value": str(self.config.sqlite_path)},
            ]
        )
        self.write_table("app_metadata", metadata)

    def run_all(self) -> dict[str, Any]:
        self.write_metadata()
        module0 = self.run_module0()
        self.validate_module0_checkpoint(module0["validation"])
        cleaned_punches = module0["cleaned_punches"]
        sessions = module0["sessions"]
        module0_summary = module0["validation"]
        del module0["visit_summary"]
        gc.collect()

        module1 = self.run_module1(cleaned_punches, sessions)
        employee_day = module1["employee_day"]
        employee_summary = module1["employee_summary"]
        module1_summary = {name: len(df) for name, df in module1.items()}
        gc.collect()

        module2 = self.run_module2(sessions)
        module3 = self.run_module3(sessions, employee_day)
        module4 = self.run_module4(sessions, cleaned_punches, employee_summary, employee_day)
        clusters = module4["clusters"]
        module5 = self.run_module5(employee_day, employee_summary, clusters, sessions)
        module6 = self.run_module6(employee_summary, clusters, sessions, employee_day)
        module7 = self.run_module7(sessions)
        module8 = self.run_module8(sessions)
        module9 = self.run_module9(cleaned_punches)

        return {
            "module0": module0_summary,
            "module1": module1_summary,
            "module2": module2["metrics"].to_dict(orient="records"),
            "module3": module3["metrics"].to_dict(orient="records"),
            "module4": module4["k_metrics"].to_dict(orient="records"),
            "module5": module5["metrics"].to_dict(orient="records"),
            "module6": {"employees_scored": len(module6["scores"])},
            "module7": {"anomalies": int(module7["anomalies"]["AnomalyFlag"].sum())},
            "module8": {"forecast_rows": len(module8["forecasts"])},
            "module9": {"fraud_alerts": len(module9["alerts"])},
        }
