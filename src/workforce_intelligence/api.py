from __future__ import annotations

from typing import Any

import pandas as pd
from fastapi import FastAPI, Query
from pydantic import BaseModel, Field

from .config import AppConfig
from .pipeline import WorkforceIntelligencePlatform


class NLQRequest(BaseModel):
    question: str = Field(..., min_length=3)
    top_k: int = Field(5, ge=1, le=20)


def create_app() -> FastAPI:
    app = FastAPI(title="Workforce Intelligence API", version="0.1.0")
    platform = WorkforceIntelligencePlatform(AppConfig())

    def table(name: str, where: str = "", params: tuple[Any, ...] | None = None) -> list[dict[str, Any]]:
        query = f"SELECT * FROM {name} {where}"
        df = platform.read_sql(query, params)
        return df.to_dict(orient="records")

    @app.post("/clean")
    def clean() -> dict[str, Any]:
        result = platform.run_module0()
        platform.validate_module0_checkpoint(result["validation"])
        return result["validation"]

    @app.get("/summary/{employee_id}")
    def summary(employee_id: int) -> dict[str, Any]:
        employee = platform.read_sql(
            "SELECT * FROM module1_employee_summary WHERE EmployeeId = ?", (employee_id,)
        )
        if employee.empty:
            return {"employee_id": employee_id, "error": "Employee not found"}
        recent_sessions = platform.read_sql(
            "SELECT * FROM module0_attendance_sessions WHERE EmployeeId = ? ORDER BY PunchDate DESC LIMIT 10",
            (employee_id,),
        )
        attrition = platform.read_sql(
            "SELECT * FROM module5_attrition_scores WHERE EmployeeId = ?", (employee_id,)
        )
        engagement = platform.read_sql(
            "SELECT * FROM module6_engagement_scores WHERE EmployeeId = ?", (employee_id,)
        )
        anomalies = platform.read_sql(
            "SELECT * FROM module7_anomalies WHERE EmployeeId = ? AND AnomalyFlag = 1 ORDER BY PunchDate DESC LIMIT 10",
            (employee_id,),
        )
        return {
            "employee": employee.to_dict(orient="records")[0],
            "recent_sessions": recent_sessions.to_dict(orient="records"),
            "attrition": attrition.to_dict(orient="records"),
            "engagement": engagement.to_dict(orient="records"),
            "anomalies": anomalies.to_dict(orient="records"),
        }

    @app.get("/risk/attrition")
    def risk_attrition(limit: int = Query(50, ge=1, le=500)) -> list[dict[str, Any]]:
        return table(
            "module5_attrition_scores",
            "ORDER BY Probability_High DESC, Probability_Medium DESC LIMIT ?",
            (limit,),
        )

    @app.get("/forecast")
    def forecast(site: str | None = None) -> list[dict[str, Any]]:
        if site:
            return table("module8_forecasts", "WHERE Site = ? ORDER BY ForecastDate", (site,))
        return table("module8_forecasts", "ORDER BY Site, ForecastDate")

    @app.get("/anomalies")
    def anomalies(limit: int = Query(100, ge=1, le=1000)) -> list[dict[str, Any]]:
        return table(
            "module7_anomalies",
            "WHERE AnomalyFlag = 1 ORDER BY CASE RiskLevel WHEN 'High' THEN 1 WHEN 'Medium' THEN 2 ELSE 3 END, PunchDate DESC LIMIT ?",
            (limit,),
        )

    @app.get("/fraud/alerts")
    def fraud_alerts(limit: int = Query(100, ge=1, le=1000)) -> list[dict[str, Any]]:
        return table(
            "module9_fraud_alerts",
            "ORDER BY CASE RiskLevel WHEN 'High' THEN 1 WHEN 'Medium' THEN 2 ELSE 3 END, AlertDate DESC LIMIT ?",
            (limit,),
        )

    @app.post("/nlq")
    def nlq(request: NLQRequest) -> dict[str, Any]:
        return platform.answer_nlq(request.question, request.top_k)

    @app.get("/sites")
    def sites() -> list[dict[str, Any]]:
        sessions = platform.read_sql(
            "SELECT SessionSite as Site, COUNT(*) as SessionCount FROM module0_attendance_sessions GROUP BY SessionSite ORDER BY SessionCount DESC"
        )
        return sessions.to_dict(orient="records")

    @app.get("/shift-errors")
    def shift_errors(limit: int = Query(200, ge=1, le=2000)) -> list[dict[str, Any]]:
        return table(
            "module0_cleaned_punches",
            "WHERE HasShiftError = 1 ORDER BY PunchDate DESC, EmployeeId LIMIT ?",
            (limit,),
        )

    @app.get("/health")
    def health() -> dict[str, Any]:
        metadata = platform.read_sql("SELECT * FROM app_metadata")
        return {"status": "ok", "metadata_rows": len(metadata)}

    return app


app = create_app()
