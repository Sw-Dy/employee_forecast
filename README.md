# Workforce Intelligence Platform

Production-grade workforce intelligence stack for `AttendanceRawData.xlsx` using SQLite, FastAPI, and Streamlit.

## What It Builds

- Module 0: data cleaning, rapid-fire biometric collapse, visit punch handling, and daily session construction
- Module 1: attendance analytics with site splits, multi-site flags, absenteeism trends, and shift-error rate
- Modules 2-9: work-hours prediction, overtime prediction with SHAP, behavior clustering, attrition risk, engagement scoring, anomaly detection, forecasting, and fraud alerts
- Module 10: FastAPI endpoints and Streamlit dashboard on top of the SQLite outputs

## Run The Pipeline

```bash
python run_pipeline.py
```

This creates `outputs/workforce_intelligence.db` with all module tables.

## Run The API

```bash
python -m uvicorn workforce_intelligence.api:app --app-dir src --reload
```

## Run The Dashboard

```bash
streamlit run dashboard.py
```

## Key Outputs

- `module0_attendance_sessions`
- `module1_employee_summary`
- `module3_overtime_predictions`
- `module5_attrition_scores`
- `module6_engagement_scores`
- `module7_anomalies`
- `module8_forecasts`
- `module9_fraud_alerts`

## API Endpoints

- `POST /clean`
- `GET /summary/{employee_id}`
- `GET /risk/attrition`
- `GET /forecast`
- `GET /anomalies`
- `GET /fraud/alerts`
- `POST /nlq`
- `GET /sites`
- `GET /shift-errors`
