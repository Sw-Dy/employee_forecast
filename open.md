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