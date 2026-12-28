from pathlib import Path
import os, sys
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from forecasting.pipeline import run_forecast
app = FastAPI(title="Way2Agribusiness Price Forecast API", version="1.0.0")
class ForecastRequest(BaseModel):
    periods: int = Field(default=12, ge=1, le=36)
@app.get("/health")
def health():
    return {"status": "ok", "service": "fastapi-price-forecast"}
@app.post("/forecast")
def forecast(request: ForecastRequest):
    csv_path = os.getenv("PRICE_DATA_PATH", str(ROOT / "data" / "monthly_prices.csv"))
    try:
        result = run_forecast(csv_path, periods=request.periods)
        return {"selected_model": result["selected_model"], "metrics": result["metrics"], "cleaning_report": result["cleaning_report"], "forecast": [{"date": row.date.strftime("%Y-%m-%d"), "predicted_price": float(row.predicted_price)} for row in result["forecast"].itertuples(index=False)]}
    except FileNotFoundError:
        raise HTTPException(status_code=400, detail="CSV not found. Add data/monthly_prices.csv or set PRICE_DATA_PATH.")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
