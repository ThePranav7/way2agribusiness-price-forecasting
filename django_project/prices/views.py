import os, json, sys
from pathlib import Path
from django.http import JsonResponse
from django.views.decorators.http import require_GET, require_POST
from django.views.decorators.csrf import csrf_exempt
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from forecasting.pipeline import run_forecast
@require_GET
def health(request):
    return JsonResponse({"status": "ok", "service": "django-price-api"})
@csrf_exempt
@require_POST
def forecast(request):
    try:
        payload = json.loads(request.body or b"{}")
        periods = int(payload.get("periods", 12))
        csv_path = os.getenv("PRICE_DATA_PATH", str(ROOT / "data" / "monthly_prices.csv"))
        result = run_forecast(csv_path, periods=periods)
        return JsonResponse({"selected_model": result["selected_model"], "metrics": result["metrics"], "cleaning_report": result["cleaning_report"], "forecast": [{"date": row.date.strftime("%Y-%m-%d"), "predicted_price": float(row.predicted_price)} for row in result["forecast"].itertuples(index=False)]})
    except FileNotFoundError:
        return JsonResponse({"error": "CSV not found. Add data/monthly_prices.csv or set PRICE_DATA_PATH."}, status=400)
    except Exception as exc:
        return JsonResponse({"error": str(exc)}, status=400)
