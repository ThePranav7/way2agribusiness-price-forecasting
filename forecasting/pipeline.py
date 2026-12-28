from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

@dataclass
class ForecastResult:
    model_name: str
    metrics: dict
    forecast: pd.DataFrame
    holdout_actual: pd.Series
    holdout_prediction: pd.Series

def load_monthly_series(path, date_col="date", price_col="price"):
    df = pd.read_csv(path)
    missing = {date_col, price_col} - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")
    df = df[[date_col, price_col]].copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df[price_col] = pd.to_numeric(df[price_col].astype(str).str.replace(",", "", regex=False), errors="coerce")
    df = df.dropna(subset=[date_col, price_col])
    if df.empty:
        raise ValueError("No valid date/price rows found.")
    df["month"] = df[date_col].dt.to_period("M").dt.to_timestamp()
    monthly = df.groupby("month")[price_col].mean().sort_index()
    monthly = monthly.asfreq("MS")
    return monthly.astype(float)

def clean_series(series: pd.Series):
    s = series.copy().astype(float).sort_index()
    s = s[~s.index.duplicated(keep="last")].asfreq("MS")
    missing_before = int(s.isna().sum())
    s = s.interpolate(method="time", limit=2, limit_area="inside").dropna()
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    outlier_mask = ((s < q1 - 3 * iqr) | (s > q3 + 3 * iqr)) if iqr > 0 else pd.Series(False, index=s.index)
    report = {"missing_values_before": missing_before, "missing_values_after": int(s.isna().sum()), "extreme_observation_months": [str(x.date()) for x in s.index[outlier_mask]], "outlier_method": "3 x IQR flag; observations retained pending domain review", "rows_after_cleaning": int(len(s))}
    if (s <= 0).any():
        report["non_positive_prices"] = [str(x.date()) for x in s.index[s <= 0]]
    return s, report

def _smape(y_true, y_pred):
    denom = np.abs(y_true) + np.abs(y_pred)
    return float(np.mean(np.where(denom == 0, 0, 2 * np.abs(y_true-y_pred) / denom)) * 100)

def _mase(y_train, y_true, y_pred, season=12):
    scale = np.mean(np.abs(y_train[season:].values-y_train[:-season].values)) if len(y_train) > season else np.mean(np.abs(np.diff(y_train.values)))
    return float(np.mean(np.abs(y_true.values-y_pred.values))/scale) if np.isfinite(scale) and scale != 0 else float("nan")

def _fit_predict(name, train, steps):
    if name == "SeasonalNaive":
        vals = np.resize(train.iloc[-12:].values, steps) if len(train) >= 12 else np.repeat(train.iloc[-1], steps)
        return vals
    if name == "HoltWinters":
        seasonal = "add" if len(train) >= 24 else None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = ExponentialSmoothing(train, trend="add", damped_trend=True, seasonal=seasonal, seasonal_periods=12 if seasonal else None, initialization_method="estimated").fit(optimized=True)
        return np.asarray(model.forecast(steps))
    if name == "SARIMAX":
        seasonal_order = (1,1,1,12) if len(train) >= 36 else (0,0,0,0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SARIMAX(train, order=(1,1,1), seasonal_order=seasonal_order, enforce_stationarity=False, enforce_invertibility=False).fit(disp=False, maxiter=200)
        return np.asarray(model.forecast(steps))
    raise ValueError(f"Unknown model: {name}")

def compare_models(series, holdout=12):
    if len(series) < 8:
        raise ValueError("At least 8 valid monthly observations are required.")
    test_size = min(holdout, max(2, len(series)//4))
    train, test = series.iloc[:-test_size], series.iloc[-test_size:]
    rows, predictions = [], {}
    for name in ["SeasonalNaive", "HoltWinters", "SARIMAX"]:
        try:
            pred = pd.Series(_fit_predict(name, train, len(test)), index=test.index)
            predictions[name] = pred
            rows.append({"model": name, "MAE": mean_absolute_error(test, pred), "RMSE": mean_squared_error(test, pred)**0.5, "sMAPE_percent": _smape(test.values, pred.values), "MASE": _mase(train, test, pred)})
        except Exception as exc:
            rows.append({"model": name, "error": str(exc)})
    scores = pd.DataFrame(rows)
    valid = scores[scores["MAE"].notna()] if "MAE" in scores else pd.DataFrame()
    if valid.empty:
        raise RuntimeError("All forecasting models failed; inspect data and model errors.")
    winner = str(valid.sort_values("MAE").iloc[0]["model"])
    return train, test, scores, winner, predictions[winner]

def forecast_next(series, periods=12, model_name="HoltWinters"):
    if not 1 <= int(periods) <= 36:
        raise ValueError("periods must be between 1 and 36.")
    values = _fit_predict(model_name, series, int(periods))
    idx = pd.date_range(series.index[-1] + pd.offsets.MonthBegin(1), periods=int(periods), freq="MS")
    return pd.DataFrame({"date": idx, "predicted_price": values})

def run_forecast(csv_path, periods=12, date_col="date", price_col="price"):
    raw = load_monthly_series(csv_path, date_col, price_col)
    clean, cleaning_report = clean_series(raw)
    train, test, scores, winner, best_pred = compare_models(clean)
    return {"cleaning_report": cleaning_report, "metrics": scores.replace({np.nan: None}).to_dict(orient="records"), "selected_model": winner, "forecast": forecast_next(clean, periods, winner), "holdout_actual": test, "holdout_prediction": best_pred}
