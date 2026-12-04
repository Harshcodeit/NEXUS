from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.schemas import FeatureExplanation, PredictSegmentRequest, SegmentPrediction


DEFAULT_SEGMENTS = ("NER-GHY-001", "NER-GHY-002", "NER-SHG-001")
FEATURES = (
    "elevation",
    "slope",
    "aspect",
    "length_m",
    "rain_1d",
    "rain_3d",
    "rain_7d",
    "rain_15d",
    "rain_30d",
    "soil_moisture",
)
ALERT_THRESHOLD = 0.45


@dataclass
class ModelRuntime:
    model: Any
    explainer: Any
    pandas: Any


_model_runtime: ModelRuntime | None = None


def load_model(model_path: str | Path | None = None) -> bool:
    global _model_runtime

    if _model_runtime is not None:
        return True

    path = Path(model_path or Path(__file__).resolve().parents[2] / "xgb_landslide.json")
    if not path.is_file():
        raise FileNotFoundError(f"XGBoost model not found: {path}")

    try:
        import pandas
        import shap
        import xgboost
    except ImportError as error:
        raise RuntimeError("pandas, SHAP, and XGBoost are required for model inference") from error

    model = xgboost.XGBClassifier()
    model.load_model(path)
    if model.get_booster().feature_names != list(FEATURES):
        raise RuntimeError("XGBoost model feature names or order do not match the inference contract")
    _model_runtime = ModelRuntime(
        model=model,
        explainer=shap.TreeExplainer(model, model_output="raw"),
        pandas=pandas,
    )
    return True


def model_is_loaded() -> bool:
    return _model_runtime is not None


def predict_and_explain(segment_features: dict[str, dict[str, float]]) -> list[SegmentPrediction]:
    if _model_runtime is None:
        raise RuntimeError("XGBoost model and SHAP explainer are not loaded")

    predictions = []
    for segment_id, feature_values in segment_features.items():
        frame = _model_runtime.pandas.DataFrame(
            [[feature_values[name] for name in FEATURES]],
            columns=FEATURES,
        )
        risk_score = float(_model_runtime.model.predict_proba(frame)[0][1])
        shap_values = _model_runtime.explainer.shap_values(frame)
        if hasattr(shap_values, "values"):
            shap_values = shap_values.values
        if isinstance(shap_values, list) and getattr(shap_values[0], "ndim", 0) >= 2:
            shap_values = shap_values[-1]
        if getattr(shap_values, "ndim", 0) == 3:
            shap_values = shap_values[:, :, 1]
        if len(shap_values) != 1 or len(shap_values[0]) != len(FEATURES):
            raise RuntimeError("SHAP returned attributions outside the ten-feature contract")
        impacts = [float(value) for value in shap_values[0]]
        top_factors = sorted(
            zip(FEATURES, impacts),
            key=lambda item: abs(item[1]),
            reverse=True,
        )[:3]
        level = "critical" if risk_score >= 0.75 else "high" if risk_score >= 0.6 else "moderate" if risk_score >= 0.35 else "low"
        predictions.append(
            SegmentPrediction(
                segment_id=segment_id,
                risk_score=round(risk_score, 4),
                risk_level=level,
                high_recall_alert=risk_score >= ALERT_THRESHOLD,
                shap_factors={name: round(impact, 4) for name, impact in zip(FEATURES, impacts)},
                top_factors=[
                    FeatureExplanation(
                        feature=name,
                        value=feature_values[name],
                        shap_impact=round(impact, 4),
                    )
                    for name, impact in top_factors
                ],
            )
        )
    return predictions


def _terrain_susceptibility(segment_id: str) -> float:
    known = {
        "NER-GHY-001": 0.20,
        "NER-GHY-002": 0.55,
        "NER-SHG-001": 0.85,
    }
    if segment_id in known:
        return known[segment_id]
    return (sum(map(ord, segment_id)) % 100) / 100


def predict_mock(request: PredictSegmentRequest) -> list[SegmentPrediction]:
    weather = request.weather
    assert weather is not None
    segment_ids = request.segment_ids or list(DEFAULT_SEGMENTS)
    rain_24h_contribution = min(weather.rainfall_24h_mm / 200, 1) * 0.28
    rain_72h_contribution = min(weather.rainfall_72h_mm / 450, 1) * 0.22
    soil_contribution = weather.soil_saturation * 0.28
    predictions = []

    for segment_id in segment_ids:
        terrain_contribution = _terrain_susceptibility(segment_id) * 0.18
        factors = {
            "baseline": 0.04,
            "rainfall_24h_mm": round(rain_24h_contribution, 4),
            "rainfall_72h_mm": round(rain_72h_contribution, 4),
            "soil_saturation": round(soil_contribution, 4),
            "terrain_susceptibility": round(terrain_contribution, 4),
        }
        risk_score = min(sum(factors.values()), 0.99)
        risk_level = "critical" if risk_score >= 0.75 else "high" if risk_score >= 0.6 else "moderate" if risk_score >= 0.35 else "low"
        predictions.append(
            SegmentPrediction(
                segment_id=segment_id,
                risk_score=round(risk_score, 4),
                risk_level=risk_level,
                high_recall_alert=risk_score >= ALERT_THRESHOLD,
                shap_factors=factors,
            )
        )

    return predictions