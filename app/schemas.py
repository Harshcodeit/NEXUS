from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, model_validator


Probability = Annotated[float, Field(ge=0, le=1)]


class WeatherInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rainfall_24h_mm: Annotated[float, Field(ge=0, le=1000)]
    rainfall_72h_mm: Annotated[float, Field(ge=0, le=2000)]
    soil_saturation: Probability


class ModelFeatureInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    elevation: Annotated[float, Field(allow_inf_nan=False)]
    slope: Annotated[float, Field(ge=0, le=90, allow_inf_nan=False)]
    aspect: Annotated[float, Field(ge=0, le=360, allow_inf_nan=False)]
    length_m: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    rain_1d: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    rain_3d: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    rain_7d: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    rain_15d: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    rain_30d: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    soil_moisture: Annotated[float, Field(ge=0, allow_inf_nan=False)]


class PredictSegmentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    corridor_id: Annotated[str, Field(min_length=1, max_length=100)]
    weather: WeatherInput | None = None
    segment_ids: list[Annotated[str, Field(min_length=1, max_length=100)]] | None = None
    segment_features: dict[str, ModelFeatureInput] | None = None

    @model_validator(mode="after")
    def validate_prediction_input(self) -> "PredictSegmentRequest":
        if (self.weather is None) == (self.segment_features is None):
            raise ValueError("provide exactly one of weather or segment_features")
        if self.segment_features is not None and not self.segment_features:
            raise ValueError("segment_features must contain at least one segment")
        if self.segment_features is not None and self.segment_ids is not None:
            raise ValueError("segment_ids cannot be combined with segment_features")
        return self


class SegmentPrediction(BaseModel):
    segment_id: str
    risk_score: Probability
    risk_level: str
    high_recall_alert: bool
    shap_factors: dict[str, float]
    top_factors: list["FeatureExplanation"] = Field(default_factory=list)


class FeatureExplanation(BaseModel):
    feature: str
    value: float
    shap_impact: float


class PredictSegmentResponse(BaseModel):
    prediction_id: str
    corridor_id: str
    generated_at: str
    model_status: str
    predictions: list[SegmentPrediction]


class RoutePoint(BaseModel):
    lat: Annotated[float, Field(ge=-90, le=90)]
    lon: Annotated[float, Field(ge=-180, le=180)]


class RouteSegmentRisk(BaseModel):
    segment_id: str
    risk_score: Probability


class SafeRouteResponse(BaseModel):
    route_id: str
    provider: str
    is_mock: bool
    distance_m: int
    duration_s: int
    generalized_cost: float
    max_segment_risk: Probability
    high_risk_segments_avoided: int
    geometry: list[RoutePoint]
    segment_risks: list[RouteSegmentRisk]