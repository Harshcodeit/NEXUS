from contextlib import asynccontextmanager
from datetime import UTC, datetime
import os
from uuid import uuid4

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from app.schemas import PredictSegmentRequest, PredictSegmentResponse, SafeRouteResponse
from app.services.database import load_road_segments, persist_predictions_with_risk_updates
from app.services.prediction import load_model, predict_and_explain, predict_mock
from app.services.routing import build_mock_route
from app.services.osrm_updater import process_risk_updates


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_road_segments()
    load_model()
    yield


app = FastAPI(
    title="Landslide Risk Routing API",
    version="0.1.0",
    description="Mock-first API contracts for landslide risk prediction and safer routing.",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in os.getenv(
            "CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173",
        ).split(",")
        if origin.strip()
    ],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict-segment", response_model=PredictSegmentResponse)
@app.post("/predict-corridor", response_model=PredictSegmentResponse)
def predict_segment(
    request: PredictSegmentRequest,
    background_tasks: BackgroundTasks,
) -> PredictSegmentResponse:
    if request.segment_features is not None:
        try:
            predictions = predict_and_explain(
                {
                    segment_id: features.model_dump()
                    for segment_id, features in request.segment_features.items()
                }
            )
        except RuntimeError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        model_status = "xgboost-shap"
    else:
        predictions = predict_mock(request)
        model_status = "mock"
    observed_at = datetime.now(UTC)
    _, risk_updates = persist_predictions_with_risk_updates(
        predictions,
        observed_at,
        risk_delta_threshold=float(os.getenv("OSRM_RISK_DELTA_THRESHOLD", "0.1")),
        r_max=float(os.getenv("OSRM_R_MAX", "0.75")),
    )
    if risk_updates:
        background_tasks.add_task(process_risk_updates, risk_updates)
    return PredictSegmentResponse(
        prediction_id=str(uuid4()),
        corridor_id=request.corridor_id,
        generated_at=observed_at.isoformat(),
        model_status=model_status,
        predictions=predictions,
    )


@app.get("/route/safe", response_model=SafeRouteResponse)
def safe_route(
    origin: str = Query(description="Origin as latitude,longitude"),
    destination: str = Query(description="Destination as latitude,longitude"),
    alpha: float = Query(default=1.0, ge=0),
    r_max: float = Query(default=0.75, gt=0, le=1),
) -> SafeRouteResponse:
    return build_mock_route(origin, destination, alpha, r_max)