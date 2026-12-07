# Landslide Risk Routing API

FastAPI and PostGIS service for landslide risk prediction and safer routing. The supplied XGBoost model and SHAP explainer load at startup when their dependencies are installed. Legacy requests using aggregated weather remain deterministic mock predictions. The safe-route endpoint remains a mock and is not a real road route.

## Run

Start PostgreSQL/PostGIS and the API:

```bash
docker compose up --build
```

cd repo_path
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000

The API is available at `http://localhost:8000`; interactive OpenAPI docs are at `/docs`. The database initializes its schema on first startup. The local development database credentials are intentionally simple and must be replaced outside local development.
Browser origins are restricted to the local Vite defaults. Set `CORS_ORIGINS` to a comma-separated allowlist when hosting the dispatcher UI elsewhere.

On startup, the API imports `segments.geojson` into `road_segments`, preserving the segment ID, OSM way/node identifiers, directionality, length, geometry, and source properties. The same importer can be run manually with `python -m db.load_segments` after setting `DATABASE_URL`. The model-backed `POST /predict-segment` request requires all ten trained features for each segment; `/predict-corridor` accepts the same payload for batch predictions:

```json
{
  "corridor_id": "assam-meghalaya",
  "segment_features": {
    "SEG_00000": {
      "elevation": 120,
      "slope": 12,
      "aspect": 180,
      "length_m": 98.48,
      "rain_1d": 20,
      "rain_3d": 45,
      "rain_7d": 80,
      "rain_15d": 140,
      "rain_30d": 260,
      "soil_moisture": 0.6
    }
  }
}
```

The GeoJSON contains geometry and basic road properties only; elevation, slope, aspect, rainfall, and soil moisture must be supplied by the caller. Model-backed responses report `model_status: "xgboost-shap"` and include all ten SHAP `shap_factors` (raw-margin/log-odds contributions) plus the top three in `top_factors`. `high_recall_alert` is true at a predicted risk of 0.45 or higher; `OSRM_R_MAX` defaults to 0.75 for hard road-closure updates. If the model or its required libraries cannot be loaded, startup fails instead of silently falling back. Legacy `weather` requests report `model_status: "mock"`.

The serialized model was saved by XGBoost 3.4.1, so that version is pinned in `requirements.txt`. The `ner_features.parquet` test fixture is read directly by tests and requires `pyarrow`.

Run the API tests locally:

```bash
python3 -m pip install -r requirements.txt
python3 -m pytest
```

## API contracts

`POST /predict-segment` and `POST /predict-corridor` accept per-segment model features (above); the latter name is intended for batch corridor calls. `/predict-segment` also accepts legacy corridor weather and optional segment IDs. If IDs are omitted for a legacy request, it returns three deterministic fixture segments. Mock factors are illustrative contributions, not explanations from a trained model.

```bash
curl -X POST http://localhost:8000/predict-segment \
  -H 'content-type: application/json' \
  -d '{"corridor_id":"assam-meghalaya","weather":{"rainfall_24h_mm":120,"rainfall_72h_mm":260,"soil_saturation":0.8}}'
```

`GET /route/safe` accepts `origin` and `destination` as `latitude,longitude`, plus `alpha` and `r_max`. Configure `OSRM_BASE_URL` to point to a compatible OSRM server. The API requests OSRM route alternatives and ranks them using the latest risk records for nearby PostGIS road segments. OSRM alternatives are generated without risk weights, so this selects among returned alternatives rather than guaranteeing a globally safest route.

```bash
curl 'http://localhost:8000/route/safe?origin=26.1445,91.7362&destination=25.5788,91.8933&alpha=1.5&r_max=0.75'
```

When prediction scores are persisted, changes of at least `OSRM_RISK_DELTA_THRESHOLD` (default `0.1`) or a crossing of `OSRM_R_MAX` (default `0.75`) are sent to a FastAPI background task. Set `OSRM_RISK_UPDATE_COMMAND` to an executable available inside the API container; it receives `{"updates": [...]}` on stdin. The command must resolve segment IDs to directed OSRM edges and apply updates to the deployed graph. The hook is intentionally disabled unless configured, and the stock `osrm-customize` command is not invoked directly because this repository has no edge mapping or risk-to-speed update implementation.

## Requirements Status

| Requirement | Status |
| --- | --- |
| PostgreSQL/PostGIS container and `road_segments`, `segment_risk_live` tables | Implemented, including demo road fixtures |
| FastAPI model prediction and safe-route contracts | XGBoost/SHAP inference implemented; safe-route calls OSRM and ranks returned alternatives by stored segment risk |
| Persist predictions and explanation JSON | Implemented for IDs already registered in `road_segments` |
| GeoJSON segment import | Implemented at API startup, with `segmentId`, geometry, and source properties |
| Trained XGBoost and TreeSHAP inference | Implemented using `xgb_landslide.json` and the model's ten declared features; caller supplies feature values |
| North-East India PBF download and OSRM MLD deployment | Not implemented: no extract, edge mapping, OSRM container, or profile is present |
| Risk-adjusted edge costs | Alternatives are scored as `t * (1 + alpha * risk)`; candidates containing risk at or above `r_max` are excluded |
| Risk-change detection and background update handoff | Implemented: triggers on configured risk delta or `r_max` crossing; actual edge mapping and graph customization remain external |
| Dynamic OSRM edge weights and customization | Not implemented: requires a corridor PBF, populated directed edge mappings, a deployed OSRM graph, and a validated update command |
| Real corridor benchmark metrics | Not available until an OSRM server is configured and benchmark routes are run |

The route endpoint calls OSRM when `OSRM_BASE_URL` is configured, but it only ranks alternatives returned by OSRM using the latest nearby stored risks; it does not globally optimize risk-weighted edge costs. Risk changes can be handed to an integration command, but are not yet applied to OSRM edge weights: there is no deployed graph or populated segment-to-edge mapping in this workspace. Route results are not benchmark metrics until tested against the deployed corridor service. Stock OSRM MLD customization does not by itself provide arbitrary per-request `alpha` and `r_max`.
