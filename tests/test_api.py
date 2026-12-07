import csv
import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pandas
from fastapi.testclient import TestClient

from app import main as main_module
from app.main import app
from app.schemas import SegmentPrediction
from app.services import database, prediction, routing
from app.services import osrm_updater


ROOT = Path(__file__).resolve().parents[1]
client = TestClient(app)


def test_health() -> None:
    assert client.get("/health").json() == {"status": "ok"}


def test_dashboard_origin_passes_cors_preflight() -> None:
    response = client.options(
        "/predict-segment",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"


def test_prediction_contract_is_deterministic_except_id_and_timestamp() -> None:
    payload = {
        "corridor_id": "assam-meghalaya",
        "weather": {
            "rainfall_24h_mm": 120,
            "rainfall_72h_mm": 260,
            "soil_saturation": 0.8,
        },
        "segment_ids": ["NER-GHY-001", "NER-SHG-001"],
    }

    first = client.post("/predict-segment", json=payload)
    second = client.post("/predict-segment", json=payload)

    assert first.status_code == 200
    first_body = first.json()
    second_body = second.json()
    assert first_body["model_status"] == "mock"
    assert first_body["predictions"] == second_body["predictions"]
    assert [item["segment_id"] for item in first_body["predictions"]] == payload["segment_ids"]
    assert all(0 <= item["risk_score"] <= 1 for item in first_body["predictions"])
    assert all("terrain_susceptibility" in item["shap_factors"] for item in first_body["predictions"])
    assert all(
        item["high_recall_alert"] == (item["risk_score"] >= prediction.ALERT_THRESHOLD)
        for item in first_body["predictions"]
    )


def test_safe_route_calls_osrm_and_respects_hard_risk_cutoff(monkeypatch) -> None:
    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "code": "Ok",
                "routes": [
                    {
                        "distance": 1000,
                        "duration": 100,
                        "geometry": {"type": "LineString", "coordinates": [[91.7, 26.1], [91.8, 26.2]]},
                    },
                    {
                        "distance": 1400,
                        "duration": 160,
                        "geometry": {"type": "LineString", "coordinates": [[91.7, 26.1], [91.8, 26.2]]},
                    },
                ],
            }

    monkeypatch.setenv("OSRM_BASE_URL", "http://osrm:5000")
    osrm_calls = []

    def fake_osrm_get(url, **kwargs):
        osrm_calls.append((url, kwargs))
        return Response()

    monkeypatch.setattr(routing.httpx, "get", fake_osrm_get)
    risk_responses = iter([
        [{"segment_id": "SEG-BLOCKED", "risk_score": 0.82}],
        [{"segment_id": "SEG-SAFE", "risk_score": 0.4}],
    ])
    monkeypatch.setattr(routing, "get_route_segment_risks", lambda geometry: next(risk_responses))
    response = client.get(
        "/route/safe",
        params={
            "origin": "26.1445,91.7362",
            "destination": "25.5788,91.8933",
            "alpha": 1.5,
            "r_max": 0.75,
        },
    )

    assert response.status_code == 200
    route = response.json()
    assert route["is_mock"] is False
    assert route["provider"] == "osrm"
    assert route["route_id"] == "osrm-2"
    assert route["max_segment_risk"] == 0.4
    assert route["high_risk_segments_avoided"] == 1
    assert osrm_calls[0][0] == "http://osrm:5000/route/v1/driving/91.7362,26.1445;91.8933,25.5788"
    assert osrm_calls[0][1]["params"]["alternatives"] == "true"


def test_safe_route_returns_not_found_when_no_candidate_meets_cutoff(monkeypatch) -> None:
    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "code": "Ok",
                "routes": [{
                    "distance": 1000,
                    "duration": 100,
                    "geometry": {"type": "LineString", "coordinates": [[91.7, 26.1], [91.8, 26.2]]},
                }],
            }

    monkeypatch.setenv("OSRM_BASE_URL", "http://osrm:5000")
    monkeypatch.setattr(routing.httpx, "get", lambda *args, **kwargs: Response())
    monkeypatch.setattr(
        routing,
        "get_route_segment_risks",
        lambda geometry: [{"segment_id": "SEG-BLOCKED", "risk_score": 0.82}],
    )
    response = client.get(
        "/route/safe",
        params={
            "origin": "26.1445,91.7362",
            "destination": "25.5788,91.8933",
            "r_max": 0.5,
        },
    )

    assert response.status_code == 404


def test_safe_route_fails_closed_without_live_risk_coverage(monkeypatch) -> None:
    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "code": "Ok",
                "routes": [{
                    "distance": 1000,
                    "duration": 100,
                    "geometry": {"type": "LineString", "coordinates": [[91.7, 26.1], [91.8, 26.2]]},
                }],
            }

    monkeypatch.setenv("OSRM_BASE_URL", "http://osrm:5000")
    monkeypatch.setattr(routing.httpx, "get", lambda *args, **kwargs: Response())
    monkeypatch.setattr(routing, "get_route_segment_risks", lambda geometry: [])
    response = client.get(
        "/route/safe",
        params={
            "origin": "26.1445,91.7362",
            "destination": "25.5788,91.8933",
        },
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "Live risk coverage is incomplete for OSRM alternatives"


def test_prediction_rejects_out_of_range_weather() -> None:
    response = client.post(
        "/predict-segment",
        json={
            "corridor_id": "test",
            "weather": {
                "rainfall_24h_mm": 10,
                "rainfall_72h_mm": 20,
                "soil_saturation": 1.2,
            },
        },
    )

    assert response.status_code == 422


def test_model_prediction_returns_top_shap_factors(monkeypatch) -> None:
    class Pandas:
        @staticmethod
        def DataFrame(rows, columns):
            return SimpleNamespace(columns=columns, rows=rows)

    class Model:
        def predict_proba(self, frame):
            assert list(frame.columns) == list(prediction.FEATURES)
            return [[0.1, 0.9]]

    runtime = SimpleNamespace(
        model=Model(),
        explainer=SimpleNamespace(shap_values=lambda frame: [[0.1, -0.5, 0.2, 0.4, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0]]),
        pandas=Pandas,
    )
    monkeypatch.setattr(prediction, "_model_runtime", runtime)
    monkeypatch.setattr(database, "persist_predictions_with_risk_updates", lambda *args, **kwargs: (0, []))
    features = {name: 1 for name in prediction.FEATURES}

    response = client.post(
        "/predict-segment",
        json={"corridor_id": "test", "segment_features": {"SEG_00000": features}},
    )

    assert response.status_code == 200
    result = response.json()
    assert result["model_status"] == "xgboost-shap"
    assert result["predictions"][0]["risk_score"] == 0.9
    assert list(result["predictions"][0]["shap_factors"]) == list(prediction.FEATURES)
    assert result["predictions"][0]["high_recall_alert"] is True
    assert list(result["predictions"][0]["top_factors"][0]) == [
        "feature",
        "value",
        "shap_impact",
    ]
    assert result["predictions"][0]["top_factors"][0] == {
        "feature": "slope",
        "value": 1,
        "shap_impact": -0.5,
    }


def test_model_prediction_requires_loaded_runtime(monkeypatch) -> None:
    monkeypatch.setattr(prediction, "_model_runtime", None)
    response = client.post(
        "/predict-segment",
        json={
            "corridor_id": "test",
            "segment_features": {"SEG_00000": {name: 1 for name in prediction.FEATURES}},
        },
    )

    assert response.status_code == 503


def test_geojson_segments_are_upserted_into_postgis(monkeypatch, tmp_path) -> None:
    source = tmp_path / "segments.geojson"
    source.write_text(
        '{"features":[{"geometry":{"type":"LineString","coordinates":[[1,2],[3,4]]},'
        '"properties":{"segmentId":"SEG_1","length_m":98.5,"highway":"trunk"}}]}',
        encoding="utf-8",
    )
    statements = []

    class Connection:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def execute(self, query, parameters):
            statements.append((query, parameters))

    monkeypatch.setenv("DATABASE_URL", "postgresql://test")
    monkeypatch.setattr(database.psycopg, "connect", lambda url: Connection())

    assert database.load_road_segments(source) == 1
    assert "ST_GeomFromGeoJSON" in statements[0][0]
    assert "osm_way_id" in statements[0][0]
    assert statements[0][1][0] == "SEG_1"
    assert statements[0][1][1:8] == (None, None, None, None, None, 98.5, '{"type": "LineString", "coordinates": [[1, 2], [3, 4]]}')
    assert statements[0][1][8].obj == {"length_m": 98.5, "highway": "trunk"}


def test_real_geojson_and_osm_mapping_have_required_schema() -> None:
    geojson = json.loads((ROOT / "segments.geojson").read_text(encoding="utf-8"))
    assert len(geojson["features"]) == 2950
    properties = geojson["features"][0]["properties"]
    assert {
        "segmentId",
        "osm_way_id",
        "u",
        "v",
        "direction",
        "oneway",
        "length_m",
        "highway",
        "road_ref",
        "road_name",
    } <= properties.keys()
    assert geojson["features"][0]["geometry"]["type"] == "LineString"

    with (ROOT / "segment_osm_mapping.csv").open(newline="", encoding="utf-8") as mapping_file:
        rows = list(csv.DictReader(mapping_file))
    assert len(rows) == len(geojson["features"])
    assert {
        "segmentId",
        "osm_way_id",
        "u",
        "v",
        "direction",
        "oneway",
        "length_m",
        "start_lon",
        "start_lat",
        "end_lon",
        "end_lat",
    } <= set(rows[0])


def test_sample_inference_file_contains_twenty_contract_requests() -> None:
    payloads = json.loads((ROOT / "sample_inference_payloads.json").read_text(encoding="utf-8"))
    assert len(payloads) == 20
    assert all(list(item) == ["corridor_id", "segment_features"] for item in payloads)
    assert all(
        list(next(iter(item["segment_features"].values()))) == list(prediction.FEATURES)
        for item in payloads
    )


def test_real_parquet_row_runs_through_model_and_segment_endpoint(monkeypatch) -> None:
    assert prediction.load_model(ROOT / "xgb_landslide.json") is True
    data = pandas.read_parquet(ROOT / "ner_features.parquet")
    row = data.iloc[0]
    feature_values = {name: float(row[name]) for name in prediction.FEATURES}
    segment_id = str(row["segmentId"])

    direct = prediction.predict_and_explain({segment_id: feature_values})[0]
    assert 0 <= direct.risk_score <= 1
    assert list(direct.shap_factors) == list(prediction.FEATURES)
    assert {factor.feature for factor in direct.top_factors} <= set(prediction.FEATURES)

    monkeypatch.setattr(
        database,
        "persist_predictions_with_risk_updates",
        lambda *args, **kwargs: (0, []),
    )
    response = client.post(
        "/predict-segment",
        json={
            "corridor_id": "ner-test",
            "segment_features": {segment_id: feature_values},
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["model_status"] == "xgboost-shap"
    assert len(body["predictions"]) == 1
    assert list(body["predictions"][0]["shap_factors"]) == list(prediction.FEATURES)
    assert body["predictions"][0]["high_recall_alert"] == (
        body["predictions"][0]["risk_score"] >= prediction.ALERT_THRESHOLD
    )


def test_predict_corridor_accepts_batch_contract(monkeypatch) -> None:
    monkeypatch.setattr(
        main_module,
        "predict_and_explain",
        lambda segment_features: [
            SegmentPrediction(
                segment_id=segment_id,
                risk_score=0.46,
                risk_level="moderate",
                high_recall_alert=True,
                shap_factors={name: 0.0 for name in prediction.FEATURES},
            )
            for segment_id in segment_features
        ],
    )
    monkeypatch.setattr(database, "persist_predictions_with_risk_updates", lambda *args, **kwargs: (0, []))
    features = {name: 1 for name in prediction.FEATURES}
    response = client.post(
        "/predict-corridor",
        json={
            "corridor_id": "test-corridor",
            "segment_features": {"SEG_A": features, "SEG_B": features},
        },
    )
    assert response.status_code == 200
    assert [item["segment_id"] for item in response.json()["predictions"]] == ["SEG_A", "SEG_B"]


def test_blocked_segment_has_infinite_routing_cost() -> None:
    assert routing.risk_adjusted_edge_cost(100, 0.5, 2) == 200
    assert routing.risk_adjusted_edge_cost(100, 0.75, 2) == float("inf")


def test_prediction_persists_risk_for_registered_segments(monkeypatch) -> None:
    statements = []

    class Result:
        rowcount = 1

    class Connection:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def execute(self, query, parameters):
            statements.append((query, parameters))
            return Result()

    monkeypatch.setenv("DATABASE_URL", "postgresql://test")
    monkeypatch.setattr(database.psycopg, "connect", lambda url: Connection())

    stored = database.persist_predictions(
        [
            SegmentPrediction(
                segment_id="NER-GHY-001",
                risk_score=0.6,
                risk_level="high",
                high_recall_alert=True,
                shap_factors={"rainfall_24h_mm": 0.2},
            )
        ],
        datetime.now(UTC),
    )

    assert stored == 1
    assert len(statements) == 1
    assert "FROM road_segments" in statements[0][0]
    assert statements[0][1][-1] == "NER-GHY-001"


def test_persistence_flags_delta_and_risk_cutoff_crossings(monkeypatch) -> None:
    class Result:
        rowcount = 1

        def fetchone(self):
            return (0.7,)

    class Connection:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def execute(self, query, parameters):
            return Result()

    monkeypatch.setenv("DATABASE_URL", "postgresql://test")
    monkeypatch.setattr(database.psycopg, "connect", lambda url: Connection())
    predictions = [
        SegmentPrediction(
            segment_id="NER-GHY-001",
            risk_score=0.76,
            risk_level="critical",
            high_recall_alert=True,
            shap_factors={"rain_3d": 0.4},
        )
    ]

    stored, updates = database.persist_predictions_with_risk_updates(
        predictions,
        datetime.now(UTC),
        risk_delta_threshold=0.1,
        r_max=0.75,
    )

    assert stored == 1
    assert updates == [
        {
            "segment_id": "NER-GHY-001",
            "previous_risk": 0.7,
            "risk_score": 0.76,
            "r_max": 0.75,
        }
    ]


def test_osrm_update_hook_passes_json_to_configured_command(monkeypatch) -> None:
    calls = []
    monkeypatch.setenv("OSRM_RISK_UPDATE_COMMAND", "risk-updater --stdin")
    monkeypatch.setattr(osrm_updater.subprocess, "run", lambda *args, **kwargs: calls.append((args, kwargs)))
    updates = [{"segment_id": "SEG_1", "previous_risk": 0.2, "risk_score": 0.8, "r_max": 0.75}]

    osrm_updater.process_risk_updates(updates)

    assert calls[0][0][0] == ["risk-updater", "--stdin"]
    assert '"segment_id": "SEG_1"' in calls[0][1]["input"]