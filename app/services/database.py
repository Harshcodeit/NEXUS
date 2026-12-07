import json
import os
from datetime import datetime
from pathlib import Path

import psycopg
from psycopg.types.json import Jsonb

from app.schemas import SegmentPrediction


def load_road_segments(geojson_path: str | Path | None = None) -> int:
    database_url = os.getenv("DATABASE_URL")
    source = Path(
        geojson_path
        or os.getenv("SEGMENTS_GEOJSON")
        or Path(__file__).resolve().parents[2] / "segments.geojson"
    )
    if not database_url:
        return 0
    if not source.is_file():
        raise FileNotFoundError(f"Road segment GeoJSON not found: {source}")

    with source.open(encoding="utf-8") as geojson_file:
        collection = json.load(geojson_file)

    loaded = 0
    with psycopg.connect(database_url) as connection:
        for feature in collection.get("features", []):
            properties = feature.get("properties") or {}
            segment_id = properties.get("segmentId")
            geometry = feature.get("geometry")
            if not segment_id or not geometry:
                continue
            static_features = {key: value for key, value in properties.items() if key != "segmentId"}
            connection.execute(
                """
                INSERT INTO road_segments (
                    segment_id, osm_way_id, u, v, direction, oneway, length_m, geom, static_features
                )
                VALUES (
                    %s, %s, %s, %s, %s, %s, %s,
                    ST_SetSRID(ST_GeomFromGeoJSON(%s), 4326), %s
                )
                ON CONFLICT (segment_id) DO UPDATE
                SET osm_way_id = EXCLUDED.osm_way_id,
                    u = EXCLUDED.u,
                    v = EXCLUDED.v,
                    direction = EXCLUDED.direction,
                    oneway = EXCLUDED.oneway,
                    length_m = EXCLUDED.length_m,
                    geom = EXCLUDED.geom,
                    static_features = EXCLUDED.static_features
                """,
                (
                    segment_id,
                    properties.get("osm_way_id"),
                    properties.get("u"),
                    properties.get("v"),
                    properties.get("direction"),
                    properties.get("oneway"),
                    properties.get("length_m"),
                    json.dumps(geometry),
                    Jsonb(static_features),
                ),
            )
            loaded += 1
    return loaded


def persist_predictions(predictions: list[SegmentPrediction], observed_at: datetime) -> int:
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        return 0

    stored = 0
    with psycopg.connect(database_url) as connection:
        for prediction in predictions:
            result = connection.execute(
                """
                INSERT INTO segment_risk_live (segment_id, observed_at, r_e, shap_factors)
                SELECT segment_id, %s, %s, %s
                FROM road_segments
                WHERE segment_id = %s
                """,
                (
                    observed_at,
                    prediction.risk_score,
                    Jsonb(prediction.shap_factors),
                    prediction.segment_id,
                ),
            )
            stored += result.rowcount
    return stored


def persist_predictions_with_risk_updates(
    predictions: list[SegmentPrediction],
    observed_at: datetime,
    risk_delta_threshold: float,
    r_max: float,
) -> tuple[int, list[dict[str, str | float | None]]]:
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        return 0, []

    stored = 0
    updates: list[dict[str, str | float | None]] = []
    with psycopg.connect(database_url) as connection:
        for prediction in predictions:
            previous_result = connection.execute(
                """
                SELECT r_e
                FROM segment_risk_live
                WHERE segment_id = %s AND observed_at < %s
                ORDER BY observed_at DESC
                LIMIT 1
                """,
                (prediction.segment_id, observed_at),
            )
            previous_row = previous_result.fetchone()
            previous_risk = float(previous_row[0]) if previous_row else None
            result = connection.execute(
                """
                INSERT INTO segment_risk_live (segment_id, observed_at, r_e, shap_factors)
                SELECT segment_id, %s, %s, %s
                FROM road_segments
                WHERE segment_id = %s
                """,
                (
                    observed_at,
                    prediction.risk_score,
                    Jsonb(prediction.shap_factors),
                    prediction.segment_id,
                ),
            )
            stored += result.rowcount
            if result.rowcount == 0:
                continue

            crossed_cutoff = previous_risk is not None and (
                (previous_risk < r_max <= prediction.risk_score)
                or (previous_risk >= r_max > prediction.risk_score)
            )
            first_blocked_score = previous_risk is None and prediction.risk_score >= r_max
            delta_exceeded = (
                previous_risk is not None
                and abs(prediction.risk_score - previous_risk) >= risk_delta_threshold
            )
            if crossed_cutoff or first_blocked_score or delta_exceeded:
                updates.append(
                    {
                        "segment_id": prediction.segment_id,
                        "previous_risk": previous_risk,
                        "risk_score": prediction.risk_score,
                        "r_max": r_max,
                    }
                )
    return stored, updates


def get_route_segment_risks(geometry: dict[str, object]) -> list[dict[str, str | float | None]]:
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        return []

    with psycopg.connect(database_url) as connection:
        rows = connection.execute(
            """
            WITH route AS (
                SELECT ST_SetSRID(ST_GeomFromGeoJSON(%s), 4326)::geography AS geom
            ), latest_risk AS (
                SELECT DISTINCT ON (segment_id) segment_id, r_e
                FROM segment_risk_live
                ORDER BY segment_id, observed_at DESC
            )
            SELECT rs.segment_id, lr.r_e
            FROM road_segments AS rs
            LEFT JOIN latest_risk AS lr USING (segment_id)
            CROSS JOIN route
            WHERE ST_DWithin(rs.geom::geography, route.geom, 20)
            """,
            (json.dumps(geometry),),
        ).fetchall()

    return [
        {
            "segment_id": str(segment_id),
            "risk_score": float(risk_score) if risk_score is not None else None,
        }
        for segment_id, risk_score in rows
    ]