import math
import os

import httpx
from fastapi import HTTPException

from app.schemas import RoutePoint, SafeRouteResponse
from app.services.database import get_route_segment_risks


def risk_adjusted_edge_cost(travel_time_s: float, risk_score: float, alpha: float, r_max: float = 0.75) -> float:
    if risk_score >= r_max:
        return math.inf
    return travel_time_s * (1 + alpha * risk_score)


def _parse_point(value: str, parameter: str) -> RoutePoint:
    try:
        lat_text, lon_text = value.split(",", maxsplit=1)
        return RoutePoint(lat=float(lat_text), lon=float(lon_text))
    except (ValueError, TypeError) as error:
        raise HTTPException(status_code=422, detail=f"{parameter} must be 'latitude,longitude'") from error


def build_safe_route(origin_value: str, destination_value: str, alpha: float, r_max: float) -> SafeRouteResponse:
    origin = _parse_point(origin_value, "origin")
    destination = _parse_point(destination_value, "destination")
    base_url = os.getenv("OSRM_BASE_URL", "").rstrip("/")
    if not base_url:
        raise HTTPException(status_code=503, detail="OSRM_BASE_URL is not configured")

    coordinates = f"{origin.lon},{origin.lat};{destination.lon},{destination.lat}"
    try:
        response = httpx.get(
            f"{base_url}/route/v1/driving/{coordinates}",
            params={"overview": "full", "geometries": "geojson", "alternatives": "true"},
            timeout=float(os.getenv("OSRM_TIMEOUT_S", "5")),
        )
        response.raise_for_status()
        payload = response.json()
    except httpx.TimeoutException as error:
        raise HTTPException(status_code=504, detail="OSRM request timed out") from error
    except httpx.RequestError as error:
        raise HTTPException(status_code=502, detail="OSRM request failed") from error
    except httpx.HTTPStatusError as error:
        raise HTTPException(status_code=502, detail="OSRM returned an HTTP error") from error

    if payload.get("code") != "Ok":
        status = 404 if payload.get("code") == "NoRoute" else 502
        raise HTTPException(status_code=status, detail=payload.get("message", "OSRM could not find a route"))

    candidates = []
    all_candidates = []
    for index, route in enumerate(payload.get("routes", []), start=1):
        geometry = route.get("geometry") or {}
        coordinates = geometry.get("coordinates", [])
        if geometry.get("type") != "LineString" or len(coordinates) < 2:
            continue
        risks = get_route_segment_risks(geometry)
        risk_scores = [float(item["risk_score"]) for item in risks if item["risk_score"] is not None]
        has_unrated_segments = not risks or any(item["risk_score"] is None for item in risks)
        max_risk = max(risk_scores, default=1.0)
        duration_s = float(route["duration"])
        per_segment_time = duration_s / max(len(risk_scores), 1)
        cost = sum(
            risk_adjusted_edge_cost(per_segment_time, risk, alpha, r_max)
            for risk in risk_scores
        ) if risk_scores and max_risk < r_max and not has_unrated_segments else duration_s
        candidate = {
            "route_id": f"osrm-{index}",
            "route": route,
            "geometry": geometry,
            "risks": risks,
            "max_risk": max_risk,
            "has_unrated_segments": has_unrated_segments,
            "cost": cost,
        }
        all_candidates.append(candidate)
        if max_risk < r_max and not has_unrated_segments:
            candidates.append(candidate)

    viable = candidates
    if not viable:
        if any(candidate["has_unrated_segments"] for candidate in all_candidates):
            raise HTTPException(status_code=503, detail="Live risk coverage is incomplete for OSRM alternatives")
        raise HTTPException(status_code=404, detail="No OSRM alternative satisfies the requested maximum segment risk")

    selected = min(viable, key=lambda candidate: candidate["cost"])
    avoided_segments = {
        item["segment_id"]
        for candidate in all_candidates
        if candidate is not selected
        for item in candidate["risks"]
        if item["risk_score"] is not None and float(item["risk_score"]) >= r_max
    }
    route = selected["route"]
    return SafeRouteResponse(
        route_id=selected["route_id"],
        provider="osrm",
        is_mock=False,
        distance_m=round(float(route["distance"])),
        duration_s=round(float(route["duration"])),
        generalized_cost=round(selected["cost"], 2),
        max_segment_risk=selected["max_risk"],
        high_risk_segments_avoided=len(avoided_segments),
        geometry=[RoutePoint(lat=latitude, lon=longitude) for longitude, latitude in selected["geometry"]["coordinates"]],
        segment_risks=selected["risks"],
    )