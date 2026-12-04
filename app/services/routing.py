import math

from fastapi import HTTPException

from app.schemas import RoutePoint, SafeRouteResponse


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


def _haversine_m(origin: RoutePoint, destination: RoutePoint) -> float:
    lat1, lat2 = math.radians(origin.lat), math.radians(destination.lat)
    delta_lat = lat2 - lat1
    delta_lon = math.radians(destination.lon - origin.lon)
    value = math.sin(delta_lat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(delta_lon / 2) ** 2
    return 6_371_000 * 2 * math.atan2(math.sqrt(value), math.sqrt(1 - value))


def build_mock_route(origin_value: str, destination_value: str, alpha: float, r_max: float) -> SafeRouteResponse:
    origin = _parse_point(origin_value, "origin")
    destination = _parse_point(destination_value, "destination")
    candidates = [
        {
            "route_id": "mock-direct",
            "distance_factor": 1.18,
            "duration_factor": 1.18,
            "risks": [("NER-MOCK-101", 0.42), ("NER-MOCK-102", 0.71), ("NER-MOCK-103", 0.82)],
            "offset": 0.0,
        },
        {
            "route_id": "mock-safer",
            "distance_factor": 1.43,
            "duration_factor": 1.38,
            "risks": [("NER-MOCK-201", 0.44), ("NER-MOCK-202", 0.56), ("NER-MOCK-203", 0.63)],
            "offset": 0.025,
        },
    ]
    viable = [candidate for candidate in candidates if all(risk < r_max for _, risk in candidate["risks"])]
    if not viable:
        raise HTTPException(status_code=404, detail="No route satisfies the requested maximum segment risk")

    straight_distance = _haversine_m(origin, destination)
    for candidate in viable:
        risks = [risk for _, risk in candidate["risks"]]
        candidate["distance_m"] = max(1, round(straight_distance * candidate["distance_factor"]))
        candidate["duration_s"] = max(1, round(candidate["distance_m"] / (35_000 / 3600) * candidate["duration_factor"]))
        candidate["max_risk"] = max(risks)
        candidate["mean_risk"] = sum(risks) / len(risks)
        segment_time_s = candidate["duration_s"] / len(risks)
        candidate["cost"] = sum(
            risk_adjusted_edge_cost(segment_time_s, risk, alpha, r_max)
            for risk in risks
        )

    selected = min(viable, key=lambda candidate: candidate["cost"])
    midpoint = RoutePoint(
        lat=(origin.lat + destination.lat) / 2 + selected["offset"],
        lon=(origin.lon + destination.lon) / 2 + selected["offset"],
    )
    avoided = sum(risk >= r_max for _, risk in candidates[0]["risks"]) if selected["route_id"] != "mock-direct" else 0
    return SafeRouteResponse(
        route_id=selected["route_id"],
        provider="deterministic-mock",
        is_mock=True,
        distance_m=selected["distance_m"],
        duration_s=selected["duration_s"],
        generalized_cost=round(selected["cost"], 2),
        max_segment_risk=selected["max_risk"],
        high_risk_segments_avoided=avoided,
        geometry=[origin, midpoint, destination],
        segment_risks=[{"segment_id": segment_id, "risk_score": risk} for segment_id, risk in selected["risks"]],
    )