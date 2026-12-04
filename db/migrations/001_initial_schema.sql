CREATE EXTENSION IF NOT EXISTS postgis;

CREATE TABLE IF NOT EXISTS road_segments (
    segment_id TEXT PRIMARY KEY,
    geom geometry(LineString, 4326) NOT NULL,
    osm_way_id BIGINT,
    u BIGINT,
    v BIGINT,
    direction TEXT,
    oneway BOOLEAN,
    length_m DOUBLE PRECISION,
    static_features JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS road_segments_geom_gist_idx
    ON road_segments USING GIST (geom);

CREATE TABLE IF NOT EXISTS segment_risk_live (
    segment_id TEXT NOT NULL REFERENCES road_segments(segment_id) ON DELETE CASCADE,
    observed_at TIMESTAMPTZ NOT NULL,
    r_e DOUBLE PRECISION NOT NULL CHECK (r_e >= 0 AND r_e <= 1),
    shap_factors JSONB NOT NULL DEFAULT '{}'::jsonb,
    PRIMARY KEY (segment_id, observed_at)
);

CREATE INDEX IF NOT EXISTS segment_risk_live_latest_idx
    ON segment_risk_live (segment_id, observed_at DESC);

CREATE TABLE IF NOT EXISTS osrm_edge_mapping (
    segment_id TEXT NOT NULL REFERENCES road_segments(segment_id) ON DELETE CASCADE,
    graph_version TEXT NOT NULL,
    from_osm_node BIGINT NOT NULL,
    to_osm_node BIGINT NOT NULL,
    direction SMALLINT NOT NULL CHECK (direction IN (-1, 1)),
    PRIMARY KEY (segment_id, graph_version, from_osm_node, to_osm_node, direction)
);

INSERT INTO road_segments (segment_id, geom, static_features)
VALUES
    (
        'NER-GHY-001',
        ST_GeomFromText('LINESTRING(91.7362 26.1445, 91.78 26.10)', 4326),
        '{"terrain_susceptibility": 0.20, "is_demo": true}'::jsonb
    ),
    (
        'NER-GHY-002',
        ST_GeomFromText('LINESTRING(91.78 26.10, 91.84 26.05)', 4326),
        '{"terrain_susceptibility": 0.55, "is_demo": true}'::jsonb
    ),
    (
        'NER-SHG-001',
        ST_GeomFromText('LINESTRING(91.8933 25.5788, 91.86 25.63)', 4326),
        '{"terrain_susceptibility": 0.85, "is_demo": true}'::jsonb
    )
ON CONFLICT (segment_id) DO NOTHING;