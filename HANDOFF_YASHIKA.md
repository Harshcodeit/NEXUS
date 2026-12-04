# SmartRoute backend integration handoff

This handoff reflects the artifacts in this workspace as inspected on 2026-12-04. The network data is a 2,950-segment corridor around Sikkim / northern West Bengal; the model feature dataset is a separate 84-row sample, not a row-per-segment coverage of the entire network.

## 1. Corridor and map source

`segments.geojson` is an EPSG:4326 GeoJSON FeatureCollection with 2,950 `LineString` features. Its exact GeoPandas `total_bounds` order is `[min_lon, min_lat, max_lon, max_lat]`:

```text
[88.3548879, 26.8504872, 88.7030126, 27.3826082]
```

Road class values are `trunk`, `primary`, `secondary`, and `secondary_link`. A few GeoJSON properties contain multiple highway values represented as serialized list-like strings, so consumers should normalize those properties instead of assuming every value is a scalar tag. Non-empty `road_ref` values are `MDR`, `NH 717A`, `NH10`, `NH17`, `NH310`, `NH510`, `NH710`, `NH717A`, `NH717B`, `ODR`, `SH`, `SH1`, `SH12`, `SH2`, and `SH7`. Non-empty `road_name` values are `Baluakhani`, `Baluakhani Road`, `Burtuk`, `Coronation Bridge`, `Gangtok - Assam - Pakyong Road`, `Jelep Pass Highway`, `Kranti Road`, `Lava Highway`, `Lower Burtuk Road`, `Melli Bridge`, `Pedong`, `Penlong - Samdong Road`, `R. C. M. Road`, `RANGPO-GANGTOK Rd`, `Rannipool - Rumtek - Sirwani Road`, `Sevoke Road`, `Sirwani Bridge`, and `Takdah Road`.

The supplied extraction workflow describes an OpenStreetMap driving graph from OSMnx (`network_type="drive"`, custom filter `["highway"~"trunk|primary|secondary"]`). It partitions the network into approximately 500 m segments in EPSG:32645 and reprojects the final geometries to EPSG:4326. Most lengths in the resulting file are 500 m; shorter pieces occur at road ends. To reproduce or refresh the OSM graph, download the matching North-East India extract:

```text
https://download.geofabrik.de/asia/india/north-eastern-zone-latest.osm.pbf
```

The PBF is a time-varying OSM snapshot. Use a matching graph/extract version when regenerating way and node mappings; nearest-edge matches should be checked when the extract changes.

## 2. Road segments and directed OSM mapping

The GeoJSON property schema includes:

| Property | Meaning |
| --- | --- |
| `segmentId` | Stable segment key, e.g. `SEG_00000` |
| `osm_way_id` | Matched OSM way identifier |
| `u`, `v` | OSM graph endpoint node IDs |
| `direction` | `forward` or `bidirectional` |
| `oneway` | OSM directed-edge boolean |
| `length_m` | Segment length in meters |
| `highway`, `road_ref`, `road_name` | OSM road classification and labels |
| `start_lon`, `start_lat`, `end_lon`, `end_lat` | Endpoints in EPSG:4326 |
| `geometry` | GeoJSON `LineString`, EPSG:4326 |

`segment_osm_mapping.csv` is already generated. Its headers are `segmentId, osm_way_id, u, v, direction, oneway, highway, road_ref, road_name, length_m, start_lon, start_lat, end_lon, end_lat`. It contains 2,950 rows, with no duplicate segment IDs, and its segment-ID set exactly matches the GeoJSON. The required OSM way/node/direction properties are populated in the GeoJSON, so no enrichment or reassignment of existing `segmentId` values is needed.

For OSRM matching, use `osm_way_id` and the `(u, v)` node pair together, then respect `direction`/`oneway`: a `forward` mapping is not equivalent to a reverse edge; a `bidirectional` way may correspond to two directed graph edges. The mapping is a candidate correspondence to OSM graph edges, not proof that the deployed OSRM graph uses the same edge IDs or OSM snapshot.

The PostGIS table is `road_segments`. It has explicit columns for `segment_id`, `osm_way_id`, `u`, `v`, `direction`, `oneway`, `length_m`, `geom geometry(LineString,4326)`, and `static_features JSONB`. The API startup importer upserts the GeoJSON when `DATABASE_URL` is configured. To run it explicitly from the repository root, set `DATABASE_URL` and run `python -m db.load_segments`. Migration `002_road_segment_osm_columns.sql` adds the OSM mapping columns to an existing schema; the Docker init scripts run migrations only when the database volume is first initialized, so apply migration 002 manually to an already-initialized database.

## 3. Model and feature contract

The saved XGBoost artifact declares a `binary:logistic` objective, 10 features, and XGBoost JSON version 3.4.1. Its float-valued tree arrays were normalized from integer JSON tokens to equivalent float tokens so the artifact loads correctly. The model's serialized feature names and order match the API contract exactly. All model feature types are `float`; corresponding parquet columns are `float64`. The tested runtime pins XGBoost 3.4.1 and SHAP 0.54.1.

| Position | Feature | Inferred unit / interpretation | Parquet min | Parquet max | Parquet mean |
| ---: | --- | --- | ---: | ---: | ---: |
| 1 | `elevation` | meters | 175 | 2196 | 986.8333333333 |
| 2 | `slope` | degrees | 0.83 | 42.21 | 22.6004761905 |
| 3 | `aspect` | degrees | 0 | 358.76 | 184.6628571429 |
| 4 | `length_m` | meters | 160.15 | 500 | 486.4338095238 |
| 5 | `rain_1d` | accumulated rainfall, presumed mm | 0 | 176.2 | 23.7511904762 |
| 6 | `rain_3d` | accumulated rainfall, presumed mm | 0 | 309 | 70.1666666667 |
| 7 | `rain_7d` | accumulated rainfall, presumed mm | 0.2 | 526.3 | 167.1178571429 |
| 8 | `rain_15d` | accumulated rainfall, presumed mm | 0.2 | 920.4 | 302.3380952381 |
| 9 | `rain_30d` | accumulated rainfall, presumed mm | 8.5 | 1439.9 | 545.2035714286 |
| 10 | `soil_moisture` | fraction / unitless | 0.21 | 0.434 | 0.4001309524 |

The parquet metadata records numeric types, but does not encode physical units. The table's units are the physical conventions suggested by feature names and values; confirm them against the upstream raster/weather processing before relying on thresholds operationally. Request features must be supplied in the exact order above (the API constructs the model matrix in that order).

The API marks `high_recall_alert: true` when risk probability is at least `0.45`. This is the alert threshold, not a calibrated closure guarantee. `OSRM_R_MAX` defaults to `0.75`; reaching or exceeding it is the hard road-closure cutoff for routing updates. Do not equate the two thresholds.

The service uses `shap.TreeExplainer` in raw model-output mode. Each `shap_impact` is an additive contribution to the model's raw margin/log-odds relative to the explainer's baseline: positive values raise the predicted landslide score and negative values lower it. The sum of all feature impacts plus the baseline is the raw margin; applying the logistic sigmoid yields the probability. `shap_factors` includes all ten features; `top_factors` presents the three largest absolute contributions. These are not probability-point changes.

Example model-backed request:

```json
{
  "corridor_id": "ner-integration-test",
  "segment_features": {
    "SEG_02555": {
      "elevation": 314.0,
      "slope": 23.34,
      "aspect": 331.25,
      "length_m": 500.0,
      "rain_1d": 43.3,
      "rain_3d": 96.2,
      "rain_7d": 504.6,
      "rain_15d": 710.8,
      "rain_30d": 1195.2,
      "soil_moisture": 0.426
    }
  }
}
```

Send this contract to `POST /predict-segment`; `POST /predict-corridor` accepts the same shape for a batch of segment IDs. Both endpoints require all ten values per segment. The generated `sample_inference_payloads.json` contains 20 request bodies taken from the parquet rows.

## 4. Test data and validation summary

`ner_features.parquet` contains 84 rows and 15 columns: `segmentId`, `event_date`, `label`, `lat`, `lon`, and the ten model features. It has 42 Class 0 / label 0 rows and 42 Class 1 / label 1 rows. Exact date range: **2007-05-23 through 2016-10-15**.

| Time split | Date rule | Rows | Class 0 | Class 1 |
| --- | --- | ---: | ---: | ---: |
| Train | `event_date <= 2014-12-31` | 63 | 33 | 30 |
| Test | `event_date >= 2015-01-01` | 21 | 9 | 12 |

The sample payload JSON contains 20 separate API-ready request bodies using the first 20 parquet records in file order. It retains each source `segmentId`, and supplies the ten feature values in the model contract; labels and dates are deliberately omitted from inference requests.

Run focused validation from the repository root:

```powershell
python -m pytest tests/test_api.py
```

Tests check the actual GeoJSON and mapping schemas, run real parquet feature values through the saved model and SHAP explainer, and verify model-backed endpoint and batch responses.
