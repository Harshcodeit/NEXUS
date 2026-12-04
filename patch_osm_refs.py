import osmnx as ox
import geopandas as gpd
import pandas as pd

# 1. Load your existing segments.geojson
gdf_seg = gpd.read_file("segments.geojson")

# 2. Re-fetch the exact same OSM graph around your segments' bounding box
minx, miny, maxx, maxy = gdf_seg.total_bounds
pad = 0.01
BBOX = (minx - pad, miny - pad, maxx + pad, maxy + pad)

G = ox.graph_from_bbox(bbox=BBOX, network_type="drive", custom_filter='["highway"~"trunk|primary|secondary"]')
edges = ox.graph_to_gdfs(G, nodes=False).reset_index()  # has u, v, key, osmid, oneway, name, ref

# Normalize osmid (can be list if simplified) to primary integer/string ID
edges["osm_way_id"] = edges["osmid"].apply(lambda x: x[0] if isinstance(x, list) else x)
edges["oneway"] = edges.get("oneway", False).fillna(False).astype(bool)
edges["road_ref"] = edges.get("ref", "").fillna("").astype(str)
edges["road_name"] = edges.get("name", "").fillna("").astype(str)

# 3. Spatial join in UTM (EPSG:32645) to attach nearest OSM edge metadata to each existing segmentId
seg_utm = gdf_seg.to_crs(epsg=32645)
edges_utm = edges[["u", "v", "osm_way_id", "oneway", "road_ref", "road_name", "geometry"]].to_crs(epsg=32645)

joined = gpd.sjoin_nearest(seg_utm, edges_utm, how="left", distance_col="match_dist_m")
joined = joined.drop_duplicates(subset=["segmentId"]).to_crs(epsg=4326)

# Add start/end coordinates & direction flag
joined["start_lon"] = joined.geometry.apply(lambda g: round(g.coords[0][0], 6))
joined["start_lat"] = joined.geometry.apply(lambda g: round(g.coords[0][1], 6))
joined["end_lon"] = joined.geometry.apply(lambda g: round(g.coords[-1][0], 6))
joined["end_lat"] = joined.geometry.apply(lambda g: round(g.coords[-1][1], 6))
joined["direction"] = joined["oneway"].apply(lambda ow: "forward" if ow else "bidirectional")

# Drop spatial join index column if present
if "index_right" in joined.columns:
    joined = joined.drop(columns=["index_right"])

# 4. Overwrite segments.geojson with full OSM metadata & export segment_osm_mapping.csv
joined.to_file("segments.geojson", driver="GeoJSON")

csv_cols = [
    "segmentId", "osm_way_id", "u", "v", "direction", "oneway",
    "highway", "road_ref", "road_name", "length_m",
    "start_lon", "start_lat", "end_lon", "end_lat"
]
joined[csv_cols].to_csv("segment_osm_mapping.csv", index=False)
print(f"Updated segments.geojson ({len(joined)} rows) and created segment_osm_mapping.csv")