import os

from app.services.database import load_road_segments


def main() -> None:
    if not os.getenv("DATABASE_URL"):
        raise RuntimeError("DATABASE_URL must be set to load road segments")
    loaded = load_road_segments()
    print(f"Upserted {loaded} road segments into PostGIS")


if __name__ == "__main__":
    main()
