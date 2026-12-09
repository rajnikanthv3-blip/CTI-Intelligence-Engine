from datetime import datetime

from pystac_client import Client


STAC_URL = "https://stac.dataspace.copernicus.eu/v1/"


def connect():
    """Connect to the Copernicus Data Space STAC catalogue."""
    return Client.open(STAC_URL)


def search_sentinel2(
    bbox,
    start_date,
    end_date,
    max_items=10,
    max_cloud_cover=20,
):
    """
    Search Sentinel-2 Level-2A imagery.

    bbox:
        [min_lon, min_lat, max_lon, max_lat]

    Dates:
        YYYY-MM-DD
    """

    catalog = connect()

    search = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=bbox,
        datetime=f"{start_date}/{end_date}",
        query={
            "eo:cloud_cover": {
                "lte": max_cloud_cover
            }
        },
        max_items=max_items,
    )

    return list(search.items())


def print_results(items):
    """Print a compact satellite catalogue inventory."""

    print("=" * 70)
    print("RIE SATELLITE CATALOGUE RESULTS")
    print("=" * 70)

    if not items:
        print("No matching Sentinel-2 scenes found.")
        return

    for item in items:
        cloud = item.properties.get("eo:cloud_cover", "N/A")

        print(
            f"{item.id} | "
            f"date={item.datetime} | "
            f"cloud={cloud}%"
        )

    print("=" * 70)
    print(f"Scenes found: {len(items)}")