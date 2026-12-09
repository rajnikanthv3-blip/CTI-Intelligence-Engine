from pathlib import Path


SUPPORTED_EXTENSIONS = {
    ".tif",
    ".tiff",
    ".shp",
    ".gpkg",
    ".geojson",
    ".csv",
    ".parquet",
    ".nc",
    ".h5",
}


def scan_directory(directory):
    """
    Scan a directory recursively and identify supported geospatial
    and scientific data files.
    """

    directory = Path(directory)

    if not directory.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")

    files = []

    for path in directory.rglob("*"):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            files.append(path)

    return sorted(files)


def print_inventory(directory):
    """
    Print a simple inventory of discovered datasets.
    """

    files = scan_directory(directory)

    print("=" * 60)
    print("RIE DATA INVENTORY")
    print("=" * 60)

    if not files:
        print("No supported datasets found.")
    else:
        for file in files:
            print(f"{file.suffix.lower():8} | {file}")

    print("=" * 60)
    print(f"Total datasets discovered: {len(files)}")