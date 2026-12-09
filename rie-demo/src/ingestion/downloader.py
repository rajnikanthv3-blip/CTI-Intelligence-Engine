from pathlib import Path
import requests


RAW_DATA_DIR = Path("data/raw/satellite")


def download_file(url, destination):
    """
    Download a file from a URL to the RIE raw-data directory.
    """

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    print(f"Downloading: {destination.name}")

    response = requests.get(
        url,
        stream=True,
        timeout=120,
    )

    response.raise_for_status()

    with open(destination, "wb") as file:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                file.write(chunk)

    print(f"Saved: {destination}")

    return destination