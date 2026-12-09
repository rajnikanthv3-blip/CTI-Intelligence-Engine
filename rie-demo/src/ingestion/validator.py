from pathlib import Path


def validate_file(path):
    """
    Perform basic validation on an individual dataset file.
    """

    path = Path(path)

    result = {
        "path": str(path),
        "exists": path.exists(),
        "size_bytes": 0,
        "status": "INVALID",
        "message": "",
    }

    if not path.exists():
        result["message"] = "File does not exist."
        return result

    result["size_bytes"] = path.stat().st_size

    if result["size_bytes"] == 0:
        result["message"] = "File is empty."
        return result

    result["status"] = "VALID"
    result["message"] = "Basic validation passed."

    return result


def validate_directory(directory):
    """
    Validate all supported files in a directory.
    """

    directory = Path(directory)

    if not directory.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")

    results = []

    for path in directory.rglob("*"):
        if path.is_file():
            results.append(validate_file(path))

    return results