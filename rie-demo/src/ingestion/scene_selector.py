from datetime import timezone


def score_scene(item):
    """
    Calculate a quality score for a Sentinel-2 scene.

    Higher score = better candidate.
    """

    cloud_cover = item.properties.get("eo:cloud_cover", 100)

    # Lower cloud cover is better.
    cloud_score = max(0, 100 - float(cloud_cover))

    # Prefer newer imagery.
    acquisition_date = item.datetime

    if acquisition_date is not None:
        if acquisition_date.tzinfo is None:
            acquisition_date = acquisition_date.replace(
                tzinfo=timezone.utc
            )

        now = item.datetime

        # Keep date contribution intentionally small.
        date_score = acquisition_date.timestamp() / 10**8
    else:
        date_score = 0

    return cloud_score + date_score


def rank_scenes(items, limit=5):
    """
    Rank scenes from best to worst.
    """

    ranked = sorted(
        items,
        key=score_scene,
        reverse=True,
    )

    return ranked[:limit]