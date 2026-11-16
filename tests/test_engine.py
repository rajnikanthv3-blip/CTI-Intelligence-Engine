import sys
from pathlib import Path

import pandas as pd

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from engine import CTIEngine


def test_engine_ingestion():
    data = pd.DataFrame({
        "temperature": [24.5, 25.1, 26.3],
        "pressure": [101.2, 101.5, 101.1],
        "resource_index": [72, 75, 81]
    })

    engine = CTIEngine()

    result = engine.ingest(data)

    assert len(result) == 3
    assert list(result.columns) == [
        "temperature",
        "pressure",
        "resource_index"
    ]
    assert engine.status == "data_ingested"


def test_engine_pipeline():
    data = pd.DataFrame({
        "temperature": [24.5, 25.1, 26.3, None, 25.8],
        "pressure": [101.2, 101.5, 101.1, 101.3, 101.4],
        "resource_index": [72, 75, 81, 79, 84]
    })

    engine = CTIEngine()

    result = engine.run(data)

    assert result["status"] == "completed"
    assert result["quality_report"]["missing_values"] == 1
    assert result["quality_report"]["rows"] == 5
    assert result["quality_report"]["columns"] == 3
    assert result["features"]["missing_values"] == 0
    assert len(result["cleaned_data"]) == 5


def test_intelligence_scoring():
    data = pd.DataFrame({
        "temperature": [24.5, 25.1, 26.3],
        "pressure": [101.2, 101.5, 101.1],
        "resource_index": [72, 75, 81]
    })

    engine = CTIEngine()

    scored = engine.calculate_intelligence_score(data)

    assert "intelligence_score" in scored.columns
    assert len(scored) == 3
    assert scored["intelligence_score"].between(0, 100).all()
    assert engine.status == "intelligence_scored"


def test_intelligence_classification():
    data = pd.DataFrame({
        "intelligence_score": [10, 35, 60, 85]
    })

    engine = CTIEngine()

    classified = engine.classify_intelligence(data)

    assert list(classified["intelligence_class"]) == [
        "LOW",
        "MODERATE",
        "HIGH",
        "VERY HIGH"
    ]

    assert engine.status == "intelligence_classified"


def test_intelligence_scoring_constant_values():
    data = pd.DataFrame({
        "temperature": [25.0, 25.0, 25.0],
        "pressure": [101.3, 101.3, 101.3],
        "resource_index": [80, 80, 80]
    })

    engine = CTIEngine()

    scored = engine.calculate_intelligence_score(data)

    assert scored["intelligence_score"].tolist() == [
        50.0,
        50.0,
        50.0
    ]

    assert engine.status == "intelligence_scored"


def test_intelligence_scoring_empty_input():
    data = pd.DataFrame(
        columns=[
            "temperature",
            "pressure",
            "resource_index"
        ]
    )

    engine = CTIEngine()

    scored = engine.calculate_intelligence_score(data)

    assert scored.empty
    assert "intelligence_score" in scored.columns
    assert engine.status == "intelligence_scored"

def test_intelligence_scoring_missing_required_column():
    data = pd.DataFrame({
        "temperature": [24.5, 25.1, 26.3],
        "resource_index": [72, 75, 81]
    })

    engine = CTIEngine()

    try:
        engine.calculate_intelligence_score(data)
    except KeyError:
        pass
    else:
        raise AssertionError(
            "Expected KeyError when a required column is missing"
        )

def test_intelligence_scoring_invalid_data_type():
    data = pd.DataFrame({
        "temperature": [24.5, "unknown", 26.3],
        "pressure": [101.2, 101.5, 101.1],
        "resource_index": [72, 75, 81]
    })

    engine = CTIEngine()

    try:
        engine.calculate_intelligence_score(data)
    except (TypeError, ValueError):
        pass
    else:
        raise AssertionError(
            "Expected TypeError or ValueError for invalid numerical data"
        )

def test_duplicate_data_detection():
    data = pd.DataFrame({
        "temperature": [24.5, 25.1, 25.1],
        "pressure": [101.2, 101.5, 101.5],
        "resource_index": [72, 75, 75]
    })

    engine = CTIEngine()

    report = engine.data_quality_report(data)

    assert report["duplicate_rows"] == 1

def test_intelligence_scoring_extreme_values():
    data = pd.DataFrame({
        "temperature": [-1000, 0, 1000],
        "pressure": [-5000, 0, 5000],
        "resource_index": [-10000, 0, 10000]
    })

    engine = CTIEngine()

    scored = engine.calculate_intelligence_score(data)

    assert "intelligence_score" in scored.columns
    assert scored["intelligence_score"].between(0, 100).all()
    assert scored["intelligence_score"].notna().all()

def test_intelligence_scoring_infinite_values():
    data = pd.DataFrame({
        "temperature": [24.5, float("inf"), 26.3],
        "pressure": [101.2, 101.5, float("-inf")],
        "resource_index": [72, 75, 81]
    })

    engine = CTIEngine()

    scored = engine.calculate_intelligence_score(data)

    assert "intelligence_score" in scored.columns
    assert scored["intelligence_score"].notna().all()
    assert scored["intelligence_score"].between(0, 100).all()