import pandas as pd


class CTIEngine:
    """
    C.T.I. Intelligence Engine — V0.1

    Pipeline:
    1. Data ingestion
    2. Data quality analysis
    3. Data cleaning
    4. Feature extraction
    """

    def __init__(self):
        self.status = "initialized"

    def ingest(self, data):
        """Load input data into the engine."""
        if not isinstance(data, pd.DataFrame):
            data = pd.DataFrame(data)

        self.status = "data_ingested"
        return data

    def data_quality_report(self, data):
        """Analyze basic data quality."""
        missing_values = int(data.isna().sum().sum())
        duplicate_rows = int(data.duplicated().sum())

        total_cells = data.shape[0] * data.shape[1]

        if total_cells > 0:
            completeness = round(
                (1 - missing_values / total_cells) * 100, 2
            )
        else:
            completeness = 0.0

        report = {
            "rows": len(data),
            "columns": len(data.columns),
            "missing_values": missing_values,
            "duplicate_rows": duplicate_rows,
            "completeness_percent": completeness,
        }

        self.status = "quality_analyzed"
        return report

    def clean(self, data):
        """Clean missing values."""
        cleaned = data.copy()

        for column in cleaned.columns:

            if cleaned[column].isna().sum() == 0:
                continue

            if pd.api.types.is_numeric_dtype(cleaned[column]):
                cleaned[column] = cleaned[column].fillna(
                    cleaned[column].median()
                )
            else:
                mode = cleaned[column].mode()

                if not mode.empty:
                    cleaned[column] = cleaned[column].fillna(mode.iloc[0])

        self.status = "data_cleaned"
        return cleaned

    def extract_features(self, data):
        """Extract basic numerical features."""
        numerical_data = data.select_dtypes(include="number")

        features = {
            "row_count": len(data),
            "column_count": len(data.columns),
            "numerical_features": len(numerical_data.columns),
            "missing_values": int(data.isna().sum().sum()),
        }

        self.status = "features_extracted"
        return features

    def run(self, data):
        """Run the complete C.T.I. V0.1 pipeline."""

        # 1. Ingest
        data = self.ingest(data)

        # 2. Data quality analysis
        quality_report = self.data_quality_report(data)

        # 3. Clean
        cleaned_data = self.clean(data)

        # 4. Extract features
        features = self.extract_features(cleaned_data)

        self.status = "completed"

        return {
            "quality_report": quality_report,
            "cleaned_data": cleaned_data,
            "features": features,
            "status": self.status,
        }  
        
    def calculate_intelligence_score(self, data):
        """Calculate prototype C.T.I. intelligence scores."""

        scored = data.copy()

        required_columns = [
            "temperature",
            "pressure",
            "resource_index"
        ]

        # Check that required columns exist
        for column in required_columns:
            if column not in scored.columns:
                raise KeyError(
                    f"Missing required column: {column}"
                )

        # Handle empty input
        if scored.empty:
            scored["intelligence_score"] = pd.Series(
                dtype="float64"
            )
            self.status = "intelligence_scored"
            return scored

        # Validate and clean numerical data
        for column in required_columns:
            if not pd.api.types.is_numeric_dtype(scored[column]):
                raise TypeError(
                    f"{column} must contain numerical data"
                )

            # Convert infinite values to missing values
            scored[column] = scored[column].replace(
                [float("inf"), float("-inf")],
                pd.NA
            )

            # Replace missing values created by infinity
            # with the median of the valid values
            if scored[column].isna().any():
                median = scored[column].median()

                if pd.isna(median):
                    median = 0

                scored[column] = scored[column].fillna(median)

        # Normalize each intelligence input
        for column in required_columns:
            minimum = scored[column].min()
            maximum = scored[column].max()

            if maximum != minimum:
                scored[f"{column}_normalized"] = (
                    (scored[column] - minimum)
                    / (maximum - minimum)
                )
            else:
                scored[f"{column}_normalized"] = 0.5

        # Calculate weighted intelligence score
        scored["intelligence_score"] = (
            scored["temperature_normalized"] * 0.30
            + scored["pressure_normalized"] * 0.20
            + scored["resource_index_normalized"] * 0.50
        ) * 100

        scored["intelligence_score"] = (
            scored["intelligence_score"].clip(0, 100).round(2)
        )

        self.status = "intelligence_scored"

        return scored

    def classify_intelligence(self, data):
        """Classify C.T.I. intelligence scores."""

        classified = data.copy()

        def classify_score(score):
            if score < 25:
                return "LOW"
            elif score < 50:
                return "MODERATE"
            elif score < 75:
                return "HIGH"
            else:
                return "VERY HIGH"

        classified["intelligence_class"] = (
            classified["intelligence_score"].apply(classify_score)
        )

        self.status = "intelligence_classified"

        return classified