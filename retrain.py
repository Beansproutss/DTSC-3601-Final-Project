"""Automated Traffic Speed Model Retraining Pipeline.

Downloads historical TomTom traffic CSV files from an AWS S3 bucket,
preprocesses features, trains an XGBoost regression model, evaluates
validation accuracy, and either deploys the updated artifacts to S3 or
sends an alert notification via AWS SNS if accuracy drops below 85%.
"""

import gzip
import io
import os
import boto3
import numpy as np
import pandas as pd
import xgboost as xgb

# Initialize AWS service clients using environment credentials
s3 = boto3.client("s3")
sns = boto3.client("sns")

# Configuration constants for S3 storage and SNS alerting
BUCKET = "s3-3601-final-project"
DATA_PREFIX = "tomtom/traffic/"
SNS_TOPIC_ARN = os.environ["SNS_TOPIC_ARN"]


def extract_clean_tomtom_traffic_data() -> pd.DataFrame:
    """Fetch and combine all traffic CSV files from the S3 bucket.

    Iterates through all objects under the configured S3 prefix, handles
    optional gzip decompression, reads each CSV into a DataFrame, and
    concatenates non-empty DataFrames into a single dataset.

    Returns:
        pd.DataFrame: Combined raw traffic dataset, or an empty DataFrame
        if no valid CSV files are found.
    """
    # Use a paginator to handle buckets containing more than 1,000 objects
    paginator = s3.get_paginator("list_objects_v2")
    df_list = []

    for page in paginator.paginate(Bucket=BUCKET, Prefix=DATA_PREFIX):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            # Skip non-CSV objects (e.g., folder placeholders or metadata files)
            if not key.endswith(".csv"):
                continue

            # Download object bytes and decompress if stored as gzip
            raw_bytes = s3.get_object(Bucket=BUCKET, Key=key)["Body"].read()
            try:
                data_bytes = gzip.decompress(raw_bytes)
            except gzip.BadGzipFile:
                data_bytes = raw_bytes

            # Parse bytes into a DataFrame and retain non-empty tables
            obj_df = pd.read_csv(io.BytesIO(data_bytes))
            if not obj_df.empty:
                df_list.append(obj_df)

    # Return an empty DataFrame if no data was loaded
    if not df_list:
        return pd.DataFrame()

    # Combine all individual CSV DataFrames into one continuous index
    return pd.concat(df_list, ignore_index=True)


def preprocess_train_data(combined_df: pd.DataFrame):
    """Engineer features, split chronologically, and train an XGBoost regressor.

    Assigns unique numeric IDs to latitude/longitude pairs, sorts records
    chronologically to prevent data leakage, removes rows with missing values,
    performs an 80/20 train-test split, and fits an XGBoost model.

    Args:
        combined_df (pd.DataFrame): Raw concatenated traffic data.

    Returns:
        tuple: A 4-element tuple containing:
            - model (xgb.XGBRegressor): Fitted XGBoost regression model.
            - X_test (pd.DataFrame): Validation feature set (last 20% of data).
            - y_test (pd.Series): Validation target speed values.
            - location_lookup (pd.DataFrame): Mapping of coordinates to location_id.
    """
    final_df = combined_df.copy()

    # Assign a unique integer ID to each unique (latitude, longitude) pair
    final_df["location_id"] = final_df.groupby(
        ["latitude", "longitude"]
    ).ngroup()

    # Save coordinate-to-ID mapping table for inference lookups
    location_lookup = (
        final_df[["latitude", "longitude", "location_id"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    # Sort chronologically so train/test split respects time order
    final_df = final_df.sort_values("timestamp").reset_index(drop=True)

    # Encode federal holiday column as a binary indicator (1 = holiday, 0 = regular day)
    final_df["is_holiday"] = (
        final_df["holiday"] != "Not a federal holiday"
    ).astype(int)

    # Define predictor features and target variable
    feature_cols = [
        "location_id",
        "day_of_week",
        "hour",
        "month",
        "school_holiday",
        "free_flow_speed",
        "is_holiday",
        "AADT_2022",
    ]
    target_col = "current_speed"

    # Filter out rows containing null values in any feature or the target column
    valid_rows = (
        final_df[feature_cols].notna().all(axis=1)
        & final_df[target_col].notna()
    )
    df_clean = final_df.loc[valid_rows].copy()

    X = df_clean[feature_cols]
    y = df_clean[target_col]

    # Split chronologically: first 80% for training, most recent 20% for validation
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    # Initialize and train the XGBoost regression model
    model = xgb.XGBRegressor(n_estimators=100, max_depth=5, learning_rate=0.1)
    model.fit(X_train, y_train)

    return model, X_test, y_test, location_lookup


if __name__ == "__main__":
    # Step 1: Extract data from S3 and train the model
    combined_df = extract_clean_tomtom_traffic_data()
    model, X_test, y_test, location_lookup = preprocess_train_data(combined_df)

    # Step 2: Evaluate model performance on the holdout validation set
    preds = model.predict(X_test)
    # Clip y_test denominator at 1e-5 to avoid division-by-zero errors
    mape = np.mean(np.abs((y_test - preds) / np.clip(y_test, 1e-5, None)))
    accuracy = float(1.0 - mape)
    print(f"Validation Accuracy: {accuracy:.2%}")

    # Step 3: Gate production deployment on an 85% accuracy threshold
    if accuracy < 0.85:
        # Notify subscribers via SNS and abort model overwrite
        sns.publish(
            TopicArn=SNS_TOPIC_ARN,
            Subject=f"Model Retrain Alert: Accuracy dropped to {accuracy:.2%}",
            Message=(
                f"Retraining finished with {accuracy:.2%} accuracy (below 85%). "
                "The live model was NOT updated."
            ),
        )
    else:
        # Export model and coordinate lookup table locally, then upload to S3 production path
        model.save_model("xgboost-model.json")
        location_lookup.to_csv("location_lookup.csv", index=False)
        s3.upload_file(
            "xgboost-model.json", BUCKET, "production/xgboost-model.json"
        )
        s3.upload_file(
            "location_lookup.csv", BUCKET, "production/location_lookup.csv"
        )
        print("Model updated in S3!")

