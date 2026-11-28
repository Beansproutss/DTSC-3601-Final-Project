import csv
import json
import os
import boto3
import xgboost as xgb
from traffic_predictor import predict_custom_traffic

# Lambda function designed to predict traffic when our API gateway receives input.

# Define environment variables for necessary credentials and model handling
s3 = boto3.client("s3")
MODEL_BUCKET = os.environ["MODEL_BUCKET"]
MODEL_KEY = os.environ["MODEL_KEY"]
LOCAL_MODEL_PATH = "/tmp/model.json"
LOOKUP_KEY = "production/location_lookup.csv"

# Define variables to hold the model so the most recent version can be found
cached_model = None
cached_lookup = {}
last_modified = None


def _get_latest_model():
    """
    Retrieves and caches the latest XGBoost model and location lookup from S3 when uncached or updated.

    Args: None

    Returns:
        (model, lookup): tuple[xgb.XGBRegressor, dict[tuple[float, float], int]]: A tuple containing the cached XGBoost regressor model and a dictionary mapping (latitude, longitude) 
        coordinate pairs to integer location IDs.
    """

    # Reference module-level cache variables
    global cached_model, cached_lookup, last_modified

    # Fetch S3 object metadata to check when the model was last updated
    meta = s3.head_object(Bucket=MODEL_BUCKET, Key=MODEL_KEY)
    s3_timestamp = meta["LastModified"]

    # Download and reload artifacts if uncached or if a newer model exists in S3
    if cached_model is None or s3_timestamp != last_modified:
        s3.download_file(MODEL_BUCKET, MODEL_KEY, "/tmp/xgboost-model.json")
        s3.download_file(MODEL_BUCKET, LOOKUP_KEY, "/tmp/location_lookup.csv")

        # Load the XGBoost model from disk
        model = xgb.XGBRegressor()
        model.load_model("/tmp/xgboost-model.json")

        # Parse (latitude, longitude) -> location_id mapping from CSV
        lookup = {}
        with open("/tmp/location_lookup.csv", "r") as f:
            for row in csv.DictReader(f):
                lookup[(float(row["latitude"]), float(row["longitude"]))] = int(row["location_id"])

        # Update module-level cache and timestamp
        cached_model = model
        cached_lookup = lookup
        last_modified = s3_timestamp

    return cached_model, cached_lookup

def lambda_handler(event, context):
    """
    AWS Lambda entry point that parses a traffic prediction request, validates input parameters, and returns predicted speed and traffic level.

    Args:
        event: dict: API Gateway event payload containing a JSON string or dict under "body" with "timestamp" and "location_id".
        context: LambdaContext: AWS Lambda runtime context object.

    Returns:
        response: dict: HTTP response dictionary with "statusCode", "headers", and JSON-serialized "body" containing predicted speed and traffic level or an error message.
    """
    # Parse request body whether passed as a JSON string (API Gateway) or dict (direct invoke)
    raw_body = event.get("body")
    if isinstance(raw_body, str):
        body = json.loads(raw_body)
    elif isinstance(raw_body, dict):
        body = raw_body
    else:
        body = {}

    # Extract required prediction inputs
    dt_input = body.get("timestamp")
    location_id = body.get("location_id")

    # Return 400 Bad Request if either required field is missing
    if dt_input is None or location_id is None:
        return {
            "statusCode": 400,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps({"error": "Missing 'timestamp' or 'location_id'."}),
        }

    # Ensure location_id can be cast to an integer
    try:
        location_id = int(location_id)
    except (TypeError, ValueError):
        return {
            "statusCode": 400,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps({"error": "'location_id' must be an integer."}),
        }

    # Load the cached model (or refresh from S3 if updated) and run inference
    model, cached_lookup = _get_latest_model()
    predicted_speed, traffic_level = predict_custom_traffic(model, location_id, dt_input)

    # Return formatted prediction response
    return {
        "statusCode": 200,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps({
            "predicted_speed": round(float(predicted_speed), 2),
            "traffic_level": traffic_level,
        }),
    }

