import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score)

# The "javadoc" comments above each def 
# I generated using ChatGPT. I made the def (methods), 
# but I had ChatGPT just give a quick explanation of 
# each so it was more understandable.

# file paths
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
RESULTS_DIR = PROJECT_DIR / "results"
CLEAN_DATA = DATA_DIR / "veoo2p_cleaned.csv"

# features and target
FEATURES = ["dod_occ_code", "paygrade", "svc", "cohort"]
TARGET = "y5_p50_earnings"
CATEGORICAL_FEATURES = ["dod_occ_code", "paygrade", "svc"]
NUMERICAL_FEATURES = ["cohort"]
RANDOM_STATE = 42
TEST_SIZE = 0.20

def load_data():
    """
    Loads the cleaned VEO dataset and separates the
    input features from the target variable.

    Returns:
        tuple: Input features and target earnings.
    """

    df = pd.read_csv(CLEAN_DATA)
    x = df[FEATURES]
    y = df[TARGET]

    print("Dataset shape:", df.shape)
    print("Feature shape:", x.shape)
    print("Target shape:", y.shape)

    return x, y

def split_data(x,y):
    """
    Randomly divides the dataset into training and
    testing subsets.

    Args:
        X (pd.DataFrame): Input features.
        y (pd.Series): Target earnings.

    Returns:
        tuple: Training and testing features and targets.
    """

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)

    print("\nDATA SPLIT")
    print("-" * 50)
    print("Training records:", len(x_train))
    print("Testing records:", len(x_test))

    return x_train, x_test, y_train, y_test

def create_preprocessor():
    """
    Creates a preprocessing transformer that encodes
    categorical features and scales numerical features.

    Returns:
        ColumnTransformer: Feature preprocessing transformer.
    """

    preprocessor = ColumnTransformer(transformers=[("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES), ("numerical", StandardScaler(), NUMERICAL_FEATURES)])

    return preprocessor

def create_models():
    """
    Initializes the baseline regression models used
    to establish initial predictive performance.

    Returns:
        dict: Model names and regression estimators.
    """

    models = {"Dummy Regressor": DummyRegressor(strategy="mean"), "Linear Regression": LinearRegression()}

    return models

def evaluate_model(y_test, predictions):
    """
    Calculates regression performance metrics by
    comparing actual and predicted earnings.

    Args:
        y_test (pd.Series): Actual earnings.
        predictions (np.ndarray): Predicted earnings.

    Returns:
        dict: MAE, RMSE, and R-squared scores.
    """

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    return{"MAE": mae, "RMSE": rmse, "R2": r2}

def train_models(x_train, x_test, y_train, y_test):
    """
    Trains and evaluates each regression model using
    a preprocessing and prediction pipeline.

    Args:
        X_train (pd.DataFrame): Training features.
        X_test (pd.DataFrame): Testing features.
        y_train (pd.Series): Training targets.
        y_test (pd.Series): Testing targets.

    Returns:
        pd.DataFrame: Model performance results.
    """

    models = create_models()
    results = []

    for name, model in models.items():
        print(f"\nTRAINING: {name}")
        print("-" * 50)

        pipeline = Pipeline([
            ("preprocessor", create_preprocessor()),
            ("model", model)
        ])
        
        # training
        pipeline.fit(x_train, y_train)

        # predictions
        predictions = pipeline.predict(x_test)

        # eval
        metrics = evaluate_model(y_test, predictions)
        metrics["Model"] = name
        results.append(metrics)

        print(f"MAE: ${metrics['MAE']:,.2f}")
        print(f"RMSE: ${metrics['RMSE']:,.2f}")
        print(f"R2: {metrics['R2']:.4f}")

    return pd.DataFrame(results)

def main():
    """
    Runs the baseline model training and evaluation
    process and saves the performance results.
    """

    RESULTS_DIR.mkdir(exist_ok=True)

    x, y = load_data()
    x_train, x_test, y_train, y_test = split_data(x, y)
    results = train_models(x_train, x_test, y_train, y_test)
    results = results[["Model", "MAE", "RMSE", "R2"]]

    print("\nBASELINE MODEL RESULTS")
    print("-" * 60)
    print(results.round(4).to_string(index=False))

    results.to_csv(RESULTS_DIR / "baseline_results.csv", index=False)

    print("\nBaseline model training complete.")

if __name__ == "__main__":
    main()
