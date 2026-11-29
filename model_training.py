import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import (train_test_split, KFold, cross_validate, GridSearchCV)
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor, AdaBoostRegressor
from sklearn.compose import TransformedTargetRegressor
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
    Initializes the regression models used to predict
    civilian earnings and compare predictive performance.

    Returns:
        dict: Model names and regression estimators.
    """

    models = {
        "Dummy Regressor": DummyRegressor(
            strategy="mean"
        ),

        "Linear Regression": LinearRegression(),

        "Ridge Regression": Ridge(
            alpha=1.0
        ),

        "Decision Tree": DecisionTreeRegressor(
            random_state=RANDOM_STATE
        ),

        "Support Vector Regression": TransformedTargetRegressor(
            regressor=SVR(kernel="rbf"),
            transformer=StandardScaler()
        ),

        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            random_state=RANDOM_STATE
        ),

        "AdaBoost": AdaBoostRegressor(
            n_estimators=50,
            random_state=RANDOM_STATE
        )
    }

    return models

def create_parameter_grids():
    """
    Defines the hyperparameter search spaces for
    regression models requiring optimization.

    Returns:
        dict: Model names and corresponding
            hyperparameter search grids.
    """

    parameter_grids = {
        "Ridge Regression": {
            "model__alpha": [0.01, 0.1, 1, 10, 100]
        },

        "Decision Tree": {
            "model__max_depth": [3, 5, 10, None],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 4]
        },

        "Support Vector Regression": [
            {
                "model__regressor__kernel": ["rbf"],
                "model__regressor__C": [0.1, 1, 10, 100],
                "model__regressor__gamma": [
                    "scale", 0.01, 0.1, 1
                ],
                "model__regressor__epsilon": [
                    0.01, 0.1, 0.2
                ]
            },
            {
                "model__regressor__kernel": ["linear"],
                "model__regressor__C": [0.1, 1, 10, 100],
                "model__regressor__epsilon": [
                    0.01, 0.1, 0.2
                ]
            }
        ],

        "Random Forest": {
            "model__n_estimators": [50, 100, 200],
            "model__max_depth": [5, 10, None],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_features": [1.0, "sqrt"]
        },

        "AdaBoost": {
            "model__n_estimators": [50, 100, 200],
            "model__learning_rate": [0.01, 0.1, 0.5, 1]
        }
    }

    return parameter_grids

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

def  cross_validate_models(x_train, y_train):
    """
    Evaluates regression models using five-fold
    cross-validation on the training dataset.

    Args:
        x_train (pd.DataFrame): Training features.
        y_train (pd.Series): Training targets.

    Returns:
        pd.DataFrame: Average cross-validation metrics
            and their standard deviations.
    """

    models = create_models()
    results = []
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"MAE": "neg_mean_absolute_error", "RMSE": "neg_root_mean_squared_error", "R2": "r2"}

    for name, model in models.items():
        print(f"\nCROSS VALIDATING: {name}")
        print("-" * 50)

        pipeline = Pipeline([("preprocessor", create_preprocessor()), ("model", model)])
        scores = cross_validate(pipeline, x_train, y_train, cv=cv, scoring=scoring, error_score="raise")
        metrics = {
            "Model": name,
            "Mean MAE": -scores["test_MAE"].mean(),
            "MAE Std": scores["test_MAE"].std(),
            "Mean RMSE": -scores["test_RMSE"].mean(),
            "RMSE Std": scores["test_RMSE"].std(),
            "Mean R2": scores["test_R2"].mean(),
            "R2 Std": scores["test_R2"].std()
        }

        results.append(metrics)

        print(f"Mean MAE: ${metrics['Mean MAE']:,.2f}")
        print(f"Mean RMSE: ${metrics['Mean RMSE']:,.2f}")
        print(f"Mean R2: {metrics['Mean R2']:.4f}")

    return pd.DataFrame(results)

def tune_models(x_train, y_train):
    """
    Optimizes regression model hyperparameters using
    grid search and five-fold cross-validation.

    Args:
        x_train (pd.DataFrame): Training features.
        y_train (pd.Series): Training targets.

    Returns:
        tuple: Hyperparameter tuning results and a
            dictionary of optimized model pipelines.
    """

    models = create_models()
    parameter_grids = create_parameter_grids()
    results = []
    best_models = {}
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"MAE": "neg_mean_absolute_error", "RMSE": "neg_root_mean_squared_error", "R2": "r2"}

    for name, parameters in parameter_grids.items():
        print(f"TUNING: {name}")
        print("-" * 50)
        pipeline = Pipeline([("preprocessor", create_preprocessor()), ("model", models[name])])
        grid_search = GridSearchCV(
            estimator=pipeline,
            param_grid=parameters,
            scoring=scoring,
            refit="MAE",
            cv=cv,
            n_jobs=-1,
            verbose=1,
            error_score="raise"
        )

        # search hyperparameters
        grid_search.fit(x_train, y_train)

        # best config
        best_index = grid_search.best_index_
        best_scores = grid_search.cv_results_
        metrics = {
            "Model": name,

            "Mean MAE":
                -best_scores["mean_test_MAE"][best_index],

            "MAE Std":
                best_scores["std_test_MAE"][best_index],

            "Mean RMSE":
                -best_scores["mean_test_RMSE"][best_index],

            "RMSE Std":
                best_scores["std_test_RMSE"][best_index],

            "Mean R2":
                best_scores["mean_test_R2"][best_index],

            "R2 Std":
                best_scores["std_test_R2"][best_index],

            "Best Parameters": str(grid_search.best_params_)
        }

        results.append(metrics)
        best_models[name] = grid_search.best_estimator_

        print("\nBest parameters:")
        print(grid_search.best_params_)
        print(f"Mean MAE: ${metrics['Mean MAE']:,.2f}")
        print(f"Mean RMSE: ${metrics['Mean RMSE']:,.2f}")
        print(f"Mean R2: {metrics['Mean R2']:.4f}")

    return pd.DataFrame(results), best_models



def main():
    """
    Runs the model training pipeline by conducting
    cross-validation, hyperparameter optimization,
    and baseline regression evaluation.

    Saves evaluation metrics and optimized model
    parameters for subsequent analysis.
    """

    RESULTS_DIR.mkdir(exist_ok=True)
    x, y = load_data()
    x_train, x_test, y_train, y_test, = split_data(x, y)

    # cross validation stuff
    cv_results = cross_validate_models(x_train, y_train)
    cv_results = cv_results.sort_values(by="Mean MAE", ascending=True)

    print("\nCROSS VALIDATION RESULTS")
    print("-" * 90)
    print(cv_results.round(4).to_string(index=False))

    cv_results.to_csv(RESULTS_DIR / "cross_validation_results.csv", index=False)

    # optimize hyperparameter
    tuning_results, best_models = tune_models(x_train, y_train)
    tuning_results = tuning_results.sort_values(by="Mean MAE", ascending=True)

    print("\nHYPERPARAMETER TUNING RESULTS")
    print("-" * 90)
    print(tuning_results.drop(columns=["Best Parameters"]).round(4).to_string(index=False))

    tuning_results.to_csv(RESULTS_DIR / "hyperparameter_tuning_results.csv", index=False)
    baseline_results = train_models(x_train, x_test, y_train, y_test)
    baseline_results = baseline_results[baseline_results["Model"].isin(["Dummy Regressor", "Linear Regression"])]
    baseline_results = baseline_results[["Model", "MAE", "RMSE", "R2"]]

    print("\nBASELINE REGRESSION RESULTS")
    print("-" * 90)
    print(baseline_results.round(4).to_string(index=False))

    baseline_results.to_csv(RESULTS_DIR / "baseline_results.csv", index=False)

    print("\nModel training complete.")

if __name__ == "__main__":
    main()
