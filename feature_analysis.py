import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from itertools import combinations
from sklearn.model_selection import KFold, cross_validate
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance
from sklearn.svm import SVR
from model_training import (PROJECT_DIR, RESULTS_DIR, FEATURES, CATEGORICAL_FEATURES, NUMERICAL_FEATURES, RANDOM_STATE, load_data, split_data)

# The "javadoc" comments above each def 
# I generated using ChatGPT. I made the def (methods), 
# but I had ChatGPT just give a quick explanation of 
# each so it was more understandable.

FIGURES_DIR = PROJECT_DIR / "figures"

FEATURE_LABELS = {
    "dod_occ_code": "Military Occupation",
    "paygrade": "Pay Grade",
    "svc": "Service Branch",
    "cohort": "Separation Cohort"
}

N_REPEATS = 30

def create_subset_preprocessor(selected_features):
    """
    Creates a preprocessing transformer for a selected
    subset of categorical and numerical features.

    Args:
        selected_features (list): Features included
            in the current experiment.

    Returns:
        ColumnTransformer: Feature preprocessing
            transformer.
    """

    categorical = [feature for feature in selected_features
        if feature in CATEGORICAL_FEATURES
    ]

    numerical = [feature for feature in selected_features
        if feature in NUMERICAL_FEATURES
    ]

    transformers = []

    if categorical:
        transformers.append(("categorical", OneHotEncoder(handle_unknown="ignore"), categorical))
    
    if numerical:
        transformers.append(("numerical", StandardScaler(), numerical))

    return ColumnTransformer(transformers=transformers)

def create_optimized_svr(selected_features):
    """
    Creates an optimized Support Vector Regression
    pipeline using the selected input features.

    Args:
        selected_features (list): Features included
            in the model.

    Returns:
        Pipeline: Preprocessing and optimized SVR
            prediction pipeline.
    """

    model = TransformedTargetRegressor(regressor=SVR(kernel="rbf", C=10, gamma=0.1, epsilon=0.1), transformer=StandardScaler())
    pipeline = Pipeline([
        (
            "preprocessor",
            create_subset_preprocessor(selected_features)
        ),
        ("model", model)
    ])

    return pipeline

def analyze_permutation_importance(x_train, y_train):
    """
    Measures feature importance by randomly shuffling
    individual features within validation folds.

    Args:
        x_train (pd.DataFrame): Training features.
        y_train (pd.Series): Training targets.

    Returns:
        pd.DataFrame: Mean permutation importance
            and standard deviation for each feature.
    """

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    fold_importances = []

    for fold, (train_index, val_index) in enumerate(cv.split(x_train), start=1):
        print(f"Permutation importance: Fold {fold}/5")

        x_fold_train = x_train.iloc[train_index]
        x_fold_val = x_train.iloc[val_index]
        y_fold_train = y_train.iloc[train_index]
        y_fold_val = y_train.iloc[val_index]
        pipeline = create_optimized_svr(FEATURES)
        pipeline.fit(x_fold_train, y_fold_train)

        importance = permutation_importance(
            pipeline,
            x_fold_val,
            y_fold_val,
            scoring="neg_mean_absolute_error",
            n_repeats=N_REPEATS,
            random_state=RANDOM_STATE + fold
        )

        fold_importances.append(importance.importances_mean)

    fold_importances = np.array(fold_importances)

    results = pd.DataFrame({
        "Feature": FEATURES,
        "Feature Label": [
            FEATURE_LABELS[feature]
            for feature in FEATURES
        ],
        "Mean Importance": fold_importances.mean(axis=0),
        "Importance Std": fold_importances.std(axis=0)
    })

    return results.sort_values(by="Mean Importance", ascending=False)

def analyze_feature_subsets(x_train, y_train):
    """
    Evaluates every nonempty combination of input
    features using five-fold cross-validation.

    Args:
        x_train (pd.DataFrame): Training features.
        y_train (pd.Series): Training targets.

    Returns:
        pd.DataFrame: Cross-validation performance
            metrics for each feature combination.
    """

    results = []
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    scoring = {"MAE": "neg_mean_absolute_error", "RMSE": "neg_root_mean_squared_error", "R2": "r2"}

    for size in range(1, len(FEATURES) +1):
        for subset in combinations(FEATURES, size):
            selected_features = list(subset)

            print("\nTESTING FEATURES:")
            print(", ".join(selected_features))

            pipeline = create_optimized_svr(selected_features)
            scores = cross_validate(pipeline, x_train[selected_features], y_train, cv=cv, scoring=scoring, error_score="raise")

            metrics = {
                "Features": ", ".join(selected_features),
                "Number of Features": size,
                "Mean MAE": -scores["test_MAE"].mean(),
                "MAE Std": scores["test_MAE"].std(),
                "Mean RMSE": -scores["test_RMSE"].mean(),
                "RMSE Std": scores["test_RMSE"].std(),
                "Mean R2": scores["test_R2"].mean(),
                "R2 Std": scores["test_R2"].std()
            }

            results.append(metrics)

            print(f"Mean MAE: ${metrics['Mean MAE']:,.2f}")
            print(f"Mean R2: {metrics['Mean R2']:.4f}")

    return pd.DataFrame(results).sort_values(by="Mean MAE", ascending=True)

def plot_permutation_importance(results):
    """
    Creates and saves a horizontal bar chart showing
    the permutation importance of each feature.

    Args:
        results (pd.DataFrame): Feature importance
            results.
    """

    plot_data = results.sort_values(by="Mean Importance", ascending=True)
    plt.figure(figsize=(10, 6))
    plt.barh(plot_data["Feature Label"], plot_data["Mean Importance"], xerr=plot_data["Importance Std"], color="steelblue", capsize=5)
    plt.axvline(0, color="black", linewidth=1)
    plt.xlabel("Increase in mean absolute error ($)")
    plt.ylabel("Military characteristic")
    plt.title("SVR permutation feature importance")
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "permutation_importance.png", dpi=300, bbox_inches="tight")
    plt.close()

def plot_feature_subsets(results):
    """
    Creates and saves a comparison of cross-validation
    errors for all feature combinations.

    Args:
        results (pd.DataFrame): Feature subset
            evaluation results.
    """

    plot_data = results.sort_values(by="Mean MAE", ascending=False)
    labels = [
        " + ".join(
            FEATURE_LABELS[feature.strip()]
            for feature in subset.split(",")
        )
        for subset in plot_data["Features"]
    ]

    plt.figure(figsize=(14, 9))
    plt.barh(labels, plot_data["Mean MAE"], color="steelblue")
    plt.xlabel("Mean absolute error ($)")
    plt.ylabel("Feature combination")
    plt.title("SVR performance by feature combination")
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "feature_subset_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()

def main():
    """
    Runs permutation importance and feature subset
    experiments and saves their results and figures.
    """

    RESULTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)

    x, y = load_data()
    x_train, x_test, y_train, y_test = split_data(x, y)

    print("\nPERMUTATION IMPORTANCE ANALYSIS")
    print("-" * 70)

    importance_results = analyze_permutation_importance(x_train, y_train)

    print("\nFEATURE IMPORTANCE RESULTS")
    print("-" * 70)
    print(importance_results.round(4).to_string(index=False))

    importance_results.to_csv(RESULTS_DIR / "permutation_importance_results.csv", index=False)
    plot_permutation_importance(importance_results)

    print("\nFEATURE SUBSET ANALYSIS")
    print("-" * 70)

    subset_results = analyze_feature_subsets(x_train, y_train)

    print("\nFEATURE SUBSET RESULTS")
    print("-" * 100)
    print(subset_results.round(4).to_string(index=False))

    subset_results.to_csv(RESULTS_DIR / "feature_subset_results.csv", index=False)
    plot_feature_subsets(subset_results)

    print("\nFeature analysis complete.")

if __name__ == "__main__":
    main()

