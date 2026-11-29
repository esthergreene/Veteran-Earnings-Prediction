import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from model_training import (PROJECT_DIR, RESULTS_DIR, FEATURES, TARGET, RANDOM_STATE, load_data, split_data, create_preprocessor, create_models, create_parameter_grids, evaluate_model)
import seaborn as sns
from matplotlib.ticker import StrMethodFormatter

# The "javadoc" comments above each def 
# I generated using ChatGPT. I made the def (methods), 
# but I had ChatGPT just give a quick explanation of 
# each so it was more understandable.

FIGURES_DIR = PROJECT_DIR / "figures"

def create_final_models():
    """
    Creates regression model pipelines using the
    optimal hyperparameters identified during
    cross-validation and grid search.

    Returns:
        dict: Model names and their corresponding
            optimized regression pipelines.
    """

    models = create_models()
    best_parameters = {
        "Ridge Regression": {
            "model__alpha": 1
        },

        "Decision Tree": {
            "model__max_depth": 10,
            "model__min_samples_leaf": 1,
            "model__min_samples_split": 2
        },

        "Support Vector Regression": {
            "model__regressor__C": 10,
            "model__regressor__epsilon": 0.1,
            "model__regressor__gamma": 0.1,
            "model__regressor__kernel": "rbf"
        },

        "Random Forest": {
            "model__max_depth": None,
            "model__max_features": 1.0,
            "model__min_samples_leaf": 1,
            "model__n_estimators": 50
        },

        "AdaBoost": {
            "model__learning_rate": 0.5,
            "model__n_estimators": 200
        }
    }

    final_models = {}

    for name, model in models.items():
        pipeline = Pipeline([("preprocessor", create_preprocessor()), ("model", model)])

        if name in best_parameters:
            pipeline.set_params(**best_parameters[name])

        final_models[name] = pipeline

    return final_models

def evaluate_final_models(models, x_train, x_test, y_train, y_test):
    """
    Trains regression models and evaluates their
    predictive performance on held-out testing data.

    Args:
        models (dict): Regression model pipelines.
        x_train (pd.DataFrame): Training features.
        x_test (pd.DataFrame): Testing features.
        y_train (pd.Series): Training targets.
        y_test (pd.Series): Testing targets.

    Returns:
        tuple: Evaluation results, individual
            predictions, and fitted model pipelines.
    """

    results = []
    fitted_models = {}
    prediction_results = x_test.copy()
    prediction_results["Actual Earnings"] = y_test

    for name, pipeline in models.items():
        print(f"\nEVALUATING: {name}")
        print("-" * 50)

        pipeline.fit(x_train, y_train)
        predictions = pipeline.predict(x_test)
        metrics = evaluate_model(y_test, predictions)
        results.append({"Model": name, "MAE": metrics["MAE"], "RMSE": metrics["RMSE"], "R2": metrics["R2"]})
        prediction_results[name] = predictions
        fitted_models[name] = pipeline

        print(f"MAE: ${metrics['MAE']:,.2f}")
        print(f"RMSE: ${metrics['RMSE']:,.2f}")
        print(f"R2: {metrics['R2']:.4f}")

    results = pd.DataFrame(results).sort_values(by="MAE", ascending=True)

    return results, prediction_results, fitted_models

def run_random_evaluation(x, y):
    """
    Evaluates the final regression models using
    the original random 80/20 training/testing split.

    Args:
        x (pd.DataFrame): Complete feature dataset.
        y (pd.Series): Complete target dataset.

    Returns:
        tuple: Evaluation results, predictions,
            and fitted regression models.
    """

    print("\nRANDOM HELD-OUT EVALUATION")
    print("=" * 70)

    x_train, x_test, y_train, y_test = split_data(x, y)
    models = create_final_models()
    results, predictions, fitted_models = (evaluate_final_models(models, x_train, x_test, y_train, y_test))

    print("\nFINAL RANDOM TEST RESULTS")
    print("-" * 70)
    print(results.round(4).to_string(index=False))

    results.to_csv(RESULTS_DIR / "final_random_results.csv", index=False)
    predictions.to_csv(RESULTS_DIR / "random_test_predictions.csv", index=False)

    return results, predictions, fitted_models

def split_temporal_data(x, y):
    """
    Separates the dataset chronologically using
    earlier separation cohorts for training and
    the latest available cohort for testing.

    Args:
        x (pd.DataFrame): Complete feature dataset.
        y (pd.Series): Complete target dataset.

    Returns:
        tuple: Temporal training features, testing
            features, training targets, and testing
            targets.
    """

    train_mask = x["cohort"].isin([2004, 2008])
    test_mask = x["cohort"] == 2012
    x_train = x.loc[train_mask].copy()
    x_test = x.loc[test_mask].copy()
    y_train = y.loc[train_mask].copy()
    y_test = y.loc[test_mask].copy()

    print("\nTEMPORAL DATA SPLIT")
    print("-" * 50)
    print("Training cohorts: 2004, 2008")
    print("Testing cohort: 2012")
    print(f"Training records: {len(x_train)}")
    print(f"Testing records: {len(x_test)}")

    return x_train, x_test, y_train, y_test

def tune_temporal_models(x_train, y_train):
    """
    Optimizes regression model hyperparameters
    using the 2004 cohort for training and the
    2008 cohort for validation.

    Args:
        x_train (pd.DataFrame): Earlier cohort features.
        y_train (pd.Series): Earlier cohort targets.

    Returns:
        tuple: Optimized model pipelines and temporal
            hyperparameter tuning results.
    """

    models = create_models()
    parameter_grids = create_parameter_grids()
    optimized_models = {}
    results = []

    # -1 training records
    # 0 validation records
    test_fold = np.where(x_train["cohort"] == 2008, 0, -1)
    cv = PredefinedSplit(test_fold=test_fold)

    scoring = {"MAE": "neg_mean_absolute_error", "RMSE": "neg_root_mean_squared_error", "R2": "r2"}

    for name, model in models.items():
        print(f"TEMPORAL TUNING: {name}")
        print("-" * 50)
        pipeline = Pipeline([("preprocessor", create_preprocessor()), ("model", model)])
        parameters = parameter_grids.get(name, {})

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

        grid_search.fit(x_train, y_train)
        best_index = grid_search.best_index_
        best_scores = grid_search.cv_results_

        metrics = {
            "Model": name,

            "Validation MAE":
                -best_scores["mean_test_MAE"][best_index],

            "Validation RMSE":
                -best_scores["mean_test_RMSE"][best_index],

            "Validation R2":
                best_scores["mean_test_R2"][best_index],

            "Best Parameters":
                str(grid_search.best_params_)
        }

        results.append(metrics)
        optimized_models[name] = (grid_search.best_estimator_)

        print("\nBest parameters:")
        print(grid_search.best_params_)
        print(
            f"Validation MAE: "
            f"${metrics['Validation MAE']:,.2f}"
        )
        print(
            f"Validation RMSE: "
            f"${metrics['Validation RMSE']:,.2f}"
        )
        print(
            f"Validation R2: "
            f"{metrics['Validation R2']:.4f}"
        )

    results = pd.DataFrame(results).sort_values(
        by="Validation MAE",
        ascending=True
    )

    return optimized_models, results

def run_temporal_evaluation(x, y):
    """
    Optimizes and evaluates regression models using
    a chronological training and testing split.

    Args:
        x (pd.DataFrame): Complete feature dataset.
        y (pd.Series): Complete target dataset.

    Returns:
        tuple: Temporal evaluation results, predictions,
            and fitted regression models.
    """
        
    print("\nTEMPORAL MODEL EVALUATION")
    print("=" * 70)

    x_train, x_test, y_train, y_test = (split_temporal_data(x, y))
    models, tuning_results = tune_temporal_models(x_train, y_train)

    print("\nTEMPORAL HYPERPARAMETER RESULTS")
    print("-" * 70)
    print(tuning_results.drop(columns=["Best Parameters"]).round(4).to_string(index=False))

    tuning_results.to_csv(RESULTS_DIR / "temporal_tuning_results.csv", index=False)
    results, predictions, fitted_models = (evaluate_final_models(models, x_train, x_test, y_train, y_test))

    print("\nFINAL TEMPORAL TEST RESULTS")
    print("-" * 70)
    print(results.round(4).to_string(index=False))

    results.to_csv(RESULTS_DIR / "final_temporal_results.csv", index=False)
    predictions.to_csv(RESULTS_DIR / "temporal_test_predictions.csv", index=False)

    return results, predictions, fitted_models

def plot_model_comparison(random_results, temporal_results):
    """
    Generates comparison graphs for regression model
    performance across random held-out and temporal
    evaluation experiments.

    Args:
        random_results (pd.DataFrame): Random held-out
            evaluation metrics.
        temporal_results (pd.DataFrame): Temporal
            evaluation metrics.
    """

    random_data = random_results.copy()
    temporal_data = temporal_results.copy()
    random_data["Evaluation"] = "Random"
    temporal_data["Evaluation"] = "Temporal"
    combined_results = pd.concat([random_data, temporal_data], ignore_index=True)
    model_order = random_results.sort_values(by="MAE", ascending=True)["Model"].tolist()
    metrics = {"MAE": "Mean Absolute Error", "RMSE": "Root Mean Squared Error", "R2": "R-Squared"}

    for metric, label in metrics.items():
        fig, ax = plt.subplots(figsize=(12,7))

        sns.barplot(
            data=combined_results,
            x=metric,
            y="Model",
            hue="Evaluation",
            order=model_order,
            palette=["steelblue", "darkorange"],
            ax=ax
        )

        ax.set_title(f"Random vs. Temporal Evaluation: {label}", fontsize=15)
        ax.set_ylabel("Regression Model")

        if metric in ["MAE", "RMSE"]:
            ax.set_xlabel(f"{label} (2022 USD)")
            ax.xaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
        else:
            ax.set_xlabel("R-Squared")
            ax.axvline(0, color="black", linewidth=0.8)

        ax.legend(title="Evaluation Strategy")
        plt.tight_layout()
        filename = f"final_{metric.lower()}_comparison.png"
        fig.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")
        plt.close(fig)

        print(f"Saved figure: {filename}")

    combined_results.to_csv(RESULTS_DIR / "combined_evaluation_results.csv", index=False)

def plot_prediction_analysis(random_predictions, temporal_predictions):
    """
    Generates actual versus predicted earnings plots
    for Support Vector Regression and Random Forest
    under both evaluation strategies.

    Args:
        random_predictions (pd.DataFrame): Random
            held-out testing predictions.
        temporal_predictions (pd.DataFrame): Temporal
            testing predictions.
    """

    models = ["Support Vector Regression", "Random Forest"]
    evaluations = {"Random": random_predictions, "Temporal": temporal_predictions}
    colors = {"Random": "steelblue", "Temporal": "darkorange"}
    combined_values = pd.concat([random_predictions, temporal_predictions], ignore_index=True)[["Actual Earnings"] + models]
    lower = combined_values.min().min() - 2000
    upper = combined_values.max().max() + 2000
    fig, axes = plt.subplots(2, 2, figsize=(13,11), sharex=True, sharey=True)

    for row, (evaluation, data) in enumerate(evaluations.items()):
        for col, model in enumerate(models):
            ax = axes[row, col]
            actual = data["Actual Earnings"]
            predicted = data[model]
            ax.scatter(actual, predicted, color=colors[evaluation], alpha=0.7, edgecolors="white")
            ax.plot([lower, upper], [lower, upper], color="black", linestyle="--", label="Perfect Prediction")
            metrics = evaluate_model(actual, predicted)

            ax.set_title(
                f"{evaluation}: {model}\n"
                f"MAE = ${metrics['MAE']:,.2f} | "
                f"R2 = {metrics['R2']:.4f}"
            )
            ax.set_xlim(lower, upper)
            ax.set_ylim(lower, upper)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlabel("Actual Earnings (2022 USD)")
            ax.set_ylabel("Predicted Earnings (2022 USD)")
            ax.xaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
            ax.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
            ax.legend(loc="upper left")

    fig.suptitle("Actual vs. predicted veteran group earnings", fontsize=17)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "actual_vs_predicted.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("Saved figure: actual_vs_predicted.png")

def plot_residual_analysis(random_predictions, temporal_predictions):
    """
    Generates residual scatterplots and distributions
    to examine regression prediction errors across
    both evaluation strategies.

    Args:
        random_predictions (pd.DataFrame): Random
            held-out testing predictions.
        temporal_predictions (pd.DataFrame): Temporal
            testing predictions.
    """

    models = ["Support Vector Regression","Random Forest"]
    evaluations = {"Random": random_predictions, "Temporal": temporal_predictions}
    colors = {"Random": "steelblue", "Temporal": "darkorange"}
    residual_results = []
    scatter_fig, scatter_axes = plt.subplots(2, 2, figsize=(13, 10), sharex=True, sharey=True)
    hist_fig, hist_axes = plt.subplots(2, 2, figsize=(13,10), sharex=True, sharey=True)
    
    max_residual = max(
        (data["Actual Earnings"] - data[model]).abs().max()
        for data in evaluations.values()
        for model in models
    )

    residual_limit = np.ceil(max_residual / 1000) * 1000

    bins = np.linspace(
        -residual_limit,
        residual_limit,
        21
    )

    for row, (evaluation, data) in enumerate(evaluations.items()):
        for col, model in enumerate(models):
            actual = data["Actual Earnings"]
            predicted = data[model]
            residuals = actual - predicted
            scatter_ax = scatter_axes[row, col]
            hist_ax = hist_axes[row, col]

            scatter_ax.scatter(predicted, residuals, color=colors[evaluation], alpha=0.7, edgecolors="white")
            scatter_ax.axhline(0, color="black", linestyle="--")
            scatter_ax.set_title(f"{evaluation}: {model}")
            scatter_ax.set_xlabel("Predicted Earnings (2022 USD)")
            scatter_ax.set_ylabel("Residual (2022 USD)")
            scatter_ax.set_ylim(-residual_limit, residual_limit)
            scatter_ax.xaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
            scatter_ax.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))

            sns.histplot(residuals, bins=bins, stat="percent", color=colors[evaluation], ax=hist_ax)

            hist_ax.axvline(0, color="black", linestyle="--")
            hist_ax.axvline(residuals.mean(), color="red", linestyle=":", label="Mean Residual")
            hist_ax.set_title(f"{evaluation}: {model}")
            hist_ax.set_xlabel("Residual (2022 USD)")
            hist_ax.set_ylabel("Percentage of Records")
            hist_ax.set_xlim(-residual_limit, residual_limit)
            hist_ax.xaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
            hist_ax.legend()

            residual_results.append({
                "Evaluation": evaluation,
                "Model": model,
                "Records": len(residuals),
                "Mean Residual": residuals.mean(),
                "Median Residual": residuals.median(),
                "Residual Std": residuals.std(),
                "Minimum Residual": residuals.min(),
                "Maximum Residual": residuals.max(),
                "Underpredictions": (residuals > 0).sum(),
                "Overpredictions": (residuals < 0).sum(),
                "Exact Predictions": (residuals == 0).sum()
            })

    scatter_fig.suptitle("Regression Residual Scatterplots", fontsize=17)
    hist_fig.suptitle("Regression Residual Distributions", fontsize=17)
    scatter_fig.tight_layout()
    hist_fig.tight_layout()
    scatter_fig.savefig(FIGURES_DIR / "residual_scatterplots.png", dpi=300, bbox_inches="tight")
    hist_fig.savefig(FIGURES_DIR / "residual_distributions.png", dpi=300, bbox_inches="tight")

    plt.close(scatter_fig)
    plt.close(hist_fig)

    residual_results = pd.DataFrame(residual_results)
    residual_results.to_csv(RESULTS_DIR / "residual_analysis_results.csv", index=False)

    print("\nRESIDUAL ANALYSIS RESULTS")
    print("-" * 70)
    print(residual_results.round(2).to_string(index=False))
    print("Saved figure: residual_scatterplots.png")
    print("Saved figure: residual_distributions.png")

def main():
    """
    Loads the cleaned dataset and conducts random
    held-out and temporal model evaluation experiments.
    """

    RESULTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)

    sns.set_theme(style="whitegrid")

    x, y = load_data()
    random_results, random_predictions, random_models = (run_random_evaluation(x, y))
    temporal_results, temporal_predictions, temporal_models = (run_temporal_evaluation(x, y))
    plot_model_comparison(random_results, temporal_results)
    plot_prediction_analysis(random_predictions, temporal_predictions)
    plot_residual_analysis(random_predictions, temporal_predictions)

    print("\nFinal model evaluation complete.")

if __name__ == "__main__":
    main()