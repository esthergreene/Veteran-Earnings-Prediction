import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# The "javadoc" comments above each def 
# I generated using ChatGPT. I made the def (methods), 
# but I had ChatGPT just give a quick explanation of 
# each so it was more understandable.

# file paths
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
FIGURES_DIR = PROJECT_DIR / "figures"
RESULTS_DIR = PROJECT_DIR / "results"
CLEAN_DATA = DATA_DIR / "veoo2p_cleaned.csv"
TARGET = "y5_p50_earnings"

def load_data():
    """
    Loads the cleaned VEO dataset generated during
    data preprocessing.

    Returns:
        pd.DataFrame: The cleaned dataset.
    """

    df = pd.read_csv(CLEAN_DATA)

    print("Cleaned dataset shape:", df.shape)

    return df

def prepare_labels(df):
    """
    Converts service branch and occupation codes into
    readable labels for data visualization.

    Args:
        df (pd.DataFrame): The cleaned dataset.

    Returns:
        pd.DataFrame: The dataset with readable labels.
    """

    df = df.copy()
    branches = {"A": "Army", "C": "Coast Guard", "F": "Air Force", "M": "Marine Corps", "N": "Navy"}
    occupations = {
        "10X": "Infantry and Seamanship",
        "11X": "Electronic Equipment Repair",
        "12X": "Communications and Intelligence",
        "13X": "Health Care",
        "14X": "Other Allied Professions",
        "15X": "Support and Administration",
        "16X": "Electrical and Mechanical Repair",
        "17X": "Craftsworkers",
        "18X": "Service and Supply"
    }

    df["branch_name"] = df["svc"].map(branches)
    df["occupation_name"] = df["dod_occ_code"].map(occupations)

    return df

def plot_earnings_distribution(df):
    """
    Creates a histogram showing the distribution of
    five-year median civilian earnings.

    Args:
        df (pd.DataFrame): The cleaned dataset.
    """

    plt.figure(figsize=(10, 6))
    sns.histplot(data=df, x=TARGET, bins=20, kde=True)
    plt.title("Distribution of five year median civilian earnings")
    plt.xlabel("Median annual earnings (2022 dollars)")
    plt.ylabel("Number of veteran groups")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "earnings_distribution.png", dpi=300)
    plt.close()

def plot_earnings_by_feature(df, feature, label, filename):
    """
    Creates a box plot comparing civilian earnings
    across the categories of a selected feature.

    Args:
        df (pd.DataFrame): The cleaned dataset.
        feature (str): The feature being analyzed.
        label (str): The readable name of the feature.
        filename (str): The filename of the saved figure.
    """

    plt.figure(figsize=(12, 7))
    sns.boxplot(data=df, x=TARGET, y=feature, orient="h")
    plt.title(f"Five year median civilian earnings by {label}")
    plt.xlabel("Median annual earnings (2022 dollars)")
    plt.ylabel(label)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / filename, dpi=300)
    plt.close()

def summarize_features(df):
    """
    Calculates descriptive earnings statistics for
    each category of the selected features.

    Args:
        df (pd.DataFrame): The cleaned dataset.
    """

    features = ["occupation_name", "paygrade", "branch_name", "cohort"]

    for feature in features:
        summary = df.groupby(feature)[TARGET].agg(["count", "mean", "median", "std", "min", "max"]).round(2)

        print(f"\nEARNINGS BY {feature.upper()}")
        print("-" * 60)
        print(summary.to_string())

        summary.to_csv(RESULTS_DIR / f"earnings_by_{feature}.csv")

def main():
    """
    Runs exploratory data analysis by generating
    earnings visualizations and descriptive statistics.

    Saves figures and statistical summaries for later
    analysis and presentation.
    """

    FIGURES_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    sns.set_theme(style="whitegrid")
    df = load_data()
    df = prepare_labels(df)
    summarize_features(df)
    plot_earnings_distribution(df)
    plot_earnings_by_feature(df, "occupation_name", "Military Occupation", "earnings_by_occupation.png")
    plot_earnings_by_feature(df, "paygrade", "Pay Grade", "earnings_by_paygrade.png")
    plot_earnings_by_feature(df, "branch_name", "Service Branch", "earnings_by_branch.png")
    plot_earnings_by_feature(df, "cohort", "Separation Cohort", "earnings_by_cohort.png")

    print("\nExploratory data analysis complete.")
    print("Figures saved to:", FIGURES_DIR)
    print("Summaries saved to:", RESULTS_DIR)

if __name__ == "__main__":
    main()

    