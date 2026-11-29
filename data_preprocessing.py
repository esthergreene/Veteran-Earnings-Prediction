import pandas as pd
from pathlib  import Path

# The "javadoc" comments above each def 
# I generated using ChatGPT. I made the def (methods), 
# but I had ChatGPT just give a quick explanation of 
# each so it was more understandable.

# file paths
DATA_DIR = Path(__file__).resolve().parent / "data"
RAW_DATA = DATA_DIR / "veoo2p.csv"
CLEAN_DATA = DATA_DIR / "veoo2p_cleaned.csv"

# so this is my features and target variable
FEATURES = ["dod_occ_code", "paygrade", "svc", "cohort"]
TARGET = "y5_p50_earnings"

def load_data():
    """
    Loads the original VEO dataset from the CSV file.

    Returns:
        pd.DataFrame: The original, unmodified dataset.
    """

    # original census data
    df = pd.read_csv(RAW_DATA, dtype={"svc": str, "dod_occ_code": str, "paygrade": str})

    print("original dataset shape:", df.shape)

    return df

def clean_data(df):
    """
    Cleans the dataset by removing unavailable earnings and
    overlapping aggregate records. Retains only the features
    and target variable needed for prediction.

    Args:
        df (pd.DataFrame): The original dataset.

    Returns:
        pd.DataFrame: The cleaned dataset.
    """

    df = df.copy()

    # conversions
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")

    print("\nDATA CLEANING")
    print("-" * 50)

    # missing stuff
    df = df.dropna(subset=[TARGET])
    df = df[df["status_y5_earn"]== 1]

    print("After removing unavailable earnings:", len(df))

    # so right here I try to remove combined service branches
    df = df[df["svc"] != "0"]
    print("After removing combined branches:", len(df))

    # same thing as above but I remove separation cohorts
    df = df[df["cohort"] != 0]
    print("After removing combined cohorts:", len(df))

    # same thing but I remove military occupations
    df = df[df["dod_occ_code"] != "000"]
    print("After removing combined occupations:", len(df))

    # remove combined pay grades
    df = df[df["paygrade"] != "E1-E9"]
    print("After removing combined pay grades:", len(df))

    # sort by selected features and target
    df = df[FEATURES + [TARGET]].copy()

    # reset rows
    df = df.reset_index(drop=True)

    return df

def validate_data(df):
    """
    Checks the cleaned dataset for missing values, duplicate
    feature combinations, and invalid earnings values.

    Args:
        df (pd.DataFrame): The cleaned dataset.

    Raises:
        AssertionError: If any validation check fails.
    """

    print("\nDATA VALIDATION")
    print("-" * 50)
    print("Final dataset shape:", df.shape)
    print("Missing values:", df.isnull().sum().sum())

    duplicates = df.duplicated(subset=FEATURES).sum()
    print("Duplicate feature combinations:", duplicates)

    # checker
    assert not df.empty, "Dataset is empty"
    assert df.isnull().sum().sum() == 0, "Missing values found"
    assert duplicates == 0, "Duplicate feature combinations found"
    assert (df[TARGET] > 0).all(), "Invalid earnings found"
    assert (df["svc"] != "0").all(), "Combined branches found"
    assert (df["cohort"] != 0).all(), "Combined cohorts found"
    assert (df["dod_occ_code"] != "000").all(), "Combined occupations found"
    assert (df["paygrade"] != "E1-E9").all(), "Combined pay grades found"

    print("All validation checks passed.")

def summarize_data(df):
    """
    Displays the distribution of each feature and descriptive
    statistics for the target variable.

    Args:
        df (pd.DataFrame): The cleaned dataset.
    """
    print("\nCLEANED DATASET SUMMARY")
    print("-" * 50)

    for feature in FEATURES:
        print(f"\n{feature}:")
        print(df[feature].value_counts())

    print("\nEARNINGS STATISTICS")
    print("-" * 50)
    print(df[TARGET].describe().round(2))

def main():
    """
    Runs the data preprocessing pipeline by loading, cleaning,
    validating, and summarizing the original dataset.

    Saves the cleaned dataset to a separate CSV file for use
    in exploratory analysis and model development.
    """

    df = load_data()
    original_count = len(df)
    cleaned_df = clean_data(df)
    validate_data(cleaned_df)
    summarize_data(cleaned_df)
    retained = len(cleaned_df) / original_count * 100

    print(f"\nPercentage of records retained: {retained:.2f}%")

    # I want to saved the cleaned stuff here
    cleaned_df.to_csv(CLEAN_DATA, index=False)

    print("\nCleaned dataset saved to:", CLEAN_DATA)

if __name__ == "__main__":
    main()