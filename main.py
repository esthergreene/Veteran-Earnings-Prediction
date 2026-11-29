import time
import data_preprocessing
import exploratory_analysis
import model_training
import feature_analysis
import model_evaluation

# The "javadoc" comments above each def 
# I generated using ChatGPT. I made the def (methods), 
# but I had ChatGPT just give a quick explanation of 
# each so it was more understandable.

def main():
    """
    Executes the complete veteran earnings prediction
    pipeline from data preprocessing through final
    model evaluation.

    Runs each project component in sequential order
    and reports the total execution time.
    """
    
    start_time = time.perf_counter()

    print("=" * 80)
    print("VETERAN EARNINGS PREDICTION")
    print("=" * 80)
    print("\nSTAGE 1: DATA PREPROCESSING")
    print("=" * 80)
    data_preprocessing.main()

    print("\nSTAGE 2: EXPLORATORY DATA ANALYSIS")
    print("=" * 80)
    exploratory_analysis.main()

    print("\nSTAGE 3: MODEL TRAINING AND OPTIMIZATION")
    print("=" * 80)
    model_training.main()

    print("\nSTAGE 4: FEATURE ANALYSIS")
    print("=" * 80)
    feature_analysis.main()

    print("\nSTAGE 5: FINAL MODEL EVALUATION")
    print("=" * 80)
    model_evaluation.main()

    elapsed_time = time.perf_counter() - start_time

    print("\n" + "=" * 80)
    print("PROJECT EXECUTION COMPLETE")
    print("=" * 80)
    print(f"Total execution time: {elapsed_time:.2f} seconds")
    print(f"Total execution time: {elapsed_time / 60:.2f} minutes")
    print("\nAll results have been saved to the results directory.")
    print("All visualizations have been saved to the figures directory.")

if __name__ == "__main__":
    main()