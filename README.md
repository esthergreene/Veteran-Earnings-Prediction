# Predicting Civilian Earnings of U.S. Military Veterans

## Project Overview

This is my final project for COS 322: Machine Learning at USM. For this project, I want to explore how military service characteristics relate to civilian earnings after leaving the military. Specifically, I will be using machine learning to predict median civilian earnings five years after separation. The goal is to compare different machine learning models and determine which model performs best using the available data.

## Running the Project

This project was developed and tested using Python 3.13.7.

Install the required libraries:

```bash
python -m pip install -r requirements.txt
```

Download the VEOO2P dataset from the source listed above and place it in the `data` directory as `veoo2p.csv`.

Run the complete project:

```bash
python main.py
```

The program automatically generates the cleaned dataset, 13 figures, and 16 result CSV files.

The complete program took approximately 28 seconds to execute on my computer.

## Research Question

How accurately can we predict civilian earnings five years after military separation based on military occupation, pay grade, service branch, and separation cohort?

## Dataset

I am using the Veteran Employment Outcomes (VEO) Version 2.0 dataset provided by the U.S. Census Bureau.

- Dataset: VEOO2P (2-digit DOD Occupation Code by Pay Grade)
- Source: https://lehd.ces.census.gov/data/veo_experimental.html#data-sources
- Original dataset: 1,080 records and 31 columns
- Cleaned dataset: 255 records and 5 columns

The features I used are:

- Military occupation
- Pay grade
- Service branch
- Separation cohort

The target variable is median civilian earnings five years after separation.

It is important to note that this dataset contains aggregated data, meaning that I am predicting earnings for groups of veterans rather than individual veterans.

## Machine Learning Models

I implemented and compared several of the machine learning methods covered throughout the semester:

- Linear Regression
- Ridge Regression
- Decision Tree Regression
- Support Vector Regression
- Random Forest Regression
- AdaBoost Regression
- Dummy Regressor (baseline)

## Model Evaluation

To compare the performance of each model, I used the following evaluation metrics:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R^2 Score

I also explored how features selection, hyperparameter tuning, and different model configurations affected prediction accuracy. 

I used two eval strategies:

- Random held-out evaluation using an 80/20 training and testing split.
- Temporal evaluation using the 2004 and 2008 separation cohorts for training and the 2012 cohort for testing.

I also implemented five-fold cross-validation, GridSearchCV, permutation importance, feature subset analysis, and residual analysis.

## Final Results

| Evaluation | Best Model | MAE | RMSE | R^2 |
|---|---|---:|---:|---:|
| Random | Support Vector Regression | $2,331.66 | $3,068.37 | 0.9395 |
| Temporal | Random Forest | $3,641.24 | $4,638.79 | 0.8440 |

Pay grade was identified as the most important predictor of civilian earnings, then military occupation, service branch, and separation cohort.

All four fetures were retained because their combined use produced the best cross-validation performance among the evaluated feature subsets.

The results I think show that military service characteristics are useful for predicting group-level civilian earnings, although predeiction accuracy varies depending on the evaluaition strategy.

## Project Structure

- `data_preprocessing.py`: Cleans and validates the dataset.
- `exploratory_analysis.py`: Generates descriptive statistics and visualizations.
- `model_training.py`: Trains, evaluates, and optimizes regression models.
- `feature_analysis.py`: Examines feature importance and feature combinations.
- `model_evaluation.py`: Conducts final model evaluation and residual analysis.
- `main.py`: Executes the entire project.
- `requirements.txt`: Lists the required Python libraries.
- `data/`: Contains the original and cleaned datasets.
- `figures/`: Contains generated visualizations.
- `results/`: Contains generated statistical and evaluation results.

## Project Limitations

There are a few limitations to this project that are important to keep in mind:

- Since I am working with aggregated data, I can only predict median earnings for groups of veterans rather than individual veterans.
- After cleaning the dataset, I was left with only 255 records and three separation cohorts, which limited the amount of data I could use for training and testing.
- Some records had unavailable or suppressed earnings information, so I had to exclude them from my analysis.
- There are other factors that likely contribute to civilian earnings, such as education, location, and civilian occupation, that were not available in my dataset.
- With only three separation cohorts, I was limited in how I could evaluate the models over time.
- More testing on new data would be useful.

While the results show that military service characterisstics can be useful in predicting civilian earnings, they don't explain why certain groups of veterans earn more than others.

## AI Assistance Disclosure

I used ChatGPT throughout this project for planning, explanations, code development, function documentation, debugging, and interpretation of results. I implemented and tested the project locally and reviewed the generated results.

## Project Status

The project implementation, model evaluation, feature analysis, visualizations, and reproducibility testing are complete.

## Course Information

- University of Southern Maine
- COS 322: Machine Learning
- Fall 2026
- Author: esther greene
