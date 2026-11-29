# Predicting Civilian Earnings of U.S. Military Veterans

## Project Overview

This is my final project for COS 322: Machine Learning at USM. For this project, I want to explore how military service characteristics relate to civilian earnings after leaving the military. Specifically, I will be using machine learning to predict median civilian earnings five years after separation. The goal is to compare different machine learning models and determine which model performs best using the available data.

## Research Question

How accurately can we predict civilian earnings five years after military separation based on military occupation, pay grade, service branch, and separation cohort?

## Dataset

I am using the Veteran Employment Outcomes (VEO) Version 2.0 dataset provided by the U.S. Census Bureau.

- Dataset: VEOO2P (2-digit DOD Occupation Code by Pay Grade)
- Source: https://lehd.ces.census.gov/data/veo_experimental.html#data-sources

The features I plan to use are:

- Military occupation
- Pay grade
- Service branch
- Separation cohort

The target variable is median civilian earnings five years after separation.

It is important to note that this dataset contains aggregated data, meaning that I am predicting earnings for groups of veterans rather than individual veterans.

## Machine Learning Models

I plan to implement and compare several of the machine learning methods covered throughout the semester:

- Linear Regression
- Ridge Regression
- Decision Tree Regression
- Support Vector Regression
- Random Forest Regression
- AdaBoost Regression

## Model Evaluation

To compare the performance of each model, I will use the following evaluation metrics:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R^2 Score

I also plan to explore how feature selection, hyperparameter tuning, and different model configurations affect prediction accuracy.

## Project Status

Currently in development. I will update this README as I work through the project and obtain results.

## Course Information

- University of Southern Maine
- COS 322: Machine Learning
- Fall 2026
- Author: esther greene
