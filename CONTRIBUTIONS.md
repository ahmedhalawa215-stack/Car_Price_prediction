# Team Contributions

This document outlines the individual contributions of each team member to the Used Car Price Prediction project.

## 1. Ahmed Tamer – Data Understanding, Preprocessing & Initial Modeling

- **Data Understanding:** Explored the dataset and identified its features and target variable.
- **Exploratory Data Analysis (EDA):** Analyzed data distributions and explored relationships between variables.
- **Data Cleaning:** Examined data quality and handled data preparation issues.
- **Feature Engineering:** Created additional features, including deriving car age from the vehicle year.
- **Categorical Encoding:** Converted categorical variables into numerical representations.
- **Data Preprocessing:** Prepared numerical and categorical features for machine learning.
- **Train-Test Split:** Split the dataset into training and testing sets.
- **XGBoost Modeling:** Built and trained an XGBoost Regressor model and evaluated its initial performance.

## 2. Ahmed Halawa – Model Development, Evaluation & Deployment

- **Additional Model Development:** Built and trained four regression models:
  - Linear Regression
  - Decision Tree Regressor
  - Random Forest Regressor
  - Gradient Boosting Regressor
- **Model Evaluation:** Evaluated model performance using MAE, RMSE, and R².
- **Baseline Model Comparison:** Compared the initial performance of the different regression algorithms.
- **Hyperparameter Tuning:** Applied RandomizedSearchCV to search for effective model hyperparameters.
- **Post-Tuning Evaluation:** Re-evaluated the models after hyperparameter optimization.
- **Performance Comparison:** Compared tuned and baseline results to identify the best-performing model.
- **Model Deployment:** Developed an interactive Streamlit web application using the trained XGBoost model to provide used car price predictions.

## Project Outcome

The project combines data understanding, preprocessing, feature engineering, multiple machine learning approaches, model optimization, and deployment into an end-to-end used car price prediction solution.
