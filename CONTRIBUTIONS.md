# Team Contributions

This document describes the responsibilities and work completed by each team member in the Used Car Price Prediction project.

## 1. Ahmed Tamer — Data Understanding & Preprocessing

- Conducted data understanding and exploratory data analysis (EDA) to examine the dataset, identify patterns, and understand the distributions of the features and target variable.
- Inspected data quality, handled data-cleaning requirements, and prepared the dataset for machine learning.
- Worked with the existing `car_age` feature and created the derived `miles_per_year` feature from odometer mileage and car age.
- Prepared categorical and numerical features for modeling.
- Applied categorical encoding using `OneHotEncoder` and numerical scaling using `StandardScaler`, organized through a `ColumnTransformer`.
- Prepared the training and testing datasets using the train/test split.

## 2. Ahmed Halawa — Model Development & Evaluation

- Developed, trained, and compared multiple regression models, including Linear Regression, Decision Tree, Random Forest, Gradient Boosting, and XGBoost.
- Established baseline results and compared model performance on the held-out test dataset.
- Evaluated models using key regression metrics: Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and R².
- Performed hyperparameter optimization using `RandomizedSearchCV` with cross-validation.
- Evaluated the tuned models, compared their results, and selected the final XGBoost model based on its test performance.
- Saved the selected trained model and its fitted preprocessing component for inference.

## 3. Streamlit Application — Ahmed Tamer

- Designed and implemented the interactive Streamlit application and its overall user interface.
- Created the application's visual layout, custom styling, and responsive presentation.
- Built the vehicle showcase section with example vehicles, image assets, and preset vehicle selections.
- Developed the vehicle specification input form, allowing users to enter the details required for a price estimate.
- Integrated the interface with the model's prediction function to submit vehicle information and display the predicted price.
- Implemented the prediction result presentation, including the estimated price and supporting vehicle information.
- Organized the application assets and model-integration files to support the deployed Streamlit experience.

## Project Outcome

The project brings together data understanding, preprocessing, feature engineering, regression model development, evaluation, hyperparameter optimization, and an interactive Streamlit application to provide used-car price estimates.
