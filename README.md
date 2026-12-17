# Used Car Price Prediction

An end-to-end machine learning project that estimates the market price of a used vehicle from its specifications. It includes data understanding, exploratory data analysis, feature engineering, preprocessing, regression model comparison, hyperparameter tuning, and an interactive Streamlit application powered by XGBoost.

## Live Demo

Try the deployed application:

**[CarPrice AI – Used Car Price Prediction](https://carpriceprediction8.streamlit.app/)**

Enter a vehicle's specifications to receive an estimated used-car price. The prediction is an estimate based on the trained model, not a guaranteed market price.

## Project Overview

The model predicts a used car's price using vehicle information such as:

- Manufacturer
- Condition
- Number of cylinders
- Fuel type
- Odometer mileage
- Title status
- Transmission
- Drive type
- Vehicle type
- Paint color
- State
- Car age (`car_age`)
- Average annual mileage (`miles_per_year`), calculated from odometer mileage and car age

The target variable is `price`. The project uses a reproducible sample of 100,000 records from the Craigslist used-vehicles dataset.

## Dataset

- **Original source:** [Craigslist Used Cars EDA – Hugging Face](https://huggingface.co/datasets/Yoad22/craigslist-used-cars-eda)
- **Dataset file loaded by the notebook:** `vehicles_clean.csv`
- **Loading method:** The notebook reads the dataset directly from Hugging Face using the `hf://` URL. This keeps the data-loading process consistent across local environments, Kaggle, and Google Colab, without requiring a separate manual download in each environment.
- **Repository CSV copy:** `data/vehicles_dataset.csv` is included as a convenient local copy/reference. It is not the source used by the notebook's default data-loading cell.
- **Target:** `price`
- **Sample size:** 100,000 rows, selected with `random_state=42`

The notebook's Hugging Face loading step requires an internet connection and the `huggingface_hub` dependency listed in `requirements.txt`.

## Project Workflow

The notebook `NoteBooks/car-price-prediction.ipynb` documents the complete workflow:

1. Importing the required libraries and loading the dataset directly from Hugging Face.
2. Data understanding and exploratory data analysis (EDA), including statistical summaries and visualizations.
3. Feature engineering, using the existing `car_age` feature from the dataset and creating `miles_per_year` by dividing `odometer` by `car_age` (with a minimum denominator of 1).
4. Splitting the data into training and testing sets.
5. Data preprocessing using a `ColumnTransformer`, `OneHotEncoder`, and `StandardScaler`.
6. Training and comparing baseline regression models:
   - Linear Regression
   - Decision Tree Regressor
   - Random Forest Regressor
   - Gradient Boosting Regressor
   - XGBoost Regressor
7. Hyperparameter tuning for the tree-based models using `RandomizedSearchCV` with 3-fold cross-validation.
8. Evaluating the tuned models on the held-out test set and comparing their performance.
9. Exporting the selected XGBoost model and preprocessing component for inference.

## Model Performance

All results below are taken from the executed notebook. The dataset sample contains 100,000 rows and the models are evaluated on the same held-out test set.

### Baseline Model Comparison

| Model | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|
| Random Forest | 2,811.23 | 4,700.22 | 0.8482 |
| XGBoost | 3,199.17 | 4,951.75 | 0.8315 |
| Gradient Boosting | 3,871.05 | 5,807.20 | 0.7683 |
| Decision Tree | 3,669.71 | 6,407.39 | 0.7179 |
| Linear Regression | 4,594.67 | 6,474.27 | 0.7120 |

### Tuned Model Comparison

Hyperparameter tuning was performed with `RandomizedSearchCV` (20 parameter samples and 3-fold cross-validation for each model).

| Model | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|
| XGBoost | 2,881.33 | 4,551.04 | 0.8577 |
| Random Forest | 2,863.75 | 4,690.72 | 0.8488 |
| Gradient Boosting | 3,256.52 | 5,048.90 | 0.8248 |
| Decision Tree | 3,603.57 | 5,642.87 | 0.7812 |

### Selected Model

The tuned XGBoost model was selected as the final model because it achieved the **lowest test RMSE (4,551.04)** and the **highest test R² (0.8577)** among the tuned models.

| Metric | Test Result |
|---|---:|
| R² | 0.8577 |
| MAE | 2,881.33 |
| RMSE | 4,551.04 |

MAE and RMSE are expressed in the dataset's price units. These metrics describe performance on the held-out test set; predictions are estimates and are not guaranteed market prices.

## Repository Structure

```text
Car_Price_prediction/
├── NoteBooks/
│   └── car-price-prediction.ipynb
├── data/
│   └── vehicles_dataset.csv
├── streamlit/
│   ├── app.py
│   ├── model/
│   │   ├── __init__.py
│   │   └── predict.py
│   ├── Car_price_model/
│   │   ├── preprocessor.pkl
│   │   └── xgboost_model.json
│   └── assets/
│       └── cars/
│           ├── hero.jpg
│           ├── mercedes.jpg
│           ├── bmw.jpg
│           ├── dodge.jpg
│           ├── hyundai.jpg
│           ├── toyota.jpg
│           └── gmc.jpg
├── .gitattributes
├── .gitignore
├── README.md
└── requirements.txt
```

## Run the Streamlit Application Locally

1. Clone the repository:

   ```bash
   git clone https://github.com/ahmedhalawa215-stack/Car_Price_prediction.git
   cd Car_Price_prediction
   ```

2. (Recommended) Create and activate a virtual environment.

   **Windows:**
   ```bash
   python -m venv venv
   venv\\Scripts\\activate
   ```

   **macOS / Linux:**
   ```bash
   python -m venv venv
   source venv/bin/activate
   ```

3. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Start the Streamlit app:

   ```bash
   cd streamlit
   streamlit run app.py
   ```

## Notes

- The Streamlit application uses the exported XGBoost model and fitted preprocessing object; it does not retrain the model when a user makes a prediction.
- The exported XGBoost model and fitted preprocessor are stored in `streamlit/Car_price_model/`.
- Prediction and preprocessing integration code is stored in `streamlit/model/predict.py`.
- The Streamlit vehicle images, including the hero image and showcase car images, are stored in `streamlit/assets/cars/`.
- `car_age` is used as a model feature, and `miles_per_year` is calculated during inference using the same feature-engineering formula applied during training.
- The deployed application is hosted on Streamlit Community Cloud.

## Contributions

### Ahmed Tamer — Data Understanding & Preprocessing

- Conducted data understanding and exploratory data analysis (EDA) to examine the dataset, identify patterns, and understand the distributions of the features and target variable.
- Inspected data quality, handled data-cleaning requirements, and prepared the dataset for machine learning.
- Worked with the existing `car_age` feature and created the derived `miles_per_year` feature from odometer mileage and car age.
- Prepared categorical and numerical features for modeling.
- Applied categorical encoding using `OneHotEncoder` and numerical scaling using `StandardScaler`, organized through a `ColumnTransformer`.
- Prepared the training and testing datasets using the train/test split.

### Ahmed Halawa — Model Development & Evaluation

- Developed, trained, and compared multiple regression models, including Linear Regression, Decision Tree, Random Forest, Gradient Boosting, and XGBoost.
- Established baseline results and compared model performance on the held-out test dataset.
- Evaluated models using key regression metrics: Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and R².
- Performed hyperparameter optimization using `RandomizedSearchCV` with cross-validation.
- Evaluated the tuned models, compared their results, and selected the final XGBoost model based on its test performance.
- Saved the selected trained model and its fitted preprocessing component for inference.

### Streamlit Application — Ahmed Tamer

- Designed and implemented the interactive Streamlit application and its overall user interface.
- Created the application's visual layout, custom styling, and responsive presentation.
- Built the vehicle showcase section with example vehicles, image assets, and preset vehicle selections.
- Developed the vehicle specification input form, allowing users to enter the details required for a price estimate.
- Integrated the interface with the model's prediction function to submit vehicle information and display the predicted price.
- Implemented the prediction result presentation, including the estimated price and supporting vehicle information.
- Organized the application assets and model-integration files to support the deployed Streamlit experience.
