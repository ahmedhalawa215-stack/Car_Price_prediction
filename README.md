# Used Car Price Prediction

An end-to-end machine learning project that estimates the market price of a used vehicle from its specifications. It includes data analysis, feature engineering, preprocessing, regression model comparison, hyperparameter tuning, and an interactive Streamlit application powered by XGBoost.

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
- Car age

The target variable is `price`. The project uses a sample of 100,000 records from the Craigslist used-vehicles dataset.

## Dataset

- **Source:** [Craigslist Used Cars EDA – Hugging Face](https://huggingface.co/datasets/Yoad22/craigslist-used-cars-eda)
- **File used in this repository:** `data/vehicles_dataset.csv`
- **Target:** `price`

## Project Workflow

The notebook `NoteBooks/car-price-prediction.ipynb` documents the project workflow:

1. Importing the required libraries and loading the dataset.
2. Exploratory Data Analysis (EDA) and data visualization.
3. Feature engineering, including deriving car age from the vehicle year.
4. Data preprocessing using a `ColumnTransformer`, `OneHotEncoder`, and `StandardScaler`.
5. Training and comparing regression models:
   - Linear Regression
   - Decision Tree Regressor
   - Random Forest Regressor
   - Gradient Boosting Regressor
   - XGBoost Regressor
6. Hyperparameter tuning and model evaluation.
7. Exporting the trained model and preprocessing component for inference.

## Model Performance

The final tuned XGBoost model was evaluated on the held-out test set. The recorded results are:

| Metric | Test Result |
|---|---:|
| R² | 0.8525 |
| MAE | 2,951.70 |
| RMSE | 4,666.43 |

These metrics describe the model's performance on the project's test split. Predictions are estimates and are not guaranteed market prices.

## Repository Structure

```text
Car_Price_prediction/
├── NoteBooks/
│   └── car-price-prediction.ipynb
├── data/
│   └── vehicles_dataset.csv
├── streamlit/
│   ├── app2.py
│   └── Car_price_model/
│       ├── preprocessor.pkl
│       └── xgboost_model.json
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
   streamlit run app2.py
   ```

## Notes

- The Streamlit application uses the exported XGBoost model and fitted preprocessing object; it does not retrain the model when a user makes a prediction.
- The model files are stored in `streamlit/Car_price_model/`.
- The deployed application is hosted on Streamlit Community Cloud.
