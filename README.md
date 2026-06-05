# Car Price Prediction Using Machine Learning

## Project Overview

This project aims to predict the selling price of used cars using Machine Learning techniques. The model is developed using the CarDekho dataset and demonstrates the complete machine learning workflow, including data preprocessing, feature engineering, model training, evaluation, and prediction.

The objective is to help users estimate the market value of a used car based on various factors such as car age, fuel type, transmission type, kilometers driven, ownership history, and current market price.

---

## Problem Statement

Determining the correct resale value of a used car is a challenging task because multiple factors influence the final selling price. This project uses historical car data to build a predictive model that can accurately estimate the selling price of a car.

---

## Dataset Information

### Dataset Source

CarDekho Used Car Dataset

### Features Used

| Feature       | Description                     |
| ------------- | ------------------------------- |
| Car_Name      | Name of the Car                 |
| Year          | Manufacturing Year              |
| Selling_Price | Selling Price (Target Variable) |
| Present_Price | Current Ex-showroom Price       |
| Kms_Driven    | Total Kilometers Driven         |
| Fuel_Type     | Petrol, Diesel, or CNG          |
| Seller_Type   | Dealer or Individual            |
| Transmission  | Manual or Automatic             |
| Owner         | Number of Previous Owners       |

### Target Variable

**Selling_Price**

---

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-Learn
* Joblib
* Google Colab / Jupyter Notebook

---

## Project Workflow

### 1. Data Collection

The CarDekho dataset was loaded into a Pandas DataFrame for analysis and preprocessing.

```python
df = pd.read_csv("car data.csv")
```

---

### 2. Data Preprocessing

The following preprocessing steps were performed:

#### Missing Value Check

```python
df.isnull().sum()
```

#### Duplicate Removal

```python
df.drop_duplicates(inplace=True)
```

#### Feature Engineering

A new feature called **Car_Age** was created.

```python
df["Car_Age"] = 2025 - df["Year"]
```

This feature helps the model better understand the depreciation of a car over time.

#### Feature Removal

The following columns were removed:

```python
Car_Name
Year
```

because they do not contribute significantly to the prediction process.

---

### 3. Encoding Categorical Features

Categorical variables were converted into numerical format using One-Hot Encoding.

Features encoded:

* Fuel_Type
* Seller_Type
* Transmission

```python
pd.get_dummies()
```

---

### 4. Feature Selection

Input Features:

* Present_Price
* Kms_Driven
* Owner
* Car_Age
* Fuel_Type
* Seller_Type
* Transmission

Target Feature:

```python
Selling_Price
```

---

### 5. Train-Test Split

The dataset was divided into training and testing sets.

```python
train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)
```

Training Data: 80%

Testing Data: 20%

---

### 6. Model Training

A Random Forest Regressor was used because it performs well on nonlinear regression problems.

```python
from sklearn.ensemble import RandomForestRegressor

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)
```

---

### 7. Model Evaluation

The model was evaluated using the following metrics:

#### R² Score

Measures how well the model explains the variance in the data.

#### MAE (Mean Absolute Error)

Measures average prediction error.

#### RMSE (Root Mean Squared Error)

Measures prediction accuracy.

Example:

```python
r2_score()
mean_absolute_error()
mean_squared_error()
```

---

## Results

### Performance Metrics

| Metric   | Value |
| -------- | ----- |
| R² Score | ~0.96 |
| MAE      | ~0.54 |
| RMSE     | ~0.89 |

(Note: Values may vary slightly depending on the train-test split and dataset version.)

---

## Data Visualization

The following visualizations were generated:

### Correlation Heatmap

Used to identify relationships between numerical variables.

### Actual vs Predicted Price Plot

Used to compare model predictions with actual values.

### Feature Importance Plot

Used to determine which features have the greatest impact on selling price prediction.

---

## Key Insights

### Car Age

Older cars generally have lower resale values.

### Present Price

Cars with higher current showroom prices usually have higher resale values.

### Kilometers Driven

Cars with high mileage tend to have lower selling prices.

### Transmission Type

Automatic vehicles often retain better resale value than manual vehicles.

### Fuel Type

Diesel vehicles generally maintain higher resale value compared to petrol vehicles.

---

## Model Saving

The trained model was saved using Joblib.

```python
joblib.dump(
    model,
    "car_price_model.pkl"
)
```

The saved model can be loaded later without retraining.

```python
joblib.load(
    "car_price_model.pkl"
)
```

---

## Example Prediction

Input:

```text
Present Price : 7.5
Kms Driven    : 35000
Owner         : 0
Car Age       : 5
Fuel Type     : Petrol
Transmission  : Manual
```

Output:

```text
Predicted Selling Price : ₹5.8 Lakhs
```

---

## Project Structure

```text
Car-Price-Prediction/
│
├── car data.csv
├── CarPricePrediction.ipynb
├── car_price_model.pkl
├── README.md
├── requirements.txt
│
├── screenshots/
│   ├── heatmap.png
│   ├── feature_importance.png
│   └── prediction_graph.png
│
└── outputs/
```

---

## Installation

### Clone Repository

```bash
git clone https://github.com/your-username/car-price-prediction.git
```

### Install Required Packages

```bash
pip install -r requirements.txt
```

### Run Jupyter Notebook

```bash
jupyter notebook
```

Open:

```text
CarPricePrediction.ipynb
```

---

## Requirements

```text
pandas
numpy
matplotlib
seaborn
scikit-learn
joblib
```

---

## Future Enhancements

* Hyperparameter tuning using GridSearchCV.
* Streamlit web application deployment.
* Flask REST API integration.
* Real-time car valuation system.
* Cloud deployment using AWS or Azure.
* Integration with live automobile datasets.

---

## Conclusion

This project successfully demonstrates an end-to-end Machine Learning pipeline for predicting used car prices. Through data preprocessing, feature engineering, model training, and evaluation, the Random Forest Regressor achieved strong predictive performance. The developed model can assist buyers and sellers in estimating fair market values for used vehicles.

---

## Author

**Swetha Krithika M**

Machine Learning Project – Car Price Prediction Using Random Forest Regression

Academic Project Submission
