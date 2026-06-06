# Machine Learning Project: California Housing Price Regression

A complete machine learning project predicting median housing values in California districts using standard regression techniques and ensemble methods.

---

## 1. Project Overview & Objectives
Predicting real estate prices is a classic machine learning task that aids urban planning, real estate valuation, and financial forecasting. The objective of this project is to model and predict the **median house value** in California districts based on socioeconomic and demographic indicators from the 1990 census. 

This project explores and compares three distinct regression techniques:
* **Linear Regression**: A classic linear model that establishes baseline relationships.
* **Ridge Regression**: A regularized linear model using $L_2$ regularization to prevent overfitting.
* **Random Forest Regressor**: A robust, non-linear ensemble algorithm based on bagging decision trees.

---

## 2. Dataset Information
The project utilizes the **California Housing Dataset** (originally derived from the 1990 U.S. Census). 
* **Target Variable (`median_house_value`)**: Median house value for California districts (expressed in units of $100k, capped at 5.0).
* **Predictor Features**:
  1. `MedInc`: Median income in block group (heavily correlates with housing values).
  2. `HouseAge`: Median house age in block group.
  3. `AveRooms`: Average number of rooms per household.
  4. `AveBedrms`: Average number of bedrooms per household.
  5. `Population`: Block group population.
  6. `AveOccup`: Average number of household members.
  7. `Latitude`: Block group latitude (geographic location).
  8. `Longitude`: Block group longitude (geographic location).

---

## 3. Methodology & Implementation Pipeline
The python pipeline (`ml_regression.py`) implements the following steps:
1. **Data Acquisition**: Programmatically fetches the dataset from scikit-learn and caches it locally as `california_housing.csv` for reproducibility.
2. **Exploratory Data Analysis (EDA)**: Computes summary statistics and computes a Pearson correlation matrix.
3. **Train-Test Split**: Divides the data into an **80% training set** (to fit models) and a **20% testing set** (for evaluation), using a fixed random seed (`42`) for reproducibility.
4. **Feature Scaling**: Applies standard scaling (z-score normalization) to the features. This is critical for the performance of Linear and Ridge regression models.
5. **Model Fitting**: Trains all three models on the training partition.
6. **Evaluation & Diagnosis**: Tests all models on unseen data and computes MAE, RMSE, and $R^2$ scores.
7. **Visualization**: Saves diagnostic plots including:
   - Feature correlation heatmap
   - Actual vs. predicted scatter plot for the best model
   - Residual error distribution
   - Feature importances

---

## 4. Key Performance Results

| Regression Model | Test MAE | Test RMSE | Test $R^2$ Score |
| :--- | :---: | :---: | :---: |
| **Linear Regression** | 0.5332 | 0.7456 | 0.5758 |
| **Ridge Regression** | 0.5332 | 0.7456 | 0.5758 |
| **Random Forest Regressor** | **0.3459** | **0.5231** | **0.7912** |

### **Analysis & Interpretation**
1. **Random Forest Performance**: The Random Forest Regressor outperformed the linear models by a wide margin, achieving an **$R^2$ score of 0.7912** (explaining roughly 79% of the test set's price variance) compared to **0.5758** for the linear baselines.
2. **MAE & RMSE**: Under Random Forest, the Mean Absolute Error was reduced to **0.3459** (approx. **$34,590** in absolute price), meaning predictions are on average within $34.5k of the true median value.
3. **Feature Importance**: Geographic coordinates (`Latitude`, `Longitude`) and socioeconomic status (`MedInc`) are the most dominant predictors. The linear models struggled with geographic features because their relationship to price is complex and non-linear (e.g., coastal areas have higher prices).

---

## 5. Visual Output
The execution of the python script generates the following visualization file:
* **`regression_results.png`**: A high-resolution 4-panel diagnostic plot verifying the correlation matrices, residual distribution (centered near 0), actual vs. predicted values, and feature importances.

---

## 6. Project Setup & Execution Instructions

### **Prerequisites**
Ensure you have Python 3 installed along with the following libraries:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

### **Running the Project**
Run the main script using the command line:
```bash
python ml_regression.py
```
This command will:
1. Generate `california_housing.csv` (if not already present).
2. Train the models and display performance metrics in the console.
3. Export the diagnostic figures as `regression_results.png`.
# Ahmad-Machine-Learning
# Ahmad-Machine-Learning
