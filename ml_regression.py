"""
Machine Learning Project: California Housing Price Prediction using Regression
Demonstrating Linear Regression, Regularized Regression (Ridge), and Ensemble Methods (Random Forest)
along with comprehensive model evaluation metrics and visualizations.

Author: AI Assistant
Date: June 2026
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def main():
    print("=" * 70)
    print("      CALIFORNIA HOUSING PRICE PREDICTION: REGRESSION PROJECT      ")
    print("=" * 70)
    
    csv_path = "california_housing.csv"
    
    # 1. Load and save the dataset locally if it doesn't exist
    if not os.path.exists(csv_path):
        print("Dataset CSV not found. Fetching from scikit-learn...")
        housing = fetch_california_housing(as_frame=True)
        df = housing.frame
        # Rename target column to median_house_value
        df = df.rename(columns={"MedHouseVal": "median_house_value"})
        df.to_csv(csv_path, index=False)
        print(f"Dataset saved locally to: {os.path.abspath(csv_path)}")
    else:
        print(f"Loading dataset from local CSV: {csv_path}")
        df = pd.read_csv(csv_path)
        
    # 2. Explore the dataset
    print("\n" + "-" * 50)
    print("DATASET EXPLORATION")
    print("-" * 50)
    print(f"Number of Samples : {df.shape[0]}")
    print(f"Number of Features: {df.shape[1] - 1} + 1 Target Variable")
    print("\nFirst 5 rows of the dataset:")
    print(df.head())
    print("\nSummary Statistics:")
    print(df.describe().T[['mean', 'std', 'min', '50%', 'max']])
    print("-" * 50)
    
    # 3. Train-Test Split & Scaling
    X = df.drop(columns=["median_house_value"])
    y = df["median_house_value"]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"\nTraining set size: {X_train.shape[0]} samples")
    print(f"Testing set size : {X_test.shape[0]} samples")
    
    # Scale features for models sensitive to scale (Linear/Ridge)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 4. Model Training and Evaluation
    print("\n" + "=" * 70)
    print("                       MODEL TRAINING & EVALUATION                     ")
    print("=" * 70)
    
    models = {
        "Linear Regression": (LinearRegression(), X_train_scaled, X_test_scaled),
        "Ridge Regression": (Ridge(alpha=1.0), X_train_scaled, X_test_scaled),
        "Random Forest Regressor": (RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1), X_train, X_test)
    }
    
    results = {}
    predictions = {}
    
    for name, (model, X_tr, X_te) in models.items():
        print(f"Training {name}...")
        model.fit(X_tr, y_train)
        
        # Predictions
        y_train_pred = model.predict(X_tr)
        y_test_pred = model.predict(X_te)
        predictions[name] = y_test_pred
        
        # Metrics
        train_mae = mean_absolute_error(y_train, y_train_pred)
        test_mae = mean_absolute_error(y_test, y_test_pred)
        
        train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
        test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
        
        train_r2 = r2_score(y_train, y_train_pred)
        test_r2 = r2_score(y_test, y_test_pred)
        
        results[name] = {
            "Train MAE": train_mae, "Test MAE": test_mae,
            "Train RMSE": train_rmse, "Test RMSE": test_rmse,
            "Train R2": train_r2, "Test R2": test_r2,
            "Model_Obj": model
        }
        
    # Print results summary table
    print("\n" + "=" * 70)
    print(f"{'Model Name':<25} | {'Test MAE':<10} | {'Test RMSE':<10} | {'Test R2 Score':<12}")
    print("-" * 70)
    for name, metrics in results.items():
        print(f"{name:<25} | {metrics['Test MAE']:.4f}     | {metrics['Test RMSE']:.4f}     | {metrics['Test R2']:.4f}")
    print("=" * 70)
    
    # 5. Visualizations
    print("\nGenerating and saving visualization plots...")
    sns.set_theme(style="whitegrid")
    fig = plt.figure(figsize=(16, 12))
    grid = plt.GridSpec(2, 2, wspace=0.25, hspace=0.3)
    
    # Plot 1: Correlation Heatmap
    ax_heat = fig.add_subplot(grid[0, 0])
    corr = df.corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax_heat, cbar=True, annot_kws={"size": 9})
    ax_heat.set_title("Feature Correlation Heatmap", fontsize=13, fontweight='bold', pad=10)
    
    # Plot 2: Actual vs Predicted (Best Model: Random Forest)
    ax_scatter = fig.add_subplot(grid[0, 1])
    best_model_name = "Random Forest Regressor"
    y_pred_best = predictions[best_model_name]
    
    # Sample 1000 points for clearer visualization
    sample_indices = np.random.choice(len(y_test), size=min(1000, len(y_test)), replace=False)
    y_test_sample = y_test.iloc[sample_indices]
    y_pred_sample = y_pred_best[sample_indices]
    
    sns.scatterplot(x=y_test_sample, y=y_pred_sample, alpha=0.6, color="#2c3e50", ax=ax_scatter)
    # Target line (y = x)
    min_val = min(y_test.min(), y_pred_best.min())
    max_val = max(y_test.max(), y_pred_best.max())
    ax_scatter.plot([min_val, max_val], [min_val, max_val], '--', color='#e74c3c', linewidth=2, label="Perfect Prediction")
    ax_scatter.set_xlabel("Actual Median House Value ($100k)", fontsize=11)
    ax_scatter.set_ylabel("Predicted Median House Value ($100k)", fontsize=11)
    ax_scatter.set_title(f"Actual vs. Predicted - {best_model_name}", fontsize=13, fontweight='bold', pad=10)
    ax_scatter.legend()
    
    # Plot 3: Residuals Distribution
    ax_res = fig.add_subplot(grid[1, 0])
    residuals = y_test - y_pred_best
    sns.histplot(residuals, kde=True, color="#2980b9", bins=50, ax=ax_res)
    ax_res.axvline(x=0, color='#e74c3c', linestyle='--')
    ax_res.set_xlabel("Residuals (Actual - Predicted)", fontsize=11)
    ax_res.set_title("Residuals Error Distribution", fontsize=13, fontweight='bold', pad=10)
    
    # Plot 4: Feature Importance (Random Forest)
    ax_imp = fig.add_subplot(grid[1, 1])
    rf_model = results[best_model_name]["Model_Obj"]
    importances = rf_model.feature_importances_
    features = X.columns
    indices = np.argsort(importances)
    
    ax_imp.barh(range(len(indices)), importances[indices], color="#27ae60", align="center")
    ax_imp.set_yticks(range(len(indices)))
    ax_imp.set_yticklabels([features[i] for i in indices])
    ax_imp.set_xlabel("Relative Importance", fontsize=11)
    ax_imp.set_title("Feature Importances (Random Forest)", fontsize=13, fontweight='bold', pad=10)
    
    plt.suptitle("California Housing Regression Analysis", fontsize=18, fontweight='bold', y=0.96)
    output_image_path = "regression_results.png"
    plt.savefig(output_image_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Visualizations saved successfully to: {os.path.abspath(output_image_path)}")
    print("=" * 70)

if __name__ == "__main__":
    main()
