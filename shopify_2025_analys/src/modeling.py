"""
Modeling Module
Time series forecasting models for stock price prediction
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from pathlib import Path
import warnings
import pickle
warnings.filterwarnings('ignore')


def prepare_features_for_modeling(df, target_col='close', lookback_days=5):
    """
    Prepare features for time series modeling
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with stock data
    target_col : str
        Target column to predict
    lookback_days : int
        Number of days to look back for features
        
    Returns:
    --------
    X : pd.DataFrame
        Feature matrix
    y : pd.Series
        Target vector
    """
    print("\n" + "="*50)
    print("PREPARING FEATURES FOR MODELING")
    print("="*50)
    
    df_model = df.copy()
    
    # Create lag features
    print(f"\nCreating lag features (lookback: {lookback_days} days)...")
    for i in range(1, lookback_days + 1):
        df_model[f'close_lag_{i}'] = df_model['close'].shift(i)
        df_model[f'volume_lag_{i}'] = df_model['volume'].shift(i)
        if 'daily_return' in df_model.columns:
            df_model[f'return_lag_{i}'] = df_model['daily_return'].shift(i)
    
    # Create target (next day's close price)
    df_model['target'] = df_model[target_col].shift(-1)
    
    # Select features
    feature_cols = [
        'open', 'high', 'low', 'close', 'volume',
        'daily_return', 'volatility_30d', 'rsi',
        'ma_7', 'ma_30', 'ma_90', 'hl_spread_pct'
    ]
    
    # Add lag features
    for i in range(1, lookback_days + 1):
        feature_cols.extend([f'close_lag_{i}', f'volume_lag_{i}', f'return_lag_{i}'])
    
    # Keep only available columns
    available_features = [col for col in feature_cols if col in df_model.columns]
    
    # Remove rows with NaN (from lag features and target)
    df_model = df_model[available_features + ['target']].dropna()
    
    X = df_model[available_features]
    y = df_model['target']
    
    print(f"   Features used: {len(available_features)}")
    print(f"   Total samples: {len(X)}")
    print(f"   Date range: {df_model.index.min()} to {df_model.index.max()}")
    
    return X, y, df_model.index


def train_test_split_time_series(X, y, dates, test_size=0.2):
    """
    Split data into train and test sets (time series aware)
    
    Parameters:
    -----------
    X : pd.DataFrame
        Feature matrix
    y : pd.Series
        Target vector
    dates : pd.DatetimeIndex
        Date index
    test_size : float
        Proportion of data for testing
        
    Returns:
    --------
    X_train, X_test, y_train, y_test, train_dates, test_dates
    """
    split_idx = int(len(X) * (1 - test_size))
    
    X_train = X.iloc[:split_idx]
    X_test = X.iloc[split_idx:]
    y_train = y.iloc[:split_idx]
    y_test = y.iloc[split_idx:]
    train_dates = dates[:split_idx]
    test_dates = dates[split_idx:]
    
    print(f"\nTrain set: {len(X_train)} samples ({train_dates.min()} to {train_dates.max()})")
    print(f"Test set: {len(X_test)} samples ({test_dates.min()} to {test_dates.max()})")
    
    return X_train, X_test, y_train, y_test, train_dates, test_dates


def evaluate_model(y_true, y_pred, model_name="Model"):
    """
    Evaluate model performance
    
    Parameters:
    -----------
    y_true : array-like
        True values
    y_pred : array-like
        Predicted values
    model_name : str
        Name of the model
        
    Returns:
    --------
    dict
        Dictionary with evaluation metrics
    """
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    # Mean Absolute Percentage Error
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    
    metrics = {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'R2': r2,
        'MAPE': mape
    }
    
    print(f"\n{model_name} Performance:")
    print(f"  RMSE: ${rmse:.2f}")
    print(f"  MAE: ${mae:.2f}")
    print(f"  R² Score: {r2:.4f}")
    print(f"  MAPE: {mape:.2f}%")
    
    return metrics


def train_linear_regression(X_train, y_train, X_test, y_test):
    """
    Train Linear Regression model
    
    Parameters:
    -----------
    X_train, X_test : pd.DataFrame
        Training and testing features
    y_train, y_test : pd.Series
        Training and testing targets
        
    Returns:
    --------
    model : LinearRegression
        Trained model
    metrics : dict
        Evaluation metrics
    """
    print("\n" + "-"*50)
    print("TRAINING LINEAR REGRESSION")
    print("-"*50)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train model
    model = LinearRegression()
    model.fit(X_train_scaled, y_train)
    
    # Predictions
    y_train_pred = model.predict(X_train_scaled)
    y_test_pred = model.predict(X_test_scaled)
    
    # Evaluate
    print("\nTraining Set:")
    train_metrics = evaluate_model(y_train, y_train_pred, "Linear Regression (Train)")
    
    print("\nTest Set:")
    test_metrics = evaluate_model(y_test, y_test_pred, "Linear Regression (Test)")
    
    return model, scaler, test_metrics, y_test_pred


def train_random_forest(X_train, y_train, X_test, y_test, n_estimators=100, max_depth=10):
    """
    Train Random Forest model
    
    Parameters:
    -----------
    X_train, X_test : pd.DataFrame
        Training and testing features
    y_train, y_test : pd.Series
        Training and testing targets
    n_estimators : int
        Number of trees
    max_depth : int
        Maximum depth of trees
        
    Returns:
    --------
    model : RandomForestRegressor
        Trained model
    metrics : dict
        Evaluation metrics
    """
    print("\n" + "-"*50)
    print("TRAINING RANDOM FOREST")
    print("-"*50)
    
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    
    # Predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # Evaluate
    print("\nTraining Set:")
    train_metrics = evaluate_model(y_train, y_train_pred, "Random Forest (Train)")
    
    print("\nTest Set:")
    test_metrics = evaluate_model(y_test, y_test_pred, "Random Forest (Test)")
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\nTop 10 Most Important Features:")
    print(feature_importance.head(10).to_string(index=False))
    
    return model, test_metrics, y_test_pred, feature_importance


def train_gradient_boosting(X_train, y_train, X_test, y_test, n_estimators=100, max_depth=5):
    """
    Train Gradient Boosting model
    
    Parameters:
    -----------
    X_train, X_test : pd.DataFrame
        Training and testing features
    y_train, y_test : pd.Series
        Training and testing targets
    n_estimators : int
        Number of boosting stages
    max_depth : int
        Maximum depth of trees
        
    Returns:
    --------
    model : GradientBoostingRegressor
        Trained model
    metrics : dict
        Evaluation metrics
    """
    print("\n" + "-"*50)
    print("TRAINING GRADIENT BOOSTING")
    print("-"*50)
    
    model = GradientBoostingRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=0.1,
        random_state=42
    )
    
    model.fit(X_train, y_train)
    
    # Predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # Evaluate
    print("\nTraining Set:")
    train_metrics = evaluate_model(y_train, y_train_pred, "Gradient Boosting (Train)")
    
    print("\nTest Set:")
    test_metrics = evaluate_model(y_test, y_test_pred, "Gradient Boosting (Test)")
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\nTop 10 Most Important Features:")
    print(feature_importance.head(10).to_string(index=False))
    
    return model, test_metrics, y_test_pred, feature_importance


def plot_predictions(y_true, y_pred, dates, model_name, save_path=None):
    """
    Plot actual vs predicted values
    
    Parameters:
    -----------
    y_true : array-like
        True values
    y_pred : array-like
        Predicted values
    dates : pd.DatetimeIndex
        Date index
    model_name : str
        Name of the model
    save_path : str, optional
        Path to save the plot
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
    
    # Time series plot
    ax1.plot(dates, y_true, label='Actual', linewidth=1.5, alpha=0.7)
    ax1.plot(dates, y_pred, label='Predicted', linewidth=1.5, alpha=0.7)
    ax1.set_title(f'{model_name} - Actual vs Predicted', fontsize=16, fontweight='bold')
    ax1.set_xlabel('Date', fontsize=12)
    ax1.set_ylabel('Price (USD)', fontsize=12)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Scatter plot
    ax2.scatter(y_true, y_pred, alpha=0.5, s=20)
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax2.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
    ax2.set_xlabel('Actual Price', fontsize=12)
    ax2.set_ylabel('Predicted Price', fontsize=12)
    ax2.set_title('Actual vs Predicted (Scatter)', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        # Show only filename to avoid exposing full paths
        print(f"Plot saved: {Path(save_path).name}")
    plt.close()


def compare_models(results_dict, save_path=None):
    """
    Compare model performance
    
    Parameters:
    -----------
    results_dict : dict
        Dictionary with model names as keys and metrics as values
    save_path : str, optional
        Path to save the comparison plot
    """
    models = list(results_dict.keys())
    metrics = ['RMSE', 'MAE', 'R2', 'MAPE']
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    for i, metric in enumerate(metrics):
        values = [results_dict[model][metric] for model in models]
        axes[i].bar(models, values, color=['steelblue', 'forestgreen', 'coral'])
        axes[i].set_title(f'{metric} Comparison', fontsize=14, fontweight='bold')
        axes[i].set_ylabel(metric, fontsize=12)
        axes[i].tick_params(axis='x', rotation=45)
        axes[i].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        # Show only filename to avoid exposing full paths
        print(f"Comparison plot saved: {Path(save_path).name}")
    plt.close()


def save_model(model, scaler, model_name, model_dir):
    """
    Save trained model and scaler
    
    Parameters:
    -----------
    model : sklearn model
        Trained model
    scaler : sklearn scaler or None
        Feature scaler (if used)
    model_name : str
        Name of the model
    model_dir : str or Path
        Directory to save the model
    """
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    
    # Save model
    model_path = model_dir / f"{model_name}_model.pkl"
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    # Show only filename to avoid exposing full paths
    model_file_name = Path(model_path).name
    print(f"Model saved: {model_file_name}")
    
    # Save scaler if provided
    if scaler is not None:
        scaler_path = model_dir / f"{model_name}_scaler.pkl"
        with open(scaler_path, 'wb') as f:
            pickle.dump(scaler, f)
        # Show only filename to avoid exposing full paths
        scaler_file_name = Path(scaler_path).name
        print(f"Scaler saved: {scaler_file_name}")


def train_all_models(X_train, y_train, X_test, y_test, test_dates, output_dir):
    """
    Train all models and generate comparison
    
    Parameters:
    -----------
    X_train, X_test : pd.DataFrame
        Training and testing features
    y_train, y_test : pd.Series
        Training and testing targets
    test_dates : pd.DatetimeIndex
        Test set dates
    output_dir : str or Path
        Directory to save results
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*50)
    print("TRAINING ALL MODELS")
    print("="*50)
    
    results = {}
    predictions = {}
    
    # Linear Regression
    lr_model, lr_scaler, lr_metrics, lr_pred = train_linear_regression(
        X_train, y_train, X_test, y_test
    )
    results['Linear Regression'] = lr_metrics
    predictions['Linear Regression'] = lr_pred
    plot_predictions(y_test, lr_pred, test_dates, 'Linear Regression',
                    save_path=output_dir / "linear_regression_predictions.png")
    save_model(lr_model, lr_scaler, 'linear_regression', output_dir.parent / "models")
    
    # Random Forest
    rf_model, rf_metrics, rf_pred, rf_importance = train_random_forest(
        X_train, y_train, X_test, y_test
    )
    results['Random Forest'] = rf_metrics
    predictions['Random Forest'] = rf_pred
    plot_predictions(y_test, rf_pred, test_dates, 'Random Forest',
                    save_path=output_dir / "random_forest_predictions.png")
    save_model(rf_model, None, 'random_forest', output_dir.parent / "models")
    
    # Save feature importance
    rf_importance.to_csv(output_dir / "random_forest_feature_importance.csv", index=False)
    
    # Gradient Boosting
    gb_model, gb_metrics, gb_pred, gb_importance = train_gradient_boosting(
        X_train, y_train, X_test, y_test
    )
    results['Gradient Boosting'] = gb_metrics
    predictions['Gradient Boosting'] = gb_pred
    plot_predictions(y_test, gb_pred, test_dates, 'Gradient Boosting',
                    save_path=output_dir / "gradient_boosting_predictions.png")
    save_model(gb_model, None, 'gradient_boosting', output_dir.parent / "models")
    
    # Save feature importance
    gb_importance.to_csv(output_dir / "gradient_boosting_feature_importance.csv", index=False)
    
    # Compare models
    compare_models(results, save_path=output_dir / "model_comparison.png")
    
    # Save results summary
    results_df = pd.DataFrame(results).T
    results_df.to_csv(output_dir / "model_results_summary.csv")
    
    print("\n" + "="*50)
    print("MODEL TRAINING COMPLETE!")
    print("="*50)
    print("\nModel Performance Summary:")
    print(results_df)
    
    return results, predictions


if __name__ == "__main__":
    # Example usage
    data_path = Path(__file__).parent.parent / "data" / "cleaned_data.csv"
    df = pd.read_csv(data_path, index_col='date', parse_dates=True)
    
    X, y, dates = prepare_features_for_modeling(df)
    X_train, X_test, y_train, y_test, train_dates, test_dates = train_test_split_time_series(
        X, y, dates, test_size=0.2
    )
    
    output_dir = Path(__file__).parent.parent / "results" / "modeling"
    train_all_models(X_train, y_train, X_test, y_test, test_dates, output_dir)

