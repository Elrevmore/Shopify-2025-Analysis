"""
Main execution script for Shopify Stock Analysis Project
Runs the complete pipeline: Data Cleaning -> EDA -> Modeling

This script uses relative paths and works in any environment.
All paths are resolved relative to the script location.
"""

import sys
from pathlib import Path
import glob

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from data_cleaning import load_data, clean_data, create_features, save_cleaned_data
from eda import generate_eda_report
from modeling import prepare_features_for_modeling, train_test_split_time_series, train_all_models


def main():
    """
    Main function to run the complete data science pipeline
    """
    print("="*70)
    print("SHOPIFY STOCK ANALYSIS - COMPLETE DATA SCIENCE PROJECT")
    print("="*70)
    
    # Define paths
    project_root = Path(__file__).parent
    data_dir = project_root / "data"
    results_dir = project_root / "results"
    models_dir = project_root / "models"
    
    # Create directories if they don't exist
    data_dir.mkdir(exist_ok=True)
    results_dir.mkdir(exist_ok=True)
    models_dir.mkdir(exist_ok=True)
    
    # Step 1: Data Loading and Cleaning
    print("\n" + "="*70)
    print("STEP 1: DATA LOADING AND CLEANING")
    print("="*70)
    
    # Look for data file - flexible naming (works with any CSV file)
    data_file_patterns = [
        data_dir / "SHOP_*.csv",
        data_dir / "*.csv",
        project_root / "SHOP_*.csv",
        project_root / "*.csv"
    ]
    
    raw_data_path = None
    for pattern in data_file_patterns:
        matches = list(project_root.glob(str(pattern.relative_to(project_root))))
        if matches:
            raw_data_path = matches[0]
            break
    
    if raw_data_path is None or not raw_data_path.exists():
        print(f"ERROR: Could not find data file!")
        print(f"Please ensure your CSV file is in the 'data' folder or project root.")
        print(f"Looking for files matching: SHOP_*.csv or *.csv")
        return
    
    # Load and clean data
    df_raw = load_data(raw_data_path)
    df_clean = clean_data(df_raw)
    df_features = create_features(df_clean)
    
    # Save cleaned data
    cleaned_data_path = data_dir / "cleaned_data.csv"
    save_cleaned_data(df_features, cleaned_data_path)
    
    # Step 2: Exploratory Data Analysis
    print("\n" + "="*70)
    print("STEP 2: EXPLORATORY DATA ANALYSIS")
    print("="*70)
    
    eda_output_dir = results_dir / "eda"
    generate_eda_report(df_features, eda_output_dir)
    
    # Step 3: Modeling
    print("\n" + "="*70)
    print("STEP 3: MODELING")
    print("="*70)
    
    # Prepare features for modeling
    X, y, dates = prepare_features_for_modeling(df_features, lookback_days=5)
    
    # Split data
    X_train, X_test, y_train, y_test, train_dates, test_dates = train_test_split_time_series(
        X, y, dates, test_size=0.2
    )
    
    # Train all models
    modeling_output_dir = results_dir / "modeling"
    results, predictions = train_all_models(
        X_train, y_train, X_test, y_test, test_dates, modeling_output_dir
    )
    
    # Final Summary
    print("\n" + "="*70)
    print("PROJECT COMPLETE!")
    print("="*70)
    # Show only relative paths
    print(f"\nResults saved to: results/")
    print(f"Models saved to: models/")
    print(f"Cleaned data saved to: data/cleaned_data.csv")
    print("\nNext steps:")
    print("1. Review EDA plots in results/eda/")
    print("2. Check model performance in results/modeling/")
    print("3. Explore the Jupyter notebook for interactive analysis")
    print("="*70)


if __name__ == "__main__":
    main()

