"""
Data Cleaning Module
Handles data loading, cleaning, and preprocessing
"""

import pandas as pd
import numpy as np
from pathlib import Path


def load_data(file_path):
    """
    Load the CSV file into a pandas DataFrame
    
    Parameters:
    -----------
    file_path : str
        Path to the CSV file
        
    Returns:
    --------
    pd.DataFrame
        Raw data loaded from CSV
    """
    # Show only filename, not full path
    file_name = Path(file_path).name
    print(f"Loading data from {file_name}...")
    df = pd.read_csv(file_path)
    print(f"Data loaded successfully! Shape: {df.shape}")
    return df


def clean_data(df):
    """
    Clean the stock data by removing invalid rows and fixing data types
    
    Parameters:
    -----------
    df : pd.DataFrame
        Raw data DataFrame
        
    Returns:
    --------
    pd.DataFrame
        Cleaned DataFrame
    """
    print("\n" + "="*50)
    print("DATA CLEANING")
    print("="*50)
    
    # Make a copy to avoid modifying original
    df_clean = df.copy()
    
    # Display initial info
    print(f"\nInitial shape: {df_clean.shape}")
    print(f"Initial columns: {df_clean.columns.tolist()}")
    
    # Remove rows where date is empty or contains 'SHOP' (header issues)
    print("\n1. Removing invalid rows...")
    initial_rows = len(df_clean)
    df_clean = df_clean[df_clean['date'].notna()]
    df_clean = df_clean[~df_clean['date'].str.contains('SHOP', na=False)]
    removed_rows = initial_rows - len(df_clean)
    print(f"   Removed {removed_rows} invalid rows")
    
    # Convert date to datetime
    print("\n2. Converting date column to datetime...")
    df_clean['date'] = pd.to_datetime(df_clean['date'], errors='coerce')
    
    # Remove rows with invalid dates
    df_clean = df_clean[df_clean['date'].notna()]
    print(f"   Valid dates: {len(df_clean)} rows")
    
    # Convert numeric columns
    print("\n3. Converting numeric columns...")
    numeric_cols = ['open', 'high', 'low', 'close', 'adj_close', 'volume']
    for col in numeric_cols:
        df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
    
    # Sort by date
    print("\n4. Sorting by date...")
    df_clean = df_clean.sort_values('date').reset_index(drop=True)
    
    # Check for missing values
    print("\n5. Checking for missing values...")
    missing = df_clean.isnull().sum()
    if missing.sum() > 0:
        print("   Missing values found:")
        print(missing[missing > 0])
        # Forward fill for price columns, 0 for volume
        df_clean[numeric_cols[:-1]] = df_clean[numeric_cols[:-1]].ffill()
        df_clean['volume'] = df_clean['volume'].fillna(0)
        print("   Missing values filled")
    else:
        print("   No missing values found!")
    
    # Remove duplicates
    print("\n6. Checking for duplicates...")
    duplicates = df_clean.duplicated(subset=['date']).sum()
    if duplicates > 0:
        print(f"   Found {duplicates} duplicate dates, removing...")
        df_clean = df_clean.drop_duplicates(subset=['date'], keep='first')
    else:
        print("   No duplicates found!")
    
    # Validate data quality
    print("\n7. Data quality checks...")
    # Check for negative prices
    price_cols = ['open', 'high', 'low', 'close', 'adj_close']
    negative_prices = (df_clean[price_cols] < 0).any().any()
    if negative_prices:
        print("   Warning: Found negative prices!")
    else:
        print("   ✓ All prices are non-negative")
    
    # Check high >= low
    invalid_high_low = (df_clean['high'] < df_clean['low']).sum()
    if invalid_high_low > 0:
        print(f"   Warning: Found {invalid_high_low} rows where high < low")
    else:
        print("   ✓ High >= Low for all rows")
    
    # Set date as index
    df_clean = df_clean.set_index('date')
    
    print(f"\nFinal cleaned shape: {df_clean.shape}")
    print(f"Date range: {df_clean.index.min()} to {df_clean.index.max()}")
    print("\n" + "="*50)
    
    return df_clean


def create_features(df):
    """
    Create additional features for analysis
    
    Parameters:
    -----------
    df : pd.DataFrame
        Cleaned DataFrame with date as index
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with additional features
    """
    print("\n" + "="*50)
    print("FEATURE ENGINEERING")
    print("="*50)
    
    df_features = df.copy()
    
    # Daily returns
    print("\n1. Creating daily returns...")
    df_features['daily_return'] = df_features['close'].pct_change()
    
    # Price change
    print("2. Creating price change...")
    df_features['price_change'] = df_features['close'].diff()
    
    # Volatility (rolling standard deviation of returns)
    print("3. Creating volatility (30-day rolling)...")
    df_features['volatility_30d'] = df_features['daily_return'].rolling(window=30).std()
    
    # Moving averages
    print("4. Creating moving averages...")
    df_features['ma_7'] = df_features['close'].rolling(window=7).mean()
    df_features['ma_30'] = df_features['close'].rolling(window=30).mean()
    df_features['ma_90'] = df_features['close'].rolling(window=90).mean()
    
    # RSI (Relative Strength Index) - simplified
    print("5. Creating RSI (14-day)...")
    delta = df_features['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df_features['rsi'] = 100 - (100 / (1 + rs))
    
    # Volume moving average
    print("6. Creating volume moving average...")
    df_features['volume_ma_30'] = df_features['volume'].rolling(window=30).mean()
    
    # High-Low spread
    print("7. Creating high-low spread...")
    df_features['hl_spread'] = df_features['high'] - df_features['low']
    df_features['hl_spread_pct'] = (df_features['hl_spread'] / df_features['close']) * 100
    
    print(f"\nTotal features created: {len(df_features.columns) - len(df.columns)}")
    print("="*50)
    
    return df_features


def save_cleaned_data(df, output_path):
    """
    Save cleaned data to CSV
    
    Parameters:
    -----------
    df : pd.DataFrame
        Cleaned DataFrame
    output_path : str
        Path to save the cleaned data
    """
    df.to_csv(output_path)
    # Show only relative path
    output_name = Path(output_path).name
    print(f"\nCleaned data saved to {output_name}")


if __name__ == "__main__":
    # Example usage
    data_path = Path(__file__).parent.parent / "data" / "SHOP_2000-05-20_2025-11-17.csv"
    df_raw = load_data(data_path)
    df_clean = clean_data(df_raw)
    df_features = create_features(df_clean)
    
    output_path = Path(__file__).parent.parent / "data" / "cleaned_data.csv"
    save_cleaned_data(df_features, output_path)

