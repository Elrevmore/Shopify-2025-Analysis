"""
Exploratory Data Analysis Module
Creates visualizations and statistical summaries
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def basic_statistics(df):
    """
    Generate basic statistical summary
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with stock data
    """
    print("\n" + "="*50)
    print("BASIC STATISTICS")
    print("="*50)
    
    print("\n1. Dataset Overview:")
    print(f"   Total records: {len(df)}")
    print(f"   Date range: {df.index.min()} to {df.index.max()}")
    print(f"   Total days: {(df.index.max() - df.index.min()).days}")
    
    print("\n2. Price Statistics:")
    price_cols = ['open', 'high', 'low', 'close', 'adj_close']
    print(df[price_cols].describe())
    
    print("\n3. Volume Statistics:")
    print(df['volume'].describe())
    
    print("\n4. Returns Statistics:")
    if 'daily_return' in df.columns:
        print(df['daily_return'].describe())
    
    print("\n5. Correlation Matrix (Price & Volume):")
    corr_cols = ['open', 'high', 'low', 'close', 'volume']
    if all(col in df.columns for col in corr_cols):
        corr_matrix = df[corr_cols].corr()
        print(corr_matrix)
    
    print("="*50)


def plot_price_over_time(df, save_path=None):
    """
    Plot closing price over time
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with stock data
    save_path : str, optional
        Path to save the plot
    """
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(df.index, df['close'], linewidth=1.5, label='Close Price')
    ax.set_title('Shopify Stock Price Over Time', fontsize=16, fontweight='bold')
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Price (USD)', fontsize=12)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        # Show only filename to avoid exposing full paths
        print(f"Plot saved: {Path(save_path).name}")
    plt.close()


def plot_volume_over_time(df, save_path=None):
    """
    Plot trading volume over time
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with stock data
    save_path : str, optional
        Path to save the plot
    """
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.bar(df.index, df['volume'], alpha=0.6, color='steelblue', width=1)
    ax.set_title('Trading Volume Over Time', fontsize=16, fontweight='bold')
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Volume', fontsize=12)
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        # Show only filename to avoid exposing full paths
        print(f"Plot saved: {Path(save_path).name}")
    plt.close()


def plot_ohlc_candlestick(df, save_path=None, sample_size=500):
    """
    Plot OHLC candlestick chart (simplified)
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with stock data
    save_path : str, optional
        Path to save the plot
    sample_size : int
        Number of recent days to plot
    """
    # Sample recent data for better visualization
    df_sample = df.tail(sample_size)
    
    fig, ax = plt.subplots(figsize=(16, 8))
    
    # Plot candlesticks
    for i, (date, row) in enumerate(df_sample.iterrows()):
        color = 'green' if row['close'] >= row['open'] else 'red'
        # High-Low line
        ax.plot([i, i], [row['low'], row['high']], color='black', linewidth=0.5)
        # Open-Close box
        box_height = abs(row['close'] - row['open'])
        bottom = min(row['open'], row['close'])
        ax.bar(i, box_height, bottom=bottom, color=color, alpha=0.7, width=0.6)
    
    ax.set_title(f'OHLC Candlestick Chart (Last {sample_size} Days)', 
                 fontsize=16, fontweight='bold')
    ax.set_xlabel('Trading Days', fontsize=12)
    ax.set_ylabel('Price (USD)', fontsize=12)
    ax.set_xticks(range(0, len(df_sample), max(1, len(df_sample)//10)))
    ax.set_xticklabels([df_sample.index[i].strftime('%Y-%m-%d') 
                        for i in range(0, len(df_sample), max(1, len(df_sample)//10))],
                       rotation=45, ha='right')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        # Show only filename to avoid exposing full paths
        print(f"Plot saved: {Path(save_path).name}")
    plt.close()


def plot_returns_distribution(df, save_path=None):
    """
    Plot distribution of daily returns
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with stock data
    save_path : str, optional
        Path to save the plot
    """
    if 'daily_return' not in df.columns:
        print("daily_return column not found!")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Histogram
    axes[0].hist(df['daily_return'].dropna(), bins=50, alpha=0.7, color='steelblue', edgecolor='black')
    axes[0].axvline(df['daily_return'].mean(), color='red', linestyle='--', 
                    label=f'Mean: {df["daily_return"].mean():.4f}')
    axes[0].set_title('Distribution of Daily Returns', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Daily Return', fontsize=12)
    axes[0].set_ylabel('Frequency', fontsize=12)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Q-Q plot (simplified)
    from scipy import stats
    stats.probplot(df['daily_return'].dropna(), dist="norm", plot=axes[1])
    axes[1].set_title('Q-Q Plot (Normal Distribution)', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        # Show only filename to avoid exposing full paths
        print(f"Plot saved: {Path(save_path).name}")
    plt.close()


def plot_moving_averages(df, save_path=None):
    """
    Plot price with moving averages
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with stock data
    save_path : str, optional
        Path to save the plot
    """
    if not all(col in df.columns for col in ['ma_7', 'ma_30', 'ma_90']):
        print("Moving average columns not found!")
        return
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    ax.plot(df.index, df['close'], label='Close Price', linewidth=1.5, alpha=0.7)
    ax.plot(df.index, df['ma_7'], label='MA 7', linewidth=1.5, alpha=0.8)
    ax.plot(df.index, df['ma_30'], label='MA 30', linewidth=1.5, alpha=0.8)
    ax.plot(df.index, df['ma_90'], label='MA 90', linewidth=1.5, alpha=0.8)
    
    ax.set_title('Price with Moving Averages', fontsize=16, fontweight='bold')
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Price (USD)', fontsize=12)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        # Show only filename to avoid exposing full paths
        print(f"Plot saved: {Path(save_path).name}")
    plt.close()


def plot_volatility(df, save_path=None):
    """
    Plot volatility over time
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with stock data
    save_path : str, optional
        Path to save the plot
    """
    if 'volatility_30d' not in df.columns:
        print("volatility_30d column not found!")
        return
    
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(df.index, df['volatility_30d'], linewidth=1.5, color='orange')
    ax.fill_between(df.index, df['volatility_30d'], alpha=0.3, color='orange')
    ax.set_title('30-Day Rolling Volatility', fontsize=16, fontweight='bold')
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Volatility', fontsize=12)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        # Show only filename to avoid exposing full paths
        print(f"Plot saved: {Path(save_path).name}")
    plt.close()


def plot_correlation_heatmap(df, save_path=None):
    """
    Plot correlation heatmap
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with stock data
    save_path : str, optional
        Path to save the plot
    """
    corr_cols = ['open', 'high', 'low', 'close', 'adj_close', 'volume', 
                 'daily_return', 'volatility_30d']
    available_cols = [col for col in corr_cols if col in df.columns]
    
    if len(available_cols) < 3:
        print("Not enough columns for correlation analysis!")
        return
    
    fig, ax = plt.subplots(figsize=(10, 8))
    corr_matrix = df[available_cols].corr()
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title('Correlation Heatmap', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        # Show only filename to avoid exposing full paths
        print(f"Plot saved: {Path(save_path).name}")
    plt.close()


def plot_rsi(df, save_path=None):
    """
    Plot RSI indicator
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with stock data
    save_path : str, optional
        Path to save the plot
    """
    if 'rsi' not in df.columns:
        print("RSI column not found!")
        return
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
    
    # Price
    ax1.plot(df.index, df['close'], linewidth=1.5, color='black')
    ax1.set_title('Close Price', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Price (USD)', fontsize=12)
    ax1.grid(True, alpha=0.3)
    
    # RSI
    ax2.plot(df.index, df['rsi'], linewidth=1.5, color='purple')
    ax2.axhline(y=70, color='r', linestyle='--', label='Overbought (70)')
    ax2.axhline(y=30, color='g', linestyle='--', label='Oversold (30)')
    ax2.fill_between(df.index, 30, 70, alpha=0.1, color='gray')
    ax2.set_title('RSI (14-day)', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Date', fontsize=12)
    ax2.set_ylabel('RSI', fontsize=12)
    ax2.set_ylim(0, 100)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        # Show only filename to avoid exposing full paths
        print(f"Plot saved: {Path(save_path).name}")
    plt.close()


def generate_eda_report(df, output_dir):
    """
    Generate complete EDA report with all visualizations
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with stock data
    output_dir : str or Path
        Directory to save all plots
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*50)
    print("GENERATING EDA REPORT")
    print("="*50)
    
    # Basic statistics
    basic_statistics(df)
    
    # Generate all plots
    print("\nGenerating visualizations...")
    plot_price_over_time(df, save_path=output_dir / "01_price_over_time.png")
    plot_volume_over_time(df, save_path=output_dir / "02_volume_over_time.png")
    plot_ohlc_candlestick(df, save_path=output_dir / "03_ohlc_candlestick.png")
    plot_returns_distribution(df, save_path=output_dir / "04_returns_distribution.png")
    plot_moving_averages(df, save_path=output_dir / "05_moving_averages.png")
    plot_volatility(df, save_path=output_dir / "06_volatility.png")
    plot_correlation_heatmap(df, save_path=output_dir / "07_correlation_heatmap.png")
    plot_rsi(df, save_path=output_dir / "08_rsi.png")
    
    print("\n" + "="*50)
    print("EDA REPORT COMPLETE!")
    # Show only directory name to avoid exposing full paths
    print(f"All plots saved to: results/eda/")
    print("="*50)


if __name__ == "__main__":
    # Example usage
    data_path = Path(__file__).parent.parent / "data" / "cleaned_data.csv"
    df = pd.read_csv(data_path, index_col='date', parse_dates=True)
    
    output_dir = Path(__file__).parent.parent / "results" / "eda"
    generate_eda_report(df, output_dir)

