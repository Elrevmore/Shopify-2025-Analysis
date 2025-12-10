"""
Configuration file for Shopify Stock Analysis Project
Modify these settings to customize the analysis
"""

# Data paths
DATA_DIR = "data"
RAW_DATA_FILE = "SHOP_2000-05-20_2025-11-17.csv"
CLEANED_DATA_FILE = "cleaned_data.csv"

# Results paths
RESULTS_DIR = "results"
EDA_OUTPUT_DIR = "results/eda"
MODELING_OUTPUT_DIR = "results/modeling"
MODELS_DIR = "models"

# Modeling parameters
LOOKBACK_DAYS = 5  # Number of days to look back for lag features
TEST_SIZE = 0.2  # Proportion of data for testing (20%)

# Model parameters
RANDOM_FOREST_N_ESTIMATORS = 100
RANDOM_FOREST_MAX_DEPTH = 10

GRADIENT_BOOSTING_N_ESTIMATORS = 100
GRADIENT_BOOSTING_MAX_DEPTH = 5
GRADIENT_BOOSTING_LEARNING_RATE = 0.1

# Feature engineering parameters
MA_WINDOWS = [7, 30, 90]  # Moving average windows
VOLATILITY_WINDOW = 30  # Volatility rolling window
RSI_WINDOW = 14  # RSI calculation window

# Visualization parameters
CANDLESTICK_SAMPLE_SIZE = 500  # Number of days for candlestick chart
FIGURE_DPI = 300  # Resolution for saved figures

