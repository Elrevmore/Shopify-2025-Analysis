# Shopify Stock Analysis - Complete Data Science Project

A comprehensive junior-level data science project analyzing Shopify (SHOP) stock data from 2015 to 2025. This project demonstrates the complete data science workflow: data cleaning, exploratory data analysis (EDA), and predictive modeling.

**✅ Fully Portable**: This project uses only relative paths and works in any environment (Windows, macOS, Linux). Ready for GitHub!

## 📊 Project Overview

This project analyzes historical stock price data for Shopify Inc. (SHOP) and builds predictive models to forecast future stock prices. The analysis includes:

- **Data Cleaning**: Handling missing values, data type conversions, and quality checks
- **Exploratory Data Analysis**: Statistical summaries, visualizations, and pattern identification
- **Feature Engineering**: Creating technical indicators and lag features
- **Modeling**: Training multiple machine learning models for price prediction

## 🗂️ Project Structure

```
shopify_2025_analys/
│
├── data/                          # Data directory
│   ├── SHOP_2000-05-20_2025-11-17.csv    # Raw data
│   └── cleaned_data.csv                   # Cleaned data (generated)
│
├── src/                           # Source code modules
│   ├── __init__.py
│   ├── data_cleaning.py          # Data cleaning and preprocessing
│   ├── eda.py                     # Exploratory data analysis
│   └── modeling.py                # Machine learning models
│
├── notebooks/                     # Jupyter notebooks (optional)
│   └── analysis.ipynb            # Interactive analysis notebook
│
├── results/                       # Output directory
│   ├── eda/                      # EDA visualizations
│   └── modeling/                 # Model results and plots
│
├── models/                        # Saved models
│
├── main.py                        # Main execution script
├── requirements.txt               # Python dependencies
├── .gitignore                    # Git ignore file
└── README.md                     # This file
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- pip (Python package installer)

### Installation

1. **Clone or download this repository**
   ```bash
   git clone <repository-url>
   cd shopify_2025_analys
   ```

2. **Create a virtual environment (recommended)**
   ```bash
   python -m venv venv
   
   # On Windows
   venv\Scripts\activate
   
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install required packages**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run setup script (optional but recommended)**
   ```bash
   python setup.py
   ```
   This will create directories and verify dependencies.

5. **Add your data file**
   - Place your CSV file in the `data/` folder
   - Or keep it in the project root (the script will find it)
   - The script looks for files matching the pattern `SHOP_*.csv`

### Running the Project

**Option 1: Run the complete pipeline**
```bash
python main.py
```

This will execute:
1. Data cleaning and feature engineering
2. Exploratory data analysis (generates all plots)
3. Model training and evaluation

**Option 2: Run individual modules**

```python
# Data cleaning only
python src/data_cleaning.py

# EDA only
python src/eda.py

# Modeling only
python src/modeling.py
```

**Option 3: Use Jupyter Notebook**
```bash
jupyter notebook notebooks/analysis.ipynb
```

## 📈 What the Project Does

### 1. Data Cleaning (`src/data_cleaning.py`)

- Loads raw CSV data
- Removes invalid rows and handles missing values
- Converts data types (dates, numeric values)
- Validates data quality (checks for negative prices, high < low, etc.)
- Creates technical indicators:
  - Daily returns
  - Moving averages (7, 30, 90 days)
  - Volatility (30-day rolling)
  - RSI (Relative Strength Index)
  - High-Low spread

### 2. Exploratory Data Analysis (`src/eda.py`)

Generates comprehensive visualizations and statistics:

- **Price Analysis**: Price trends over time, OHLC candlestick charts
- **Volume Analysis**: Trading volume patterns
- **Returns Analysis**: Distribution of daily returns, normality tests
- **Technical Indicators**: Moving averages, RSI, volatility trends
- **Correlation Analysis**: Feature correlation heatmaps
- **Statistical Summaries**: Descriptive statistics for all variables

All plots are saved in `results/eda/`

### 3. Modeling (`src/modeling.py`)

Trains and evaluates multiple machine learning models:

- **Linear Regression**: Baseline model with feature scaling
- **Random Forest**: Ensemble method with feature importance
- **Gradient Boosting**: Advanced ensemble method

**Features used for prediction:**
- Current OHLC prices and volume
- Technical indicators (RSI, moving averages, volatility)
- Lag features (past 5 days of prices, volumes, returns)

**Evaluation Metrics:**
- RMSE (Root Mean Squared Error)
- MAE (Mean Absolute Error)
- R² Score
- MAPE (Mean Absolute Percentage Error)

Model results and visualizations are saved in `results/modeling/`

## 📊 Key Results

After running the project, you'll find:

1. **Cleaned Dataset**: `data/cleaned_data.csv`
2. **EDA Visualizations**: `results/eda/*.png`
3. **Model Performance**: `results/modeling/model_results_summary.csv`
4. **Prediction Plots**: `results/modeling/*_predictions.png`
5. **Trained Models**: `models/*.pkl`

## 🛠️ Technologies Used

- **Python 3.8+**
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computing
- **Matplotlib & Seaborn**: Data visualization
- **Scikit-learn**: Machine learning models
- **Statsmodels**: Statistical analysis

## 📝 Code Structure

### Data Cleaning Module
- `load_data()`: Loads CSV file
- `clean_data()`: Cleans and validates data
- `create_features()`: Creates technical indicators
- `save_cleaned_data()`: Saves processed data

### EDA Module
- `basic_statistics()`: Generates statistical summaries
- `plot_price_over_time()`: Price trend visualization
- `plot_volume_over_time()`: Volume analysis
- `plot_returns_distribution()`: Returns distribution
- `plot_moving_averages()`: Technical indicator plots
- `generate_eda_report()`: Complete EDA pipeline

### Modeling Module
- `prepare_features_for_modeling()`: Feature engineering for ML
- `train_linear_regression()`: Linear regression model
- `train_random_forest()`: Random forest model
- `train_gradient_boosting()`: Gradient boosting model
- `evaluate_model()`: Model evaluation metrics
- `train_all_models()`: Complete modeling pipeline

## 🎯 Learning Objectives

This project demonstrates:

1. **Data Cleaning**: Handling real-world messy data
2. **EDA**: Comprehensive data exploration techniques
3. **Feature Engineering**: Creating meaningful features
4. **Time Series Analysis**: Working with temporal data
5. **Machine Learning**: Training and evaluating models
6. **Model Comparison**: Comparing multiple algorithms
7. **Project Organization**: Professional project structure

## 🔍 Understanding the Results

### Model Performance Interpretation

- **RMSE/MAE**: Lower is better (error in dollars)
- **R² Score**: Closer to 1.0 is better (explained variance)
- **MAPE**: Lower is better (percentage error)

### Feature Importance

Check `results/modeling/*_feature_importance.csv` to see which features are most important for predictions.

## 📚 Next Steps

To extend this project, you could:

1. Add more technical indicators (MACD, Bollinger Bands, etc.)
2. Try deep learning models (LSTM, GRU)
3. Implement time series cross-validation
4. Add sentiment analysis from news/social media
5. Create a web dashboard for visualization
6. Implement automated trading signals

## ⚠️ Important Notes

- **This is for educational purposes only**
- Stock price prediction is inherently difficult and uncertain
- Past performance does not guarantee future results
- Do not use this for actual trading decisions without proper risk management

## 🤝 Contributing

This is a learning project. Feel free to:
- Fork and modify
- Add new features
- Improve documentation
- Share your results

## 📄 License

This project is open source and available for educational purposes.

## 👨‍💻 Author

Created as a complete junior-level data science project demonstrating best practices in data analysis and machine learning.

---

**Happy Analyzing! 📊🚀**

