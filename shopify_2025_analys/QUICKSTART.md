# Quick Start Guide

Get up and running with the Shopify Stock Analysis project in 5 minutes!

## Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

## Step 2: Verify Data File

Make sure your CSV file is in one of these locations:
- `data/SHOP_2000-05-20_2025-11-17.csv` (preferred)
- `SHOP_2000-05-20_2025-11-17.csv` (project root)

## Step 3: Run the Complete Pipeline

```bash
python main.py
```

That's it! The script will:
1. ✅ Clean your data
2. ✅ Generate EDA visualizations
3. ✅ Train machine learning models
4. ✅ Save all results

## Step 4: View Results

After running, check these folders:

- **Cleaned Data**: `data/cleaned_data.csv`
- **EDA Plots**: `results/eda/*.png`
- **Model Results**: `results/modeling/*.png` and `results/modeling/model_results_summary.csv`
- **Trained Models**: `models/*.pkl`

## Alternative: Use Jupyter Notebook

For interactive analysis:

```bash
jupyter notebook notebooks/analysis.ipynb
```

## Troubleshooting

### Issue: ModuleNotFoundError
**Solution**: Make sure you're in the project root directory and have installed requirements.txt

### Issue: FileNotFoundError for CSV
**Solution**: Check that the CSV file exists in `data/` folder or project root

### Issue: Import errors
**Solution**: 
```bash
# Make sure you're using the correct Python environment
python --version  # Should be 3.8+

# Reinstall requirements
pip install -r requirements.txt --upgrade
```

## Next Steps

- Read the full [README.md](README.md) for detailed documentation
- Explore the code in `src/` folder
- Customize parameters in `config.py`
- Modify models in `src/modeling.py`

Happy analyzing! 🚀

