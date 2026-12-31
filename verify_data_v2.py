import sys
from unittest.mock import MagicMock

# Mock streamlit before importing utils_v2
sys.modules['streamlit'] = MagicMock()

from utils_v2 import load_csx_data_from_excel
import pandas as pd

tickers = ['ABC', 'CGSM', 'GTI', 'MJQE', 'PAS', 'PEPC', 'PPAP', 'PPSP', 'PWSA']

print("Verifying data loading with corrected path...")
try:
    prices = load_csx_data_from_excel(tickers)
    
    if prices is not None:
        print("Successfully loaded prices!")
        print(f"Shape: {prices.shape}")
        print(f"Columns: {prices.columns.tolist()}")
        print("-" * 20)
        print("Sample data (first 5 rows):")
        print(prices.head())
        
        # Check for NaNs
        if prices.isna().any().any():
             print("WARNING: Data contains NaNs after loading (and supposed ffill/dropna).")
        else:
             print("Data is clean (no NaNs).")
             
    else:
        print("FAILED: load_csx_data_from_excel returned None.")

except Exception as e:
    print(f"ERROR: Exception during loading: {e}")
