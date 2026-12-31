import sys
from unittest.mock import MagicMock
import numpy as np

# Mock streamlit
sys.modules['streamlit'] = MagicMock()

from utils_v2 import load_csx_data_from_excel, compute_gmv_numerical, compute_efficient_frontier_numerical, treat_outliers

tickers = ['ABC', 'CGSM', 'GTI', 'MJQE', 'PAS', 'PEPC', 'PPAP', 'PPSP', 'PWSA']

print("Loading data...")
prices = load_csx_data_from_excel(tickers)
if prices is None:
    print("Failed to load data")
    sys.exit(1)

# Prepare data for optimization
raw_returns = prices.pct_change().dropna()
clean_returns = treat_outliers(raw_returns)
mu = clean_returns.mean() * 252
Sigma = clean_returns.cov() * 252

print("-" * 30)
print("TEST 1: GMV Numerical (Short-Selling Allowed)")
w, ret, vol, success = compute_gmv_numerical(Sigma.values, mu.values, tickers, long_only=False)
print(f"Success: {success}")
print(f"Weights Sum: {w.sum():.6f}")
print(f"Return: {ret:.4f}, Volatility: {vol:.4f}")
if abs(w.sum() - 1.0) > 1e-4:
    print("FAILED: Weights do not sum to 1")
else:
    print("PASSED")

print("-" * 30)
print("TEST 2: GMV Numerical (Long-Only)")
w_lo, ret_lo, vol_lo, success_lo = compute_gmv_numerical(Sigma.values, mu.values, tickers, long_only=True)
print(f"Success: {success_lo}")
print(f"Weights Sum: {w_lo.sum():.6f}")
print(f"Min Weight: {w_lo.min():.6f}")
print(f"Return: {ret_lo:.4f}, Volatility: {vol_lo:.4f}")

if abs(w_lo.sum() - 1.0) > 1e-4:
    print("FAILED: Weights do not sum to 1")
elif w_lo.min() < -1e-4:
    print("FAILED: Negative weights found in long-only")
else:
    print("PASSED")

print("-" * 30)
print("TEST 3: Efficient Frontier (Short-Selling Allowed)")
frontier = compute_efficient_frontier_numerical(mu.values, Sigma.values, tickers, n_points=5, long_only=False)
print(f"Generated {len(frontier)} points")
if len(frontier) > 0:
    print(f"First point weights sum: {frontier[0]['weights'].sum():.6f}")
    print("PASSED")
else:
    print("FAILED: No points generated")

print("-" * 30)
print("TEST 4: Efficient Frontier (Long-Only)")
frontier_lo = compute_efficient_frontier_numerical(mu.values, Sigma.values, tickers, n_points=5, long_only=True)
print(f"Generated {len(frontier_lo)} points")
if len(frontier_lo) > 0:
    print(f"First point weights sum: {frontier_lo[0]['weights'].sum():.6f}")
    print("PASSED")
else:
    print("FAILED: No points generated")
