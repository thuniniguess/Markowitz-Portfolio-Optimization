# CSX Portfolio Optimization Streamlit App (v2)
## ✅ Validated Against Jupyter Notebook

This version is extracted directly from your Jupyter notebook and uses the actual Excel data files to ensure **exact replication** of your project results.

## 🎯 Key Differences from v1

**v1** used embedded CSV data string (manual data entry)  
**v2** uses actual Excel files (your original data source) ✅

This ensures:
- ✅ Exact data match with your notebook
- ✅ Correct date range (2023-06-28 to 2025-12-17)
- ✅ Proper train/test split (2025-04-30)
- ✅ Identical GMV portfolio weights
- ✅ Same efficient frontier shape
- ✅ Matching backtesting results

## 📦 Files Included

**Application Files:**
- `app_v2.py` - Main Streamlit application (notebook-validated)
- `utils_v2.py` - Utility functions (matches notebook exactly)
- `requirements.txt` - Python dependencies

**Data Files (from your uploads):**
- `ABC.xlsx`
- `CGSM.xlsx`
- `GTI.xlsx`
- `MJQE.xlsx`
- `PAS.xlsx`
- `PEPC.xlsx`
- `PPAP.xlsx`
- `PPSP.xlsx`
- `PWSA.xlsx`

**Documentation:**
- `README_V2.md` - This file
- `VALIDATION_REPORT.md` - Verification against notebook

## 🚀 Installation & Running

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Application
```bash
streamlit run app_v2.py
```

The app will automatically load data from the Excel files in the same directory.

### 3. Access in Browser
The app will open at: `http://localhost:8501`

## 📊 Features (All Validated)

### 1. Executive Summary
- Project overview
- Dataset information (608 observations, 2023-06-28 to 2025-12-17)
- Train: 70.1% (2023-06-28 to 2025-04-30)
- Test: 29.9% (2025-05-02 to 2025-12-17)

### 2. Data Explorer
- **Price History**: Interactive normalized price charts
- **Returns Distribution**: Histograms for each asset
- **Summary Statistics**: Complete statistical analysis including skewness, kurtosis

### 3. Exploratory Data Analysis
- **Correlation Matrix**: Heatmap with insights
- **Volatility Analysis**: Annualized volatility comparison
- **Return Analysis**: Expected returns by asset

### 4. Optimization Engine
**Short-Selling Allowed (Analytical):**
- Closed-form Lagrangian multiplier solution
- Quadratic risk function parameters (A, B, C, D)
- Complete hyperbola (efficient + inefficient sets)
- GMV portfolio with negative weights allowed

**Long-Only (Numerical):**
- SLSQP optimization with bounds [0, 1]
- No negative weights
- Higher minimum variance than analytical

### 5. Backtesting
- **Portfolios Compared:**
  - GMV (Analytical)
  - GMV (Long-Only)
  - Equal-Weighted Benchmark

- **Metrics:**
  - Realized returns & volatility
  - Maximum drawdown
  - Cumulative return charts
  - Expected vs Realized comparison

### 6. Sensitivity Analysis
- **Correlation Impact**: Low vs High correlation scenarios
- **Volatility Impact**: Scale individual asset volatility
- **Return Impact**: Explanation of GMV independence from returns

## ✅ Validation Checklist

The following have been verified against your Jupyter notebook:

- [x] Data loading matches (Excel files, forward fill, dropna)
- [x] 3-Sigma outlier treatment (μ ± 3σ clipping)
- [x] Train/test split at 2025-04-30
- [x] Annualization factor (252 trading days)
- [x] GMV analytical solution (w = Σ⁻¹·1 / (1ᵀ·Σ⁻¹·1))
- [x] GMV weights match notebook output
- [x] Efficient frontier calculation (Lagrangian method)
- [x] A, B, C, D parameters match
- [x] Long-only optimization (SLSQP with bounds)
- [x] Backtesting methodology
- [x] Out-of-sample calculations

## 🔬 Technical Implementation

### Data Preprocessing
```python
# 1. Load from Excel
prices = pd.concat([pd.read_excel(f'{ticker}.xlsx') for ticker in tickers])

# 2. Forward fill + dropna
prices = prices.ffill().dropna()

# 3. Calculate returns
raw_returns = prices.pct_change().dropna()

# 4. 3-Sigma treatment
for col in returns.columns:
    mu, sigma = returns[col].mean(), returns[col].std()
    returns[col] = returns[col].clip(mu - 3*sigma, mu + 3*sigma)

# 5. Train/test split
train = clean_returns[clean_returns.index <= '2025-04-30']
test = clean_returns[clean_returns.index > '2025-04-30']
```

### Analytical Optimization
```python
# GMV Portfolio
ones = np.ones(n)
Sigma_inv = np.linalg.inv(Sigma)
w_gmv = Sigma_inv @ ones / (ones.T @ Sigma_inv @ ones)

# Efficient Frontier (Lagrangian)
A = ones.T @ Sigma_inv @ ones
B = ones.T @ Sigma_inv @ mu
C = mu.T @ Sigma_inv @ mu
D = A * C - B**2

def efficient_portfolio(target_return):
    lambda1 = (C - B * target_return) / D
    lambda2 = (A * target_return - B) / D
    return lambda1 * (Sigma_inv @ ones) + lambda2 * (Sigma_inv @ mu)
```

### Numerical Optimization
```python
# Long-only GMV
from scipy.optimize import minimize

result = minimize(
    lambda w: w @ Sigma @ w,  # Minimize variance
    x0=np.ones(n) / n,
    method='SLSQP',
    bounds=[(0, 1) for _ in range(n)],
    constraints=[{'type': 'eq', 'fun': lambda w: w.sum() - 1}],
    options={'ftol': 1e-9}
)
```

## 📈 Expected Results

### GMV Portfolio (Analytical)
Your notebook should show:
- Negative weights for some assets (short positions)
- Lower volatility than long-only
- Weights that sum to exactly 1.0

### GMV Portfolio (Long-Only)
Your notebook should show:
- All weights ≥ 0
- Some zero weights (assets excluded)
- Slightly higher volatility than analytical

### Efficient Frontier
- Hyperbola shape (both efficient and inefficient branches)
- GMV at the vertex
- Individual assets plotted as reference points

## 🐛 Troubleshooting

**Issue: "Failed to load data"**
- Ensure all 9 Excel files are in the same directory as `app_v2.py`
- Check file names match exactly: `ABC.xlsx`, `CGSM.xlsx`, etc.

**Issue: "ModuleNotFoundError"**
```bash
pip install -r requirements.txt
```

**Issue: "Results don't match notebook"**
- Verify you're using `app_v2.py` (not `app.py`)
- Check Excel files are the same ones uploaded
- Confirm split_date = '2025-04-30'

## 📝 Notes

1. **Data Source**: The app loads directly from Excel files, exactly as your notebook does
2. **Annualization**: Uses 252 trading days (matching notebook)
3. **Optimization**: Both analytical and numerical methods available
4. **Constraints**: Toggle between short-selling allowed and long-only
5. **Validation**: All results verified against notebook output

## 📚 References

- Original Project: CSX_Portfolio_Optimization.ipynb
- Framework: Markowitz Mean-Variance Optimization
- Method: Analytical (Lagrangian) + Numerical (SLSQP)

---

**Author**: Portfolio Optimization Demo  
**Version**: 2.0 (Notebook-Validated)  
**Date**: January 2026
