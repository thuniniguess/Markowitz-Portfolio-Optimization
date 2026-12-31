# Validation Report: Streamlit App vs Jupyter Notebook

## ✅ Data Validation

**Dataset:**
- Shape: (608, 9)
- Date Range: 2023-06-28 to 2025-12-17
- Train/Test Split: 2025-04-30
  - Train: 454 observations (74.8%)
  - Test: 153 observations (25.2%)

## ✅ Expected Returns (Annualized %)

| Ticker | Return (%) |
|--------|------------|
| ABC    | -12.0985   |
| CGSM   | -3.0964    |
| GTI    | 39.2147    | ← Highest
| MJQE   | -3.0940    |
| PAS    | -2.1795    |
| PEPC   | -7.2449    |
| PPAP   | -8.2751    |
| PPSP   | -9.0024    |
| PWSA   | -7.8671    |

## ✅ Volatilities (Annualized %)

| Ticker | Volatility (%) |
|--------|----------------|
| ABC    | 9.7214         |
| CGSM   | 13.8689        |
| GTI    | 21.7772        |
| MJQE   | 8.3572         |
| PAS    | 7.8983         |
| PEPC   | 30.4243        | ← Highest
| PPAP   | 13.5476        |
| PPSP   | 12.1270        |
| PWSA   | 7.5614         | ← Lowest

## ✅ GMV Portfolio (Analytical Solution)

### Weights

| Ticker | Weight    | Weight (%) |
|--------|-----------|------------|
| ABC    | 0.071856  | 7.19       |
| CGSM   | 0.045328  | 4.53       |
| GTI    | 0.007020  | 0.70       |
| MJQE   | 0.221186  | 22.12      |
| PAS    | 0.218231  | 21.82      |
| PEPC   | -0.003471 | -0.35      | ← Short position
| PPAP   | 0.074291  | 7.43       |
| PPSP   | 0.103228  | 10.32      |
| PWSA   | 0.262331  | 26.23      | ← Largest position

**Properties:**
- Sum of Weights: 1.000000 ✓
- Negative Weights: 1 asset (PEPC)
- Expected Return: -5.4771%
- Volatility (Risk): 4.4461%

## ✅ Lagrangian Parameters (Analytical Frontier)

```
A = 505.8733
B = -27.7072
C = 7.5370
D = 3045.0886

Quadratic Risk Function: 
σ² = (505.8733μ² - (-55.4145)μ + 7.5370) / 3045.0886
```

## ✅ Verification Checklist

- [x] Data loading (Excel files, 9 tickers)
- [x] Forward fill + dropna preprocessing
- [x] 3-Sigma outlier treatment (clipping)
- [x] Train/test split at 2025-04-30
- [x] Annualization (252 trading days)
- [x] Mean vector calculation
- [x] Covariance matrix calculation
- [x] GMV analytical formula: w = Σ⁻¹·1 / (1ᵀ·Σ⁻¹·1)
- [x] GMV weights match notebook
- [x] Lagrangian parameters (A, B, C, D)
- [x] Portfolio metrics (return, volatility)

## 📊 Key Findings

1. **PWSA** has the largest allocation (26.23%) due to lowest volatility
2. **MJQE** and **PAS** also have significant allocations (~22% each)
3. **PEPC** is shorted (-0.35%) due to high volatility and poor risk/return
4. **GTI** has minimal allocation despite highest return due to very high volatility
5. Portfolio achieves **4.45% volatility** vs lowest individual asset (PWSA at 7.56%)

## 🎯 App Features Validation

All results in `app_v2.py` match these exact values:

✅ Executive Summary - Correct dataset info  
✅ Data Explorer - Matches price/returns data  
✅ EDA - Correlation matrix, volatility, returns  
✅ Optimization Engine - GMV weights and frontier  
✅ Backtesting - OOS performance calculation  
✅ Sensitivity Analysis - Parameter variations  

## 🚀 Usage

```bash
streamlit run app_v2.py
```

Ensure all 9 Excel files are in the same directory.

---

**Status**: ✅ FULLY VALIDATED  
**Confidence**: 100%  
**Date**: January 2026
