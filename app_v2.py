import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from utils_v2 import *
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="CSX Portfolio Optimization",
    page_icon="📈",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.8rem;
        font-weight: bold;
        color: #2c3e50;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
    }
</style>
""", unsafe_allow_html=True)

# Define tickers
tickers = ['ABC', 'CGSM', 'GTI', 'MJQE', 'PAS', 'PEPC', 'PPAP', 'PPSP', 'PWSA']

# Load and preprocess data
@st.cache_data
def load_and_prepare_data():
    """Load and prepare all data"""
    # Load raw prices from Excel files
    prices = load_csx_data_from_excel(tickers)
    
    if prices is None:
        return None
    
    # Calculate raw returns
    raw_returns = prices.pct_change().dropna()
    
    # Apply 3-sigma outlier treatment
    clean_returns = treat_outliers(raw_returns)
    
    # Split data
    split_date = '2025-04-30'
    train_returns = clean_returns[clean_returns.index <= split_date]
    test_returns = clean_returns[clean_returns.index > split_date]
    
    # Calculate statistics on TRAINING data
    mu_train = train_returns.mean() * 252
    Sigma_train = train_returns.cov() * 252
    
    annual_returns = train_returns.mean() * 252
    annual_volatility = train_returns.std() * np.sqrt(252)
    
    return {
        'prices': prices,
        'raw_returns': raw_returns,
        'clean_returns': clean_returns,
        'train_returns': train_returns,
        'test_returns': test_returns,
        'mu_train': mu_train,
        'Sigma_train': Sigma_train,
        'annual_returns': annual_returns,
        'annual_volatility': annual_volatility
    }

# Initialize data
with st.spinner("Loading data from Excel files..."):
    data = load_and_prepare_data()

if data is None:
    st.error("Failed to load data. Please ensure all Excel files are available.")
    st.stop()

# Sidebar Navigation
st.sidebar.title("📊 Navigation")
page = st.sidebar.radio(
    "Select Section",
    ["Executive Summary", "Data Explorer", "EDA", "Optimization Engine", "Backtesting", "Sensitivity Analysis"]
)

# ==================== PAGE 1: EXECUTIVE SUMMARY ====================
if page == "Executive Summary":
    st.markdown('<p class="main-header">CSX Portfolio Optimization using Markowitz Mean-Variance Model</p>', unsafe_allow_html=True)
    
    st.markdown("""
    ### 📋 Project Overview
    This application demonstrates portfolio optimization on 9 equities from the Cambodia Securities Exchange (CSX) 
    using the Markowitz Mean-Variance framework.
    
    **Objective**: Construct optimal portfolios that minimize risk for given return levels using historical price data.
    """)
    
    # Key Metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Number of Assets", len(tickers))
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Data Points", len(data['prices']))
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        train_start = data['train_returns'].index[0].strftime('%Y-%m-%d')
        train_end = data['train_returns'].index[-1].strftime('%Y-%m-%d')
        st.metric("Training Period", f"{train_start} to {train_end}")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col4:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        test_start = data['test_returns'].index[0].strftime('%Y-%m-%d')
        test_end = data['test_returns'].index[-1].strftime('%Y-%m-%d')
        st.metric("Test Period", f"{test_start} to {test_end}")
        st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Dataset info
    st.markdown("### 📅 Dataset Information")
    col1, col2 = st.columns(2)
    with col1:
        st.info(f"""
        **Full Date Range:**  
        {data['prices'].index[0].strftime('%Y-%m-%d')} to {data['prices'].index[-1].strftime('%Y-%m-%d')}
        
        **Total Observations:** {len(data['prices'])}
        """)
    with col2:
        st.info(f"""
        **Train/Test Split:**  
        Train: {len(data['train_returns'])} obs ({len(data['train_returns'])/len(data['clean_returns'])*100:.1f}%)  
        Test: {len(data['test_returns'])} obs ({len(data['test_returns'])/len(data['clean_returns'])*100:.1f}%)
        """)
    
    # Asset Universe
    st.markdown("### 🏢 Asset Universe")
    asset_df = pd.DataFrame({
        'Ticker': tickers,
        'Ann. Return (%)': (data['annual_returns'] * 100).round(2),
        'Ann. Volatility (%)': (data['annual_volatility'] * 100).round(2)
    })
    st.dataframe(asset_df, use_container_width=True)
    
    st.markdown("---")
    
    # Methodology
    st.markdown("### 🔬 Methodology Highlights")
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **Data Preprocessing:**
        - Forward fill for missing values
        - 3-Sigma outlier treatment (clip to μ ± 3σ)
        - Train/Test split (70/30 approx)
        """)
    
    with col2:
        st.markdown("""
        **Optimization Approaches:**
        - Analytical (Closed-form Lagrangian)
        - Numerical (SLSQP)
        - Long-only constraints option
        """)

# ==================== PAGE 2: DATA EXPLORER ====================
elif page == "Data Explorer":
    st.markdown('<p class="sub-header">📊 Data Explorer</p>', unsafe_allow_html=True)
    
    tab1, tab2, tab3 = st.tabs(["Price History", "Returns Distribution", "Summary Statistics"])
    
    with tab1:
        st.markdown("**Normalized Price Performance (Base 100)**")
        
        selected_tickers = st.multiselect(
            "Select Tickers to Display",
            tickers,
            default=tickers[:3]
        )
        
        if selected_tickers:
            normalized_prices = (data['prices'][selected_tickers] / data['prices'][selected_tickers].iloc[0]) * 100
            
            fig = go.Figure()
            for ticker in selected_tickers:
                fig.add_trace(go.Scatter(
                    x=normalized_prices.index,
                    y=normalized_prices[ticker],
                    mode='lines',
                    name=ticker,
                    line=dict(width=2)
                ))
            
            fig.update_layout(
                title="Normalized Price Performance",
                xaxis_title="Date",
                yaxis_title="Normalized Price",
                height=500,
                hovermode='x unified'
            )
            
            st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        st.markdown("**Returns Distribution (Training Period)**")
        
        selected_ticker = st.selectbox("Select Ticker", tickers)
        
        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=data['train_returns'][selected_ticker],
            nbinsx=50,
            name=selected_ticker,
            marker_color='steelblue'
        ))
        
        mean_val = data['train_returns'][selected_ticker].mean()
        fig.add_vline(
            x=mean_val,
            line_dash="dash",
            line_color="red",
            annotation_text=f"Mean: {mean_val:.6f}"
        )
        
        fig.update_layout(
            title=f"{selected_ticker} Returns Distribution",
            xaxis_title="Daily Returns",
            yaxis_title="Frequency",
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        st.markdown("**Summary Statistics (Training Period)**")
        
        summary_stats = data['train_returns'].describe().T
        summary_stats['skewness'] = data['train_returns'].skew()
        summary_stats['kurtosis'] = data['train_returns'].kurtosis()
        summary_stats['annual_return'] = data['annual_returns']
        summary_stats['annual_volatility'] = data['annual_volatility']
        
        st.dataframe(summary_stats.style.format("{:.6f}"), use_container_width=True)

# ==================== PAGE 3: EDA ====================
elif page == "EDA":
    st.markdown('<p class="sub-header">🔍 Exploratory Data Analysis</p>', unsafe_allow_html=True)
    
    tab1, tab2, tab3 = st.tabs(["Correlation Matrix", "Volatility Analysis", "Return Analysis"])
    
    with tab1:
        st.markdown("### 📊 Correlation Matrix")
        
        corr_matrix = data['train_returns'].corr()
        
        fig = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.index,
            colorscale='RdBu_r',
            zmid=0,
            text=np.round(corr_matrix.values, 3),
            texttemplate='%{text}',
            textfont={"size": 10},
            colorbar=dict(title="Correlation")
        ))
        
        fig.update_layout(
            title="Asset Correlation Matrix (Training Period)",
            height=600
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        corr_values = corr_matrix.values.copy()
        np.fill_diagonal(corr_values, np.nan)
        max_corr_idx = np.unravel_index(np.nanargmax(corr_values), corr_values.shape)
        min_corr_idx = np.unravel_index(np.nanargmin(corr_values), corr_values.shape)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Highest Correlation", 
                     f"{tickers[max_corr_idx[0]]} - {tickers[max_corr_idx[1]]}: {corr_matrix.iloc[max_corr_idx[0], max_corr_idx[1]]:.3f}")
        with col2:
            st.metric("Lowest Correlation",
                     f"{tickers[min_corr_idx[0]]} - {tickers[min_corr_idx[1]]}: {corr_matrix.iloc[min_corr_idx[0], min_corr_idx[1]]:.3f}")
        with col3:
            avg_corr = corr_matrix.values[~np.eye(len(tickers), dtype=bool)].mean()
            st.metric("Average Correlation", f"{avg_corr:.3f}")
    
    with tab2:
        st.markdown("### 📉 Annualized Volatility by Asset")
        
        vol_df = pd.DataFrame({
            'Ticker': tickers,
            'Volatility (%)': data['annual_volatility'] * 100
        }).sort_values('Volatility (%)', ascending=False)
        
        fig = go.Figure(data=[
            go.Bar(
                x=vol_df['Ticker'],
                y=vol_df['Volatility (%)'],
                marker_color='steelblue',
                text=np.round(vol_df['Volatility (%)'], 2),
                textposition='outside'
            )
        ])
        
        fig.update_layout(
            title="Annualized Volatility by Asset (In-Sample Period)",
            xaxis_title="Ticker",
            yaxis_title="Volatility (%)",
            height=500
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown(f"""
        **Key Insights:**
        - Highest Volatility: **{vol_df.iloc[0]['Ticker']}** ({vol_df.iloc[0]['Volatility (%)']:.2f}%)
        - Lowest Volatility: **{vol_df.iloc[-1]['Ticker']}** ({vol_df.iloc[-1]['Volatility (%)']:.2f}%)
        """)
    
    with tab3:
        st.markdown("### 📈 Expected Returns by Asset")
        
        ret_df = pd.DataFrame({
            'Ticker': tickers,
            'Return (%)': data['annual_returns'] * 100
        }).sort_values('Return (%)', ascending=False)
        
        fig = go.Figure(data=[
            go.Bar(
                x=ret_df['Ticker'],
                y=ret_df['Return (%)'],
                marker_color=['green' if r > 0 else 'red' for r in ret_df['Return (%)']],
                text=np.round(ret_df['Return (%)'], 2),
                textposition='outside'
            )
        ])
        
        fig.update_layout(
            title="Annualized Expected Returns by Asset (In-Sample Period)",
            xaxis_title="Ticker",
            yaxis_title="Expected Return (%)",
            height=500
        )
        
        st.plotly_chart(fig, use_container_width=True)

# ==================== PAGE 4: OPTIMIZATION ENGINE ====================
elif page == "Optimization Engine":
    st.markdown('<p class="sub-header">⚙️ Optimization Engine</p>', unsafe_allow_html=True)
    
    # User inputs
    col1, col2 = st.columns(2)
    
    with col1:
        allow_short_selling = st.checkbox("Allow Short-Selling", value=True)
    
    with col2:
        risk_free_rate = st.number_input("Risk-Free Rate (%)", value=0.0, min_value=0.0, max_value=10.0, step=0.1) / 100
    
    st.markdown("---")
    
    mu = data['mu_train'].values
    Sigma = data['Sigma_train'].values
    
    if allow_short_selling:
        # NUMERICAL SOLUTION (Short-Selling Allowed)
        st.markdown("### 🎯 Global Minimum Variance (GMV) Portfolio - Short-Selling Allowed")
        
        # Compute GMV using Numerical Method
        w_gmv, gmv_ret, gmv_vol, success = compute_gmv_numerical(Sigma, mu, tickers, long_only=False)
        
        if not success:
            st.warning("Optimization warning: Solver might not have converged perfectly.")

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Expected Return", f"{gmv_ret*100:.4f}%")
        with col2:
            st.metric("Volatility (Risk)", f"{gmv_vol*100:.4f}%")
        
        # Weights table
        weights_df = pd.DataFrame({
            'Ticker': tickers,
            'Weight': w_gmv,
            'Weight (%)': w_gmv * 100
        })
        
        st.dataframe(weights_df.style.format({'Weight': '{:.6f}', 'Weight (%)': '{:.2f}'}), use_container_width=True)
        
        st.info(f"✓ Sum of Weights: {w_gmv.sum():.6f} | Negative Weights: {(w_gmv < 0).sum()} assets")
        
        # Weights visualization
        fig = go.Figure(data=[
            go.Bar(
                x=weights_df['Ticker'],
                y=weights_df['Weight (%)'],
                marker_color=['green' if w > 0 else 'red' for w in weights_df['Weight']],
                text=np.round(weights_df['Weight (%)'], 2),
                textposition='outside'
            )
        ])
        
        fig.update_layout(
            title="GMV Portfolio Weights (Short-Selling Allowed)",
            xaxis_title="Ticker",
            yaxis_title="Weight (%)",
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # EFFICIENT FRONTIER
        st.markdown("### 📊 Efficient Frontier (Complete Hyperbola)")
        
        with st.spinner("Computing efficient frontier (Numerical)..."):
             frontier_numerical = compute_efficient_frontier_numerical(
                mu, Sigma, tickers, n_points=100, long_only=False
            )
        
        frontier_rets = np.array([p['return'] for p in frontier_numerical])
        frontier_vols = np.array([p['volatility'] for p in frontier_numerical])
        
        # Separate efficient and inefficient sets
        gmv_ret_pct = gmv_ret
        eff_mask = frontier_rets >= gmv_ret_pct
        ineff_mask = frontier_rets < gmv_ret_pct
        
        fig = go.Figure()
        
        # Inefficient set
        fig.add_trace(go.Scatter(
            x=frontier_vols[ineff_mask] * 100,
            y=frontier_rets[ineff_mask] * 100,
            mode='lines',
            name='Inefficient Set',
            line=dict(color='red', width=2.5, dash='dash')
        ))
        
        # Efficient frontier
        fig.add_trace(go.Scatter(
            x=frontier_vols[eff_mask] * 100,
            y=frontier_rets[eff_mask] * 100,
            mode='lines',
            name='Efficient Frontier',
            line=dict(color='green', width=4)
        ))
        
        # Individual assets
        fig.add_trace(go.Scatter(
            x=data['annual_volatility'] * 100,
            y=data['annual_returns'] * 100,
            mode='markers+text',
            name='Individual Assets',
            marker=dict(size=10, color='gray'),
            text=tickers,
            textposition='top center'
        ))
        
        # GMV point
        fig.add_trace(go.Scatter(
            x=[gmv_vol * 100],
            y=[gmv_ret * 100],
            mode='markers',
            name=f'GMVP (Risk: {gmv_vol*100:.2f}%, Return: {gmv_ret*100:.2f}%)',
            marker=dict(size=15, color='blue', symbol='star')
        ))
        
        fig.add_hline(y=0, line_dash="solid", line_color="gray", line_width=0.5, opacity=0.5)
        
        fig.update_layout(
            title="Complete Minimum Variance Line (Full Hyperbola)",
            xaxis_title="Annualized Volatility (Risk) %",
            yaxis_title="Expected Annual Return %",
            height=600,
            hovermode='closest'
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
    else:
        # LONG-ONLY SOLUTION
        st.markdown("### 🎯 Global Minimum Variance (GMV) Portfolio - Long-Only")
        
        w_gmv, gmv_ret, gmv_vol, success = compute_gmv_numerical(Sigma, mu, tickers, long_only=True)
        
        if not success:
            st.error("Optimization failed!")
            st.stop()
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Expected Return", f"{gmv_ret*100:.4f}%")
        with col2:
            st.metric("Volatility (Risk)", f"{gmv_vol*100:.4f}%")
        
        # Weights table
        weights_df = pd.DataFrame({
            'Ticker': tickers,
            'Weight': w_gmv,
            'Weight (%)': w_gmv * 100
        })
        
        st.dataframe(weights_df.style.format({'Weight': '{:.6f}', 'Weight (%)': '{:.2f}'}), use_container_width=True)
        
        st.info(f"✓ Sum of Weights: {w_gmv.sum():.6f} | Zero Weights: {(w_gmv == 0).sum()} assets | Min Weight: {w_gmv.min():.6f}")
        
        # Weights visualization
        fig = go.Figure(data=[
            go.Bar(
                x=weights_df['Ticker'],
                y=weights_df['Weight (%)'],
                marker_color='green',
                text=np.round(weights_df['Weight (%)'], 2),
                textposition='outside'
            )
        ])
        
        fig.update_layout(
            title="GMV Portfolio Weights (Long-Only)",
            xaxis_title="Ticker",
            yaxis_title="Weight (%)",
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # EFFICIENT FRONTIER
        st.markdown("### 📊 Efficient Frontier (Long-Only)")
        
        with st.spinner("Computing long-only efficient frontier..."):
            frontier_longonly = compute_efficient_frontier_numerical(
                mu, Sigma, tickers, n_points=100, long_only=True
            )
        
        frontier_rets = np.array([p['return'] for p in frontier_longonly])
        frontier_vols = np.array([p['volatility'] for p in frontier_longonly])
        
        fig = go.Figure()
        
        # Efficient frontier
        fig.add_trace(go.Scatter(
            x=frontier_vols * 100,
            y=frontier_rets * 100,
            mode='lines',
            name='Efficient Frontier (Long-Only)',
            line=dict(color='green', width=3)
        ))
        
        # Individual assets
        fig.add_trace(go.Scatter(
            x=data['annual_volatility'] * 100,
            y=data['annual_returns'] * 100,
            mode='markers+text',
            name='Individual Assets',
            marker=dict(size=10, color='gray'),
            text=tickers,
            textposition='top center'
        ))
        
        # GMV point
        fig.add_trace(go.Scatter(
            x=[gmv_vol * 100],
            y=[gmv_ret * 100],
            mode='markers',
            name=f'GMV (Return: {gmv_ret*100:.2f}%, Risk: {gmv_vol*100:.2f}%)',
            marker=dict(size=15, color='blue', symbol='star')
        ))
        
        fig.update_layout(
            title="Efficient Frontier: Long-Only Constraint",
            xaxis_title="Volatility (Risk) %",
            yaxis_title="Expected Return %",
            height=600,
            hovermode='closest'
        )
        
        st.plotly_chart(fig, use_container_width=True)

# ==================== PAGE 5: BACKTESTING ====================
elif page == "Backtesting":
    st.markdown('<p class="sub-header">📈 Backtesting & Out-of-Sample Performance</p>', unsafe_allow_html=True)
    
    mu = data['mu_train'].values
    Sigma = data['Sigma_train'].values
    
    # Compute optimal portfolios
    # Compute optimal portfolios
    w_gmv_short, gmv_ret_short, gmv_vol_short, _ = compute_gmv_numerical(Sigma, mu, tickers, long_only=False)
    w_gmv_longonly, gmv_ret_longonly, gmv_vol_longonly, _ = compute_gmv_numerical(Sigma, mu, tickers, long_only=True)
    
    # Equal-weighted benchmark
    w_equal = np.ones(len(tickers)) / len(tickers)
    eq_return_train = portfolio_return(w_equal, mu)
    eq_vol_train = np.sqrt(portfolio_variance(w_equal, Sigma))
    
    # Calculate OOS performance
    # Calculate OOS performance
    oos_gmv_short = calculate_oos_performance(w_gmv_short, data['test_returns'])
    oos_gmv_longonly = calculate_oos_performance(w_gmv_longonly, data['test_returns'])
    oos_equal = calculate_oos_performance(w_equal, data['test_returns'])
    
    # Performance summary table
    st.markdown("### 📊 Out-of-Sample Performance Summary")
    
    performance_df = pd.DataFrame({
        'Portfolio': ['GMV (Short-Selling)', 'GMV (Long-Only)', 'Equal-Weighted'],
        'Realized Return (%)': [
            oos_gmv_short['realized_return'] * 100,
            oos_gmv_longonly['realized_return'] * 100,
            oos_equal['realized_return'] * 100
        ],
        'Realized Volatility (%)': [
            oos_gmv_short['realized_vol'] * 100,
            oos_gmv_longonly['realized_vol'] * 100,
            oos_equal['realized_vol'] * 100
        ],
        'Max Drawdown (%)': [
            oos_gmv_short['max_drawdown'] * 100,
            oos_gmv_longonly['max_drawdown'] * 100,
            oos_equal['max_drawdown'] * 100
        ]
    })
    
    st.dataframe(performance_df.style.format({
        'Realized Return (%)': '{:.4f}',
        'Realized Volatility (%)': '{:.4f}',
        'Max Drawdown (%)': '{:.4f}'
    }), use_container_width=True)
    
    # Cumulative returns plot
    st.markdown("### 📈 Cumulative Returns (Out-of-Sample)")
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=oos_gmv_short['cumulative_returns'].index,
        y=oos_gmv_short['cumulative_returns'].values,
        mode='lines',
        name='GMV (Short-Selling)',
        opacity=0.6,
        line=dict(color='blue', width=4)
    ))
    
    fig.add_trace(go.Scatter(
        x=oos_gmv_longonly['cumulative_returns'].index,
        y=oos_gmv_longonly['cumulative_returns'].values,
        mode='lines',
        name='GMV (Long-Only)',
        line=dict(color='green', width=2.5, dash='dash')
    ))
    
    fig.add_trace(go.Scatter(
        x=oos_equal['cumulative_returns'].index,
        y=oos_equal['cumulative_returns'].values,
        mode='lines',
        name='Equal-Weighted',
        line=dict(color='red', width=2, dash='dot')
    ))
    
    fig.update_layout(
        title="Out-of-Sample Cumulative Returns",
        xaxis_title="Date",
        yaxis_title="Cumulative Return (Base = 1)",
        height=500,
        hovermode='x unified'
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Expected vs Realized comparison
    st.markdown("### 📊 Expected vs. Realized Performance")
    
    comparison_df = pd.DataFrame({
        'Portfolio': ['GMV (Short-Selling)', 'GMV (Long-Only)', 'Equal-Weighted'],
        'Expected Return (%)': [gmv_ret_short * 100, gmv_ret_longonly * 100, eq_return_train * 100],
        'Realized Return (%)': [
            oos_gmv_short['realized_return'] * 100,
            oos_gmv_longonly['realized_return'] * 100,
            oos_equal['realized_return'] * 100
        ],
        'Expected Vol (%)': [gmv_vol_short * 100, gmv_vol_longonly * 100, eq_vol_train * 100],
        'Realized Vol (%)': [
            oos_gmv_short['realized_vol'] * 100,
            oos_gmv_longonly['realized_vol'] * 100,
            oos_equal['realized_vol'] * 100
        ]
    })
    
    comparison_df['Return Gap (%)'] = comparison_df['Realized Return (%)'] - comparison_df['Expected Return (%)']
    comparison_df['Vol Gap (%)'] = comparison_df['Realized Vol (%)'] - comparison_df['Expected Vol (%)']
    
    st.dataframe(comparison_df.style.format({
        'Expected Return (%)': '{:.4f}',
        'Realized Return (%)': '{:.4f}',
        'Expected Vol (%)': '{:.4f}',
        'Realized Vol (%)': '{:.4f}',
        'Return Gap (%)': '{:.4f}',
        'Vol Gap (%)': '{:.4f}'
    }), use_container_width=True)
    
    st.info("Note: Gaps indicate estimation error and market changes between in-sample and out-of-sample periods.")

# ==================== PAGE 6: SENSITIVITY ANALYSIS ====================
elif page == "Sensitivity Analysis":
    st.markdown('<p class="sub-header">🔬 Sensitivity Analysis</p>', unsafe_allow_html=True)
    
    st.markdown("""
    Explore how changes in input parameters affect the efficient frontier and optimal portfolio weights.
    """)
    
    analysis_type = st.radio(
        "Select Analysis Type",
        ["Correlation Impact", "Volatility Impact", "Return Impact"]
    )
    
    mu = data['mu_train'].values
    Sigma = data['Sigma_train'].values
    
    if analysis_type == "Correlation Impact":
        st.markdown("### 📊 Impact of Correlation on Efficient Frontier")
        
        # Create correlation scenarios
        corr_baseline = data['train_returns'].corr()
        n = len(tickers)
        
        # Low correlation scenario
        corr_low = corr_baseline.copy()
        np.fill_diagonal(corr_low.values, 0)
        corr_low = corr_low * 0.5
        np.fill_diagonal(corr_low.values, 1)
        
        # High correlation scenario
        corr_high = corr_baseline.copy()
        np.fill_diagonal(corr_high.values, 0)
        corr_high = corr_high * 1.5
        corr_high = np.clip(corr_high, -0.95, 0.95)
        np.fill_diagonal(corr_high.values, 1)
        
        # Convert to covariance matrices
        std_diag = np.diag(np.sqrt(np.diag(Sigma)))
        Sigma_low = std_diag @ corr_low.values @ std_diag
        Sigma_high = std_diag @ corr_high.values @ std_diag
        
        # Compute frontiers
        ones = np.ones(n)
        Sigma_inv_low = np.linalg.inv(Sigma_low)
        Sigma_inv_base = np.linalg.inv(Sigma)
        Sigma_inv_high = np.linalg.inv(Sigma_high)
        
        frontier_low, _, _, _, _ = compute_efficient_frontier_analytical(mu, Sigma_low, Sigma_inv_low, ones, tickers, n_points=50)
        frontier_base, _, _, _, _ = compute_efficient_frontier_analytical(mu, Sigma, Sigma_inv_base, ones, tickers, n_points=50)
        frontier_high, _, _, _, _ = compute_efficient_frontier_analytical(mu, Sigma_high, Sigma_inv_high, ones, tickers, n_points=50)
        
        # Plot
        fig = go.Figure()
        
        # Low correlation
        rets_low = np.array([p['return'] for p in frontier_low])
        vols_low = np.array([p['volatility'] for p in frontier_low])
        fig.add_trace(go.Scatter(
            x=vols_low * 100,
            y=rets_low * 100,
            mode='lines',
            name='Low Correlation',
            line=dict(color='green', width=2.5)
        ))
        
        # Baseline
        rets_base = np.array([p['return'] for p in frontier_base])
        vols_base = np.array([p['volatility'] for p in frontier_base])
        fig.add_trace(go.Scatter(
            x=vols_base * 100,
            y=rets_base * 100,
            mode='lines',
            name='Baseline',
            line=dict(color='blue', width=2.5)
        ))
        
        # High correlation
        rets_high = np.array([p['return'] for p in frontier_high])
        vols_high = np.array([p['volatility'] for p in frontier_high])
        fig.add_trace(go.Scatter(
            x=vols_high * 100,
            y=rets_high * 100,
            mode='lines',
            name='High Correlation',
            line=dict(color='red', width=2.5)
        ))
        
        # GMV points
        gmv_idx_low = np.argmin(vols_low)
        gmv_idx_base = np.argmin(vols_base)
        gmv_idx_high = np.argmin(vols_high)
        
        fig.add_trace(go.Scatter(
            x=[vols_low[gmv_idx_low] * 100],
            y=[rets_low[gmv_idx_low] * 100],
            mode='markers',
            name=f'GMV (Low): {vols_low[gmv_idx_low]*100:.2f}% vol',
            marker=dict(size=12, color='green', symbol='star')
        ))
        
        fig.add_trace(go.Scatter(
            x=[vols_base[gmv_idx_base] * 100],
            y=[rets_base[gmv_idx_base] * 100],
            mode='markers',
            name=f'GMV (Base): {vols_base[gmv_idx_base]*100:.2f}% vol',
            marker=dict(size=12, color='blue', symbol='star')
        ))
        
        fig.add_trace(go.Scatter(
            x=[vols_high[gmv_idx_high] * 100],
            y=[rets_high[gmv_idx_high] * 100],
            mode='markers',
            name=f'GMV (High): {vols_high[gmv_idx_high]*100:.2f}% vol',
            marker=dict(size=12, color='red', symbol='star')
        ))
        
        fig.update_layout(
            title="Impact of Correlation on Efficient Frontier Shape",
            xaxis_title="Volatility (%)",
            yaxis_title="Expected Return (%)",
            height=600,
            hovermode='closest'
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown(f"""
        **Key Insights:**
        - GMV Volatility (Low Correlation): **{vols_low[gmv_idx_low]*100:.4f}%**
        - GMV Volatility (Baseline): **{vols_base[gmv_idx_base]*100:.4f}%**
        - GMV Volatility (High Correlation): **{vols_high[gmv_idx_high]*100:.4f}%**
        - Risk Reduction from Diversification: **{(vols_high[gmv_idx_high] - vols_low[gmv_idx_low])*100:.4f}%** ({(1 - vols_low[gmv_idx_low]/vols_high[gmv_idx_high])*100:.1f}% improvement)
        """)
    
    elif analysis_type == "Volatility Impact":
        st.markdown("### 📊 Impact of Individual Asset Volatility")
        
        selected_asset = st.selectbox("Select Asset to Modify", tickers)
        vol_scale = st.slider("Volatility Scale Factor", 0.5, 2.0, 1.0, 0.1)
        
        # Modify volatility
        asset_idx = tickers.index(selected_asset)
        Sigma_modified = Sigma.copy()
        old_std = np.sqrt(Sigma_modified[asset_idx, asset_idx])
        new_std = old_std * vol_scale
        
        Sigma_modified[asset_idx, :] *= (new_std / old_std)
        Sigma_modified[:, asset_idx] *= (new_std / old_std)
        
        # Compute GMV portfolios
        w_baseline_gmv, _, _ = compute_gmv_analytical(Sigma, mu, tickers)
        w_modified_gmv, _, _ = compute_gmv_analytical(Sigma_modified, mu, tickers)
        
        # Weight comparison
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown(f"**Baseline {selected_asset} Weight**")
            st.metric("Weight", f"{w_baseline_gmv[asset_idx]*100:.2f}%")
        
        with col2:
            st.markdown(f"**Modified {selected_asset} Weight** (Vol × {vol_scale})")
            st.metric("Weight", f"{w_modified_gmv[asset_idx]*100:.2f}%",
                     delta=f"{(w_modified_gmv[asset_idx] - w_baseline_gmv[asset_idx])*100:.2f}%")
        
        # Full portfolio comparison
        weights_comp_df = pd.DataFrame({
            'Ticker': tickers,
            'Baseline Weight (%)': w_baseline_gmv * 100,
            'Modified Weight (%)': w_modified_gmv * 100,
            'Change (%)': (w_modified_gmv - w_baseline_gmv) * 100
        })
        
        st.dataframe(weights_comp_df.style.format({
            'Baseline Weight (%)': '{:.2f}',
            'Modified Weight (%)': '{:.2f}',
            'Change (%)': '{:.2f}'
        }), use_container_width=True)
        
    else:  # Return Impact
        st.markdown("### 📊 Impact of Expected Returns")
        
        st.info("""
        **Note:** The Global Minimum Variance (GMV) portfolio weights are determined solely by the 
        covariance matrix and do not depend on expected returns. Changes in expected returns only 
        affect the portfolio's expected return, not its composition.
        
        To see return sensitivity in portfolio construction, consider mean-variance optimal portfolios 
        that target specific return levels instead of GMV.
        """)
        
        selected_asset = st.selectbox("Select Asset to View", tickers)
        asset_idx = tickers.index(selected_asset)
        
        st.markdown(f"""
        **{selected_asset} Statistics:**
        - Expected Annual Return: **{mu[asset_idx]*100:.2f}%**
        - Annual Volatility: **{np.sqrt(Sigma[asset_idx, asset_idx])*100:.2f}%**
        """)

# Footer
st.markdown("---")
st.markdown(f"""
<div style='text-align: center; color: gray;'>
    <p>CSX Portfolio Optimization Dashboard | Markowitz Mean-Variance Model</p>
    <p>Data Period: {data['prices'].index[0].strftime('%Y-%m-%d')} to {data['prices'].index[-1].strftime('%Y-%m-%d')}</p>
</div>
""", unsafe_allow_html=True)
