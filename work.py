import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

st.set_page_config(page_title="Monte Carlo Portfolio Simulator", layout="wide")

st.title("📊 Monte Carlo Portfolio Simulation Dashboard")

# ============================
# SESSION STATE (PERSIST RESULTS)
# ============================
if "results" not in st.session_state:
    st.session_state.results = None

# ============================
# USER INPUTS
# ============================
st.sidebar.header("⚙️ Simulation Settings")

initial_investment = st.sidebar.number_input("Initial Investment ($)", value=10000)

#num_assets = st.sidebar.slider("Number of Assets", 1, 5, 2)
num_assets = st.sidebar.number_input("Number of Assets", value=2)

simulations = st.sidebar.slider("Number of Simulations", 1000, 20000, 5000)
time_horizon = st.sidebar.slider("Years", 1, 10, 1)

st.sidebar.subheader("📈 Asset Parameters")

weights = []
returns = []
vols = []

for i in range(num_assets):
    st.sidebar.markdown(f"**Asset {i+1}**")

    w = st.sidebar.slider(f"Weight Asset {i+1}", 0.0, 1.0, 1.0/num_assets, key=f"w{i}")
    r = st.sidebar.slider(f"Return Asset {i+1}", -0.1, 0.2, 0.08, key=f"r{i}")
    v = st.sidebar.slider(f"Volatility Asset {i+1}", 0.01, 0.5, 0.2, key=f"v{i}")

    weights.append(w)
    returns.append(r)
    vols.append(v)

# Normalize weights
weights = np.array(weights)
weights = weights / weights.sum()

# ============================
# FAST MONTE CARLO (VECTORIZED)
# ============================
def monte_carlo_portfolio():
    days = 252 * time_horizon

    # Generate all random returns at once
    daily_returns = np.random.normal(
        np.array(returns) / 252,
        np.array(vols) / np.sqrt(252),
        (simulations, days, len(weights))
    )

    # Portfolio returns
    portfolio_returns = np.dot(daily_returns, weights)

    # Growth over time
    portfolio_growth = np.cumprod(1 + portfolio_returns, axis=1)

    # Final values
    final_values = initial_investment * portfolio_growth[:, -1]

    return final_values, portfolio_growth


# ============================
# RUN BUTTON
# ============================
if st.button("🚀 Run Simulation"):
    with st.spinner("Running simulation... ⏳"):
        results, paths = monte_carlo_portfolio()
        st.session_state.results = results
        st.session_state.paths = paths

# ============================
# DISPLAY RESULTS
# ============================
if st.session_state.results is not None:
    results = st.session_state.results
    paths = st.session_state.paths

    st.success("Simulation complete ✅")

    # ============================
    # METRICS
    # ============================
    mean = np.mean(results)
    std = np.std(results)
    var_95 = np.percentile(results, 5)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("💰 Mean Value", f"${mean:,.2f}")
    col2.metric("📉 Risk (Std Dev)", f"${std:,.2f}")
    col3.metric("⚠️ VaR (5%)", f"${var_95:,.2f}")
    col4.metric("📊 Best Case", f"${np.max(results):,.2f}")

    # ============================
    # HISTOGRAM
    # ============================
    st.subheader("📊 Distribution of Portfolio Outcomes")

    fig = plt.figure()
    plt.hist(results, bins=50)
    plt.xlabel("Final Portfolio Value")
    plt.ylabel("Frequency")

    st.pyplot(fig)

    # ============================
    # SAMPLE PATHS
    # ============================
    st.subheader("📈 Sample Portfolio Growth Paths")

    fig2 = plt.figure()

    for i in range(min(20, len(paths))):
        plt.plot(paths[i], alpha=0.6)

    plt.xlabel("Days")
    plt.ylabel("Portfolio Value")

    st.pyplot(fig2)

    # ============================
    # SUMMARY TABLE
    # ============================
    st.subheader("📋 Summary Table")

    df = pd.DataFrame({
        "Metric": ["Mean", "Std Dev", "VaR (5%)", "Min", "Max"],
        "Value": [mean, std, var_95, np.min(results), np.max(results)]
    })

    st.dataframe(df)

    # ============================
    # DOWNLOAD RESULTS
    # ============================
    st.subheader("⬇️ Download Results")

    csv = pd.DataFrame(results, columns=["Final Portfolio Value"]).to_csv(index=False)

    st.download_button(
        label="Download CSV",
        data=csv,
        file_name="simulation_results.csv",
        mime="text/csv"
    )