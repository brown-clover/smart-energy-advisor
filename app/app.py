import streamlit as st
from datetime import datetime
import pandas as pd
import numpy as np
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression

# ==================================================
# PAGE CONFIG
# ==================================================
st.set_page_config(page_title="Smart Energy Advisor", layout="wide")

query_page = st.query_params.get("page")

if "page" not in st.session_state:
    st.session_state.page = query_page if query_page else "main"




# ==================================================
# HELPER FUNCTIONS
# ==================================================
def preprocess(df):
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "kwh"])
    df["kwh"] = df["kwh"].clip(lower=0)
    df.set_index("date", inplace=True)
    return df.asfreq("D")

@st.cache_data(show_spinner=False)
def simple_forecast(series, steps):
    X = np.arange(len(series)).reshape(-1, 1)
    y = series.values
    model = LinearRegression()
    model.fit(X, y)
    future_X = np.arange(len(series), len(series) + steps).reshape(-1, 1)
    return model.predict(future_X)

@st.cache_data(show_spinner=False)
def advanced_forecast(series, steps):
    model = sm.tsa.SARIMAX(
        series,
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 7),
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    results = model.fit(disp=False)
    forecast = results.get_forecast(steps)
    return forecast.predicted_mean, forecast.conf_int()


# ==================================================
# ================= MAIN PAGE ======================
# ==================================================
if st.session_state.page == "main":

    # -------- TOP BUTTON --------
    if st.button("📊 Generate Dataset"):
        st.session_state.page = "generator"
        st.query_params["page"] = "generator"
        st.rerun()

    st.markdown("## Smart Energy Advisor")

    # ==================================================
    # SIDEBAR CONTROLS
    # ==================================================
    st.sidebar.title(" Controls")

    uploaded_file = st.sidebar.file_uploader(
        " Upload electricity data (CSV)",
        type=["csv"],
    key="uploaded_csv"
    )
    
    if uploaded_file:
        st.session_state["csv_loaded"] = True

    if uploaded_file is None:
        st.sidebar.info("Upload a CSV file to unlock forecasting features.")
        st.stop()



    st.sidebar.divider()

    # -------- FORECAST SETTINGS --------
    st.sidebar.subheader(" Forecast Settings")

    model_choice = st.sidebar.selectbox(
        "Forecasting method",
        ["Simple Trend", "Advanced Seasonal Model"]
    )

    forecast_days = st.sidebar.slider(
        "Forecast period (days)",
        7, 100, 50
    )

    st.sidebar.divider()

    # -------- COST & SCENARIOS --------
    st.sidebar.subheader(" Cost & Scenarios")

    price_per_kwh = st.sidebar.number_input(
        "Electricity price per kWh",
        min_value=0.0,
        value=0.0
    )

    reduction_pct = st.sidebar.slider(
        "What-if: Reduce usage (%)",
        0, 50, 0
    )

    st.sidebar.divider()

    # -------- APPLIANCES --------
    st.sidebar.subheader(" Appliances Used")

    if "appliances" not in st.session_state:
        st.session_state.appliances = {
            "Fridge": 1.5,
            "TV": 0.3,
            "Iron": 1.0,
            "Heater": 2.5,
            "Fan": 0.2,
            "Computer": 0.6,
        }

    new_power = st.sidebar.number_input(
        "Estimated daily usage (kWh)",
        min_value=0.0,
        value=0.5,
        step=0.1
    )

    new_name = st.sidebar.text_input("Add appliance name")

    if st.sidebar.button(" Add appliance"):
        if new_name.strip():
            st.session_state.appliances[new_name.strip()] = new_power

    st.sidebar.divider()

    selected_appliances = st.sidebar.multiselect(
        "Select appliances",
        list(st.session_state.appliances.keys())
    )

    st.sidebar.caption("Edit power or delete appliances")

    for app in list(st.session_state.appliances.keys()):
        col1, col2, col3 = st.sidebar.columns([3, 2, 1])
        col1.write(app)

        st.session_state.appliances[app] = col2.number_input(
            "kWh/day",
            min_value=0.0,
            value=st.session_state.appliances[app],
            step=0.1,
            key=f"power_{app}"
        )

        if col3.button("❌", key=f"del_{app}"):
            st.session_state.appliances.pop(app)
            if app in selected_appliances:
                selected_appliances.remove(app)
            st.rerun()

    # ==================================================
    # MAIN APP CONTENT
    # ==================================================
    st.title(" Smart Energy Advisor")
    st.caption(
        "Understand • Predict • Control your electricity usage in simple terms."
    )

    raw_df = pd.read_csv(uploaded_file)

    if not {"date", "kwh"}.issubset(raw_df.columns):
        st.error("CSV must contain columns: date and kwh")
        st.stop()

    df = preprocess(raw_df)

    # --------------------------------------------------
    # OVERVIEW METRICS
    # --------------------------------------------------
    avg_daily = df["kwh"].mean()
    monthly_equiv = avg_daily * 30

    col1, col2, col3 = st.columns(3)
    col1.metric(" Avg Daily Usage", f"{avg_daily:.2f} kWh")
    col2.metric(" Est. Monthly Usage", f"{monthly_equiv:.1f} kWh")
    col3.metric(" Highest Day", f"{df['kwh'].max():.2f} kWh")

    # --------------------------------------------------
    # GRAPH 1 — FULL DAILY HISTORY
    # --------------------------------------------------
    st.subheader(" Past Electricity Usage (Daily)")
    st.line_chart(df["kwh"])

    # --------------------------------------------------
    # GRAPH 2 — FORECAST WITH RANGE
    # --------------------------------------------------
    st.subheader(" Electricity Usage Forecast")

    future_dates = pd.date_range(
        df.index[-1] + pd.Timedelta(days=1),
        periods=forecast_days
    )

    if model_choice == "Simple Trend":
        forecast = simple_forecast(df["kwh"], forecast_days)
        forecast = forecast * (1 - reduction_pct / 100)

        forecast_df = pd.DataFrame(
            {"Forecast (kWh)": forecast},
            index=future_dates
        )

        avg_future = forecast.mean()
        low, high = forecast.min(), forecast.max()

    else:
        mean_fc, ci = advanced_forecast(df["kwh"], forecast_days)

        mean_fc = mean_fc * (1 - reduction_pct / 100)
        ci = ci * (1 - reduction_pct / 100)

        forecast_df = pd.DataFrame(
            {
                "Forecast (kWh)": mean_fc.values,
                "Lower range": ci.iloc[:, 0].values,
                "Upper range": ci.iloc[:, 1].values,
            },
            index=future_dates
        )

        avg_future = mean_fc.mean()
        low, high = ci.iloc[:, 0].mean(), ci.iloc[:, 1].mean()

    st.line_chart(forecast_df)

    # --------------------------------------------------
    # FORECAST SUMMARY
    # --------------------------------------------------
    st.subheader(" Forecast Summary (Easy View)")

    total_expected = avg_future * forecast_days

    summary_data = {
        "Forecast period (days)": forecast_days,
        "Average daily usage (kWh)": round(avg_future, 2),
        "Total expected usage (kWh)": round(total_expected, 2),
        "Best case (kWh/day)": round(low, 2),
        "Worst case (kWh/day)": round(high, 2),
    }

    st.table(
        pd.DataFrame.from_dict(summary_data, orient="index", columns=["Value"])
    )

    # --------------------------------------------------
    # COST ESTIMATION
    # --------------------------------------------------
    if price_per_kwh > 0:
        st.success(
            f" Estimated cost for next {forecast_days} days: "
            f"{total_expected * price_per_kwh:.2f}"
        )

    # --------------------------------------------------
    # APPLIANCE BREAKDOWN
    # --------------------------------------------------
    if selected_appliances:
        st.subheader(" Appliance Contribution (Estimated)")

        total_app_usage = sum(
            st.session_state.appliances[a] for a in selected_appliances
        )

        for app in selected_appliances:
            app_daily = st.session_state.appliances[app]
            app_total = app_daily * forecast_days

            st.markdown(
                f"- **{app}**: {app_daily:.2f} kWh/day "
                f"→ **{app_total:.2f} kWh** over {forecast_days} days"
            )

        st.caption(
            f" Total appliance-based estimate: {total_app_usage:.2f} kWh/day"
        )

    # --------------------------------------------------
    # ALERTS & INTERPRETATION
    # --------------------------------------------------
    st.subheader(" What This Forecast Means")

    if avg_future > avg_daily * 1.15:
        risk = "HIGH"
        st.error(" High risk of increased electricity bills.")
    elif avg_future > avg_daily * 1.05:
        risk = "MEDIUM"
        st.warning(" Moderate increase in electricity usage expected.")
    else:
        risk = "LOW"
        st.success(" Electricity usage is within a safe range.")

    st.markdown(
        f"""
        - Expected daily usage: **{avg_future:.2f} kWh**  
        - Possible daily range: **{low:.2f} – {high:.2f} kWh**  
        - Risk level: **{risk}**
        """
    )

    # --------------------------------------------------
    # EXPORT
    # --------------------------------------------------
    st.download_button(
        " Download Forecast CSV",
        forecast_df.to_csv().encode(),
        file_name="forecast.csv",
        mime="text/csv"
    )

    # --------------------------------------------------
    # ENERGY-SAVING TIPS
    # --------------------------------------------------
    st.subheader(" Practical Energy-Saving Tips")

    tips = {
        "HIGH": [
            "Avoid using heavy appliances at the same time",
            "Reduce electricity usage during peak hours",
            "Unplug unused devices",
        ],
        "MEDIUM": [
            "Switch to energy-efficient bulbs",
            "Reduce overnight appliance usage",
        ],
        "LOW": [
            "Maintain your current energy habits",
            "Monitor usage monthly",
        ],
    }

    for tip in tips[risk]:
        st.markdown(f"- ✅ {tip}")


# ==================================================
# ============ DATASET GENERATOR PAGE ==============
# ==================================================
elif st.session_state.page == "generator":

    st.title("📁 Dataset Generator & Editor")

    if st.button("⬅ Back to Analysis Page"):
        st.session_state.page = "main"
        st.query_params["page"] = "main"
        st.rerun()

    st.markdown("---")

    mode = st.radio(
        "Choose an option:",
        ["Generate new dataset", "Upload & edit existing CSV"]
    )

    if mode == "Generate new dataset":
        col1, col2 = st.columns(2)

        with col1:
            start_date = st.date_input("Start date", value=datetime(2024, 1, 1))
        with col2:
            end_date = st.date_input("End date", value=datetime(2024, 1, 31))

        if start_date >= end_date:
            st.error("End date must be after start date.")
        else:
            dates = pd.date_range(start=start_date, end=end_date, freq="D")

            df = pd.DataFrame({
                "date": dates,
                "kwh":0
 
            })

            edited_df = st.data_editor(df, use_container_width=True)

            csv = edited_df.to_csv(index=False).encode("utf-8")

            st.download_button(
                label="⬇ Download CSV",
                data=csv,
                file_name="generated_energy_data.csv",
                mime="text/csv"
            )

    else:
        uploaded = st.file_uploader("Upload CSV file", type=["csv"])

        if uploaded is not None:
            df = pd.read_csv(uploaded)
            edited_df = st.data_editor(df, use_container_width=True)
            csv = edited_df.to_csv(index=False).encode("utf-8")

            st.download_button(
                label="⬇ Download Edited CSV",
                data=csv,
                file_name="edited_energy_data.csv",
                mime="text/csv"
            )
