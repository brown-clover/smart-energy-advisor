# Smart Energy Advisor – Electricity Consumption Forecasting System

## Project Overview
The Smart Energy Advisor is a data-driven application designed to help households understand,
forecast, and manage their electricity consumption. The project combines applied mathematics,
data analysis, and software engineering techniques to provide actionable insights for energy
planning and cost reduction.

This project was developed as part of the Applied Mathematics and Software Engineering coursework.

---

## Real-World Problem
Many households experience unpredictable electricity bills due to poor visibility into their
daily energy usage and lack of forecasting tools. This problem is especially significant in
low- and middle-income communities where energy budgeting is critical.

This project addresses this challenge by:
- Analyzing historical electricity consumption data
- Forecasting future usage
- Providing interpretable insights and recommendations

---

## Technologies Used
- **Python 3**
- **Pandas & NumPy** – Data processing
- **Matplotlib & Plotly** – Visualization
- **Statsmodels** – Time-series forecasting
- **Streamlit** – Interactive user interface
- **Jupyter Notebook** – Mathematical modeling and data analysis

---


## Mathematical Models Implemented

### 1. Ordinary Differential Equation (ODE)
Energy accumulation is modeled using:
\[
\frac{dE}{dt} = P(t)
\]
This equation represents how total energy consumption increases over time based on power usage.

### 2. Numerical Methods
The ODE is solved numerically using the Euler method to approximate energy accumulation over
discrete time steps.

### 3. Frequency Domain Analysis (FFT)
Fast Fourier Transform (FFT) is applied to electricity usage data to identify periodic patterns,
such as weekly consumption cycles.

### 4. Forecasting Models
Seasonal time-series forecasting is performed using SARIMAX models to predict future electricity
consumption with confidence intervals.

---

## Application Features
- CSV upload for real household electricity data
- Automatic data validation and cleaning
- Interactive time-series visualization
- Adjustable forecasting period and parameters
- Appliance-based energy estimation
- Risk level and consumption insights
- Clear interpretation for non-technical users

---

## How to Run the Project

### 1. Install Dependencies
Make sure Anaconda is installed. Then install required libraries:

```bash
pip install streamlit pandas numpy matplotlib plotly statsmodels

2. Run the Streamlit App

Navigate to the project root directory and run:

streamlit run app/app.py


The application will open automatically in your web browser.

Notebooks

01_data_cleaning.ipynb
Handles data loading, cleaning, and exploratory analysis.

02_mathematical_models.ipynb
Demonstrates applied mathematical modeling, including ODEs and FFT analysis.

Results and Interpretation

The system provides:

Clear visual forecasts of electricity consumption

Identification of seasonal usage patterns

Practical insights for reducing energy costs

Decision-support indicators for households

Conclusion

The Smart Energy Advisor demonstrates how applied mathematics and software engineering can be
combined to solve real-world problems. The project emphasizes interpretability, usability, and
mathematical rigor.

Author

Name: GREBANG RAHIM BROWN TOBOH
Program: Applied Mathematics / Software Engineering
Institution: PHIBMAT UNIVERSITY
Year: 2025


---
"# smart-energy-advisor" 
