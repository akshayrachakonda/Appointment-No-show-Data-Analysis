# Interactive Appointment No Show Dashboard

This project is an interactive Streamlit dashboard designed to perform exploratory data analysis (EDA) on a medical appointment dataset. The dashboard aims to uncover the key factors contributing to missed appointments by utilizing dynamic visualizations, interactive filters, and a simple predictive modeling component.

## Features

- **Data Upload & Overview:**  
  Upload your CSV file (or use the default `KaggleV2-May-2016.csv` dataset) to view basic information, data samples, and statistical summaries.

- **Data Cleaning & Feature Engineering:**  
  Automatic data cleaning, including datetime conversion, and feature creation such as `WaitingTime` (days between scheduling and appointment) and `AppointmentWeekday`.

- **Interactive Visualizations:**  
  Dynamic charts built with Plotly for exploring:
  - No-show distribution
  - Age distribution
  - Waiting time distribution
  - Gender vs. No-show relationships

- **Key Metrics & Insights:**  
  Display of key performance indicators (KPIs) like the no-show rate and average waiting time.

- **Predictive Modeling:**  
  A simple logistic regression model predicts the probability of a no-show based on features such as age, waiting time, and gender. Users can input custom values to get real-time predictions.

**Run the App:**
pip install -r requirements.txt
python -m streamlit run app.py
