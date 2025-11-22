import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib

# Set up page config and title
st.set_page_config(page_title="Interactive Appointment No Show Dashboard", layout="wide")

# Caching the data loading for performance
@st.cache_data
def load_data(file):
    df = pd.read_csv(file)
    return df

def preprocess_data(df):
    # Convert to datetime format if columns exist
    if 'ScheduledDay' in df.columns:
        df['ScheduledDay'] = pd.to_datetime(df['ScheduledDay'])
    if 'AppointmentDay' in df.columns:
        df['AppointmentDay'] = pd.to_datetime(df['AppointmentDay'])
    # Create new feature: WaitingTime in days
    if 'ScheduledDay' in df.columns and 'AppointmentDay' in df.columns:
        df['WaitingTime'] = (df['AppointmentDay'] - df['ScheduledDay']).dt.days
    # Additional feature: Day of the week for appointment
    if 'AppointmentDay' in df.columns:
        df['AppointmentWeekday'] = df['AppointmentDay'].dt.day_name()
    # Process the No-show column (convert to binary: 1 = no-show, 0 = attended)
    if 'No-show' in df.columns:
        df['No-show'] = df['No-show'].apply(lambda x: 1 if x.strip().lower() == 'yes' else 0)
    return df

def data_overview(df):
    st.header("Data Overview")
    st.write("### Basic Information")
    st.write(f"Dataset Shape: {df.shape}")
    st.write("### Data Sample")
    st.dataframe(df.head())
    st.write("### Statistical Summary")
    st.dataframe(df.describe())

def data_cleaning(df):
    st.header("Data Cleaning")
    st.write("### Missing Values Check")
    st.dataframe(df.isnull().sum())
    st.write("### Data Types")
    st.dataframe(df.dtypes)

def feature_engineering(df):
    st.header("Feature Engineering")
    st.write("Features created: **WaitingTime** (days between scheduling and appointment) and **AppointmentWeekday**.")
    if {'ScheduledDay', 'AppointmentDay', 'WaitingTime', 'AppointmentWeekday'}.issubset(df.columns):
        st.dataframe(df[['ScheduledDay', 'AppointmentDay', 'WaitingTime', 'AppointmentWeekday']].head())
    else:
        st.write("Some expected columns are missing.")

def visualizations(df):
    st.header("Visualizations")
    st.markdown("Use the sidebar filters below to dynamically update the charts.")
    
    # Sidebar Filters
    st.sidebar.subheader("Filter Data")
    # Age filter
    if 'Age' in df.columns:
        min_age = int(df['Age'].min())
        max_age = int(df['Age'].max())
        age_range = st.sidebar.slider("Select Age Range", min_age, max_age, (min_age, max_age))
    else:
        age_range = (0, 100)
    
    # Gender filter - include third option "Other" even if not in dataset
    if 'Gender' in df.columns:
        genders = df['Gender'].unique().tolist()
        if "Other" not in genders:
            genders.append("Other")
    else:
        genders = ["F", "M", "Other"]
    selected_gender = st.sidebar.multiselect("Select Gender", genders, default=genders)
    
    # Date filter (based on AppointmentDay)
    if 'AppointmentDay' in df.columns:
        min_date = df['AppointmentDay'].min().date()
        max_date = df['AppointmentDay'].max().date()
        date_range = st.sidebar.date_input("Select Appointment Date Range", (min_date, max_date))
    else:
        date_range = None
    
    # Filter data based on selections
    filtered_df = df.copy()
    if 'Age' in filtered_df.columns:
        filtered_df = filtered_df[(filtered_df['Age'] >= age_range[0]) & (filtered_df['Age'] <= age_range[1])]
    if 'Gender' in filtered_df.columns and selected_gender:
        filtered_df = filtered_df[filtered_df['Gender'].isin(selected_gender)]
    if date_range and 'AppointmentDay' in filtered_df.columns:
        filtered_df = filtered_df[(filtered_df['AppointmentDay'].dt.date >= date_range[0]) & 
                                  (filtered_df['AppointmentDay'].dt.date <= date_range[1])]
    
    # No-show Distribution Chart
    if 'No-show' in filtered_df.columns:
        fig1 = px.histogram(filtered_df, x='No-show', color='No-show', barmode='group',
                            title="No-show Distribution")
        st.plotly_chart(fig1, use_container_width=True)
    
    # Age Distribution Chart
    if 'Age' in filtered_df.columns:
        fig2 = px.histogram(filtered_df, x="Age", nbins=30, title="Age Distribution")
        st.plotly_chart(fig2, use_container_width=True)
    
    # Waiting Time Distribution
    if 'WaitingTime' in filtered_df.columns:
        fig3 = px.histogram(filtered_df, x="WaitingTime", nbins=30, title="Waiting Time Distribution (Days)")
        st.plotly_chart(fig3, use_container_width=True)
    
    # Gender vs No-show Chart
    if 'Gender' in filtered_df.columns and 'No-show' in filtered_df.columns:
        fig4 = px.histogram(filtered_df, x="Gender", color="No-show", barmode="group", title="Gender vs No-show")
        st.plotly_chart(fig4, use_container_width=True)

def insights(df):
    st.header("Insights & Key Metrics")
    # Calculate key metrics
    if 'No-show' in df.columns:
        no_show_rate = df['No-show'].mean() * 100
    else:
        no_show_rate = 0
    avg_waiting = df['WaitingTime'].mean() if 'WaitingTime' in df.columns else 0
    
    # Display metrics side-by-side
    col1, col2 = st.columns(2)
    with col1:
        st.metric("No-show Rate (%)", f"{no_show_rate:.2f}")
    with col2:
        st.metric("Average Waiting Time (Days)", f"{avg_waiting:.2f}")
    
    st.markdown("""
    **Observations:**
    - The **No-show Rate** indicates the percentage of missed appointments.
    - **Average Waiting Time** may be a key factor influencing the likelihood of a no-show.
    - Demographic factors such as age and gender can provide additional insights to tailor interventions.
    """)

def predictive_modeling(df):
    st.header("Predictive Modeling")
    st.markdown("A simple model is built to predict the probability of a no-show using available features. Choose a model type below:")
    
    # Ensure required columns are available
    required_cols = {'No-show', 'Age', 'WaitingTime', 'Gender'}
    if required_cols.issubset(df.columns):
        # Prepare a subset of data for modeling
        df_model = df[['Age', 'WaitingTime', 'Gender', 'No-show']].dropna().copy()
        
        # Use one-hot encoding for Gender to support F, M, Other.
        df_model = pd.get_dummies(df_model, columns=['Gender'])
        # Save the list of feature columns for prediction later
        feature_cols = [col for col in df_model.columns if col != 'No-show']
        
        X = df_model[feature_cols]
        y = df_model['No-show']
        
        # Split data for training and testing
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        model_choice = st.selectbox("Select Model", ["Random Forest", "KNN"])
        if model_choice == "Random Forest":
            model = RandomForestClassifier(random_state=42)
        else:
            model = KNeighborsClassifier(n_neighbors=5)
            
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        st.write(f"**Model Accuracy:** {accuracy:.2f}")
        
        # Display confusion matrix using Plotly
        cm = confusion_matrix(y_test, y_pred)
        fig_cm = px.imshow(cm, text_auto=True, labels=dict(x="Predicted", y="Actual"), 
                             title="Confusion Matrix")
        st.plotly_chart(fig_cm, use_container_width=True)
        
        # Save the trained model
        joblib.dump(model, "saved_model.pkl")
        st.success("Model saved as saved_model.pkl")
        
        st.subheader("Predict a New Appointment Outcome")
        age_input = st.number_input("Age", min_value=0, max_value=120, value=30)
        waiting_input = st.number_input("Waiting Time (Days)", min_value=0, max_value=100, value=10)
        # Updated selectbox with a third gender option
        gender_input = st.selectbox("Gender", options=["F", "M", "Other"])
        
        # Create a one-row dataframe for prediction and one-hot encode the gender column
        new_data = pd.DataFrame({
            "Age": [age_input],
            "WaitingTime": [waiting_input],
            "Gender": [gender_input]
        })
        new_data = pd.get_dummies(new_data, columns=["Gender"])
        # Reindex to ensure that all required gender dummy columns are present
        new_data = new_data.reindex(columns=feature_cols, fill_value=0)
        
        pred_prob = model.predict_proba(new_data)[0][1]
        st.write(f"**Predicted Probability of No-show:** {pred_prob*100:.2f}%")
    else:
        st.write("Required columns for predictive modeling are not available in the dataset.")

def main():
    st.title("Interactive Appointment No Show Dashboard")
    st.markdown("""
    This dashboard explores key factors contributing to missed appointments with interactive filters,
    dynamic visualizations, and predictive analytics. Adjust the filters in the sidebar to drill down into the data.
    """)
    
    # Sidebar file uploader (or load default)
    st.sidebar.header("Data Upload")
    file = st.sidebar.file_uploader("Upload CSV file", type=["csv"])
    
    if file is not None:
        df = load_data(file)
    else:
        try:
            df = pd.read_csv("KaggleV2-May-2016.csv")
            st.sidebar.success("Loaded default dataset: KaggleV2-May-2016.csv")
        except Exception as e:
            st.error("No file uploaded and default dataset not found. Please upload a CSV file.")
            return
    
    # Preprocess and enrich data
    df = preprocess_data(df)
    
    # Create tabs for navigation across different sections
    tabs = st.tabs(["Data Overview", "Data Cleaning", "Feature Engineering", "Visualizations", "Insights", "Predictive Modeling"])
    with tabs[0]:
        data_overview(df)
    with tabs[1]:
        data_cleaning(df)
    with tabs[2]:
        feature_engineering(df)
    with tabs[3]:
        visualizations(df)
    with tabs[4]:
        insights(df)
    with tabs[5]:
        predictive_modeling(df)

if __name__ == "__main__":
    main()
