import streamlit as st
import pandas as pd
import json
import joblib
import plotly.express as px
from tensorflow.keras.models import load_model

st.set_page_config(page_title="Employee Salary Prediction", layout="wide")

df = pd.read_csv("cleaned_employee_salary_dataset.csv")
model = load_model("outputs/salary_ann_model.keras")
preprocessor = joblib.load("outputs/preprocessor.pkl")
metrics = json.load(open("outputs/metrics.json"))

page = st.sidebar.selectbox("Select Page", [
    "Salary Prediction",
    "Career Analytics Dashboard",
    "Dataset Explorer",
    "Model Performance",
    "About Project"
])

if page == "Salary Prediction":
    st.title("Employee Salary Prediction using ANN")
    c1, c2 = st.columns(2)

    department = c1.selectbox("Department", sorted(df["Department"].unique()))
    experience = c2.slider("Experience (Years)", 0, 30, 2)
    education = c1.selectbox("Education Level", sorted(df["Education_Level"].unique()))
    age = c2.slider("Age", 18, 65, 25)
    gender = c1.selectbox("Gender", sorted(df["Gender"].unique()))
    city = c2.selectbox("City", sorted(df["City"].unique()))

    if st.button("Predict Salary"):
        input_data = pd.DataFrame([{
            "Department": department,
            "Experience_Years": experience,
            "Education_Level": education,
            "Age": age,
            "Gender": gender,
            "City": city
        }])
        salary = float(model.predict(preprocessor.transform(input_data))[0][0])
        st.success(f"Predicted Monthly Salary: Rs. {salary:,.0f}")
        st.info(f"Predicted Yearly Salary: Rs. {salary*12:,.0f} ({salary*12/100000:.2f} LPA)")

        report = f"""Employee Salary Prediction Report
Department: {department}
Experience: {experience} years
Education: {education}
Age: {age}
Gender: {gender}
City: {city}
Predicted Monthly Salary: Rs. {salary:,.0f}
Predicted Yearly Salary: Rs. {salary*12:,.0f}
"""
        st.download_button("Download Report", report, "salary_report.txt")

elif page == "Career Analytics Dashboard":
    st.title("Career Analytics Dashboard")
    st.plotly_chart(px.histogram(df, x="Monthly_Salary", title="Salary Distribution"))
    st.plotly_chart(px.bar(df.groupby("Department")["Monthly_Salary"].mean().reset_index(),
                           x="Department", y="Monthly_Salary", title="Department vs Salary"))
    st.plotly_chart(px.scatter(df, x="Experience_Years", y="Monthly_Salary",
                               title="Experience vs Salary"))
    st.plotly_chart(px.bar(df.groupby("City")["Monthly_Salary"].mean().reset_index(),
                           x="City", y="Monthly_Salary", title="City vs Salary"))
    st.plotly_chart(px.bar(df.groupby("Education_Level")["Monthly_Salary"].mean().reset_index(),
                           x="Education_Level", y="Monthly_Salary", title="Education vs Salary"))

elif page == "Dataset Explorer":
    st.title("Dataset Explorer")
    st.write("Dataset Shape:", df.shape)
    st.dataframe(df)
    st.write("Summary Statistics")
    st.write(df.describe())
    st.write("Missing Values")
    st.write(df.isnull().sum())

elif page == "Model Performance":
    st.title("Model Performance")
    c1, c2, c3 = st.columns(3)
    c1.metric("MAE", f"{metrics['MAE']:,.2f}")
    c2.metric("MSE", f"{metrics['MSE']:,.2f}")
    c3.metric("RMSE", f"{metrics['RMSE']:,.2f}")
    st.image("outputs/loss_graph.png", caption="Loss Graph")
    st.image("outputs/mae_graph.png", caption="MAE Graph")
    st.image("outputs/actual_vs_predicted.png", caption="Actual vs Predicted")

else:
    st.title("About Project")
    st.write("Employee Salary Prediction and Career Analytics Dashboard using Artificial Neural Network (ANN).")
    st.write("Technologies: Python, TensorFlow, Keras, Scikit-learn, Pandas, Streamlit, Plotly.")
    st.write("ANN Architecture: Dense 128, Dropout, Dense 64, Dropout, Dense 32, Output Layer.")
    st.write("Target Variable: Monthly_Salary")