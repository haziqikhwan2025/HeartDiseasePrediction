import streamlit as st
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# --- 1. SET UP THE PAGE ---
st.set_page_config(page_title="Heart Disease Predictor", page_icon="🫀")
st.title("🫀 Heart Disease Prediction System")
st.write("Enter the patient's vitals below to instantly assess cardiovascular risk.")
st.markdown("---")

# --- 2. TRAIN THE MODEL (BACKGROUND) ---
@st.cache_resource
def load_and_train_model():
    # Load dataset
    df = pd.read_csv("fully_cleaned_heart (1).csv")
    
    # Separate features and target
    X = df.drop('HeartDisease', axis=1)
    y = df['HeartDisease']
    
    # One-hot encode categorical variables
    X_encoded = pd.get_dummies(X, drop_first=True)
    expected_columns = X_encoded.columns
    
    # Scale continuous variables
    scaler = StandardScaler()
    num_cols = ['Age', 'RestingBP', 'Cholesterol', 'MaxHR', 'Oldpeak']
    X_encoded[num_cols] = scaler.fit_transform(X_encoded[num_cols])
    
    # Train Logistic Regression (The best model from our GA2 analysis)
    model = LogisticRegression(random_state=42)
    model.fit(X_encoded, y)
    
    return model, scaler, expected_columns

model, scaler, expected_columns = load_and_train_model()

# --- 3. BUILD THE USER INTERFACE ---
col1, col2 = st.columns(2)

with col1:
    st.subheader("Demographics & Vitals")
    age = st.slider("Age", 20, 100, 50)
    sex = st.selectbox("Sex", ["M", "F"])
    resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", 80, 200, 130)
    cholesterol = st.number_input("Cholesterol (mg/dl)", 80, 600, 237)
    fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dl?", [0, 1])

with col2:
    st.subheader("ECG & Exercise Metrics")
    max_hr = st.slider("Maximum Heart Rate", 60, 220, 150)
    chest_pain = st.selectbox("Chest Pain Type", ["ATA", "NAP", "ASY", "TA"])
    resting_ecg = st.selectbox("Resting ECG Results", ["Normal", "ST", "LVH"])
    exercise_angina = st.selectbox("Exercise-Induced Angina?", ["Y", "N"])
    oldpeak = st.number_input("Oldpeak (ST depression)", -2.0, 6.0, 0.0)
    st.markdown("**(Risk Factor)** ST_Slope")
    st_slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])

st.markdown("---")

# --- 4. PREDICTION LOGIC ---
if st.button("Run Diagnostic Test", type="primary"):
    
    # Compile the inputs into a dataframe
    input_data = pd.DataFrame({
        'Age': [age], 'Sex': [sex], 'ChestPainType': [chest_pain],
        'RestingBP': [resting_bp], 'Cholesterol': [cholesterol], 
        'FastingBS': [fasting_bs], 'RestingECG': [resting_ecg], 
        'MaxHR': [max_hr], 'ExerciseAngina': [exercise_angina], 
        'Oldpeak': [oldpeak], 'ST_Slope': [st_slope]
    })
    
    # Apply identical encoding to the user input
    input_encoded = pd.get_dummies(input_data)
    
    # Ensure the input has the exact same columns as the training data
    input_encoded = input_encoded.reindex(columns=expected_columns, fill_value=0)
    
    # Apply identical scaling
    num_cols = ['Age', 'RestingBP', 'Cholesterol', 'MaxHR', 'Oldpeak']
    input_encoded[num_cols] = scaler.transform(input_encoded[num_cols])
    
    # Make prediction
    prediction = model.predict(input_encoded)[0]
    probability = model.predict_proba(input_encoded)[0][1]
    
    # Display Results
    if prediction == 1:
        st.error("🚨 **HIGH RISK: HEART DISEASE DETECTED**")
        st.write(f"The model is {probability * 100:.1f}% confident in this diagnosis.")
        st.write("Please consult a cardiologist immediately for further screening.")
    else:
        st.success("✅ **LOW RISK: NORMAL**")
        st.write(f"The model predicts a healthy profile (Risk probability: {probability * 100:.1f}%).")