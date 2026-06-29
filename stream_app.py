import pickle
from streamlit_shap import st_shap  
import streamlit as st
import pandas as pd
from PIL import Image
import shap
import matplotlib.pyplot as plt
import numpy as np

# Load model and vectorizer
model_file = 'model_C=1.0.bin'
with open(model_file, 'rb') as f_in:
    dv, model = pickle.load(f_in)

def show_shap_explanation(input_dict):
    # Convert input to dense array (critical fix)
    X = dv.transform([input_dict])
    if hasattr(X, "toarray"):
        X = X.toarray()  # Convert sparse to dense
        
    explainer = shap.LinearExplainer(model, X)
    shap_values = explainer.shap_values(X)
    feature_names = dv.get_feature_names_out()

    # Force 1D array for binary classification
    shap_values = np.array(shap_values).flatten()[:len(feature_names)]
    
    # Handle base value
    base_value = explainer.expected_value
    if isinstance(base_value, np.ndarray):
        base_value = base_value.item()

    # Create Explanation object with strict validation
    explanation = shap.Explanation(
        values=shap_values,
        base_values=base_value,
        data=X[0][:len(feature_names)],  # Match feature count
        feature_names=feature_names
    )

    # Use streamlit-shap to bypass matplotlib errors
    from streamlit_shap import st_shap
    st_shap(shap.plots.waterfall(explanation), height=500)





def show_shap_summary(df_batch):
    X = dv.transform(df_batch.to_dict(orient='records'))
    explainer = shap.LinearExplainer(model, X)
    shap_values = explainer.shap_values(X)
    st.subheader("Global SHAP Feature Importance (Batch)")
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X, feature_names=dv.get_feature_names_out(), show=False)
    st.pyplot(plt.gcf())
    plt.clf()

def main():
    image = Image.open('images/icone.png')
    image2 = Image.open('images/image.png')
    st.image(image, use_column_width=False)

    add_selectbox = st.sidebar.selectbox(
        "How would you like to predict?",
        ("Online", "Batch")
    )
    st.sidebar.info('This app is created to predict Customer Churn')
    st.sidebar.image(image2)
    st.title("Predicting Customer Churn")

    if add_selectbox == 'Online':
        gender = st.selectbox('Gender:', ['male', 'female'])
        seniorcitizen = st.selectbox(' Customer is a senior citizen:', [0, 1])
        partner = st.selectbox(' Customer has a partner:', ['yes', 'no'])
        dependents = st.selectbox(' Customer has dependents:', ['yes', 'no'])
        phoneservice = st.selectbox(' Customer has phoneservice:', ['yes', 'no'])
        multiplelines = st.selectbox(' Customer has multiplelines:', ['yes', 'no', 'no_phone_service'])
        internetservice = st.selectbox(' Customer has internetservice:', ['dsl', 'no', 'fiber_optic'])
        onlinesecurity = st.selectbox(' Customer has onlinesecurity:', ['yes', 'no', 'no_internet_service'])
        onlinebackup = st.selectbox(' Customer has onlinebackup:', ['yes', 'no', 'no_internet_service'])
        deviceprotection = st.selectbox(' Customer has deviceprotection:', ['yes', 'no', 'no_internet_service'])
        techsupport = st.selectbox(' Customer has techsupport:', ['yes', 'no', 'no_internet_service'])
        streamingtv = st.selectbox(' Customer has streamingtv:', ['yes', 'no', 'no_internet_service'])
        streamingmovies = st.selectbox(' Customer has streamingmovies:', ['yes', 'no', 'no_internet_service'])
        contract = st.selectbox(' Customer has a contract:', ['month-to-month', 'one_year', 'two_year'])
        paperlessbilling = st.selectbox(' Customer has a paperlessbilling:', ['yes', 'no'])
        paymentmethod = st.selectbox('Payment Option:', [
            'bank_transfer_(automatic)', 'credit_card_(automatic)', 'electronic_check', 'mailed_check'
        ])
        tenure = st.number_input('Number of months the customer has been with the current telco provider :', min_value=0, max_value=240, value=0)
        monthlycharges = st.number_input('Monthly charges :', min_value=0, max_value=240, value=0)
        totalcharges = tenure * monthlycharges

        input_dict = {
            "gender": gender,
            "seniorcitizen": seniorcitizen,
            "partner": partner,
            "dependents": dependents,
            "phoneservice": phoneservice,
            "multiplelines": multiplelines,
            "internetservice": internetservice,
            "onlinesecurity": onlinesecurity,
            "onlinebackup": onlinebackup,
            "deviceprotection": deviceprotection,
            "techsupport": techsupport,
            "streamingtv": streamingtv,
            "streamingmovies": streamingmovies,
            "contract": contract,
            "paperlessbilling": paperlessbilling,
            "paymentmethod": paymentmethod,
            "tenure": tenure,
            "monthlycharges": monthlycharges,
            "totalcharges": totalcharges
        }

        if st.button("Predict"):
            X = dv.transform([input_dict])
            y_pred = model.predict_proba(X)[0, 1]
            churn = y_pred >= 0.5
            output_prob = f"{y_pred * 100:.2f}%"
            output = bool(churn)
            st.success('Churn: {0}, Risk Score: {1}'.format(output, output_prob))
            show_shap_explanation(input_dict)

    if add_selectbox == 'Batch':
        file_upload = st.file_uploader("Upload csv file for predictions", type=["csv"])
        if file_upload is not None:
            df = pd.read_csv(file_upload)
            df.columns = df.columns.str.lower().str.replace(' ', '_')
            if 'totalcharges' in df.columns:
                df['totalcharges'] = pd.to_numeric(df['totalcharges'], errors='coerce').fillna(0)
            data_dicts = df.to_dict(orient='records')
            X = dv.transform(data_dicts)
            y_pred = model.predict_proba(X)[:, 1]
            df['churn_probability'] = y_pred
            df['will_churn'] = df['churn_probability'] >= 0.5
            st.write(df[['churn_probability', 'will_churn']])
            show_shap_summary(df)

if __name__ == '__main__':
    main()
