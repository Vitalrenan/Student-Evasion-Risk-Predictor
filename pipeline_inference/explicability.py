import pandas as pd
import pickle
import shap
import matplotlib.pyplot as plt
import streamlit as st
import numpy as np


def explicability_with_shap(input_data):

    try:
        with open('model/modelo_churn.pkl', 'rb') as file:
            model = pickle.load(file)
    except FileNotFoundError:
        st.error("Serviço de retenção indisponível.")
        model = None

    explainer = shap.TreeExplainer(model)
    
    # 2. Calculate SHAP values for the single prediction
    shap_values = explainer.shap_values(input_data)
    
    # For classifiers, shap_values can be a list (one array for each class)
    # We are interested in the explanation for the positive class (churn)
    if isinstance(shap_values, list):
        shap_values_for_plot = shap_values[1]
    else:
        shap_values_for_plot = shap_values
      
    fig, ax = plt.subplots(figsize=(6, 4))
    shap.waterfall_plot(shap.Explanation(
        values=shap_values_for_plot[0], 
        base_values=explainer.expected_value[1] if isinstance(explainer.expected_value, list) else explainer.expected_value, 
        data=input_data.iloc[0],
        feature_names=input_data.columns.tolist()),
        max_display=15, # Show top 15 features
        show=False)
    st.pyplot(fig)
    shap_plot = fig #

    #NLP for explain
    feature_names = input_data.columns
    feature_values = input_data.iloc[0].values
    shap_values_instance = shap_values_for_plot[0]

    # Create a DataFrame with features, their values, and their SHAP values
    feature_impact_df = pd.DataFrame({
        'Feature': feature_names,
        'Value': feature_values,
        'SHAP Value': shap_values_instance
    })

    # Calculate the absolute SHAP value to rank by magnitude
    feature_impact_df['Impact Magnitude'] = np.abs(feature_impact_df['SHAP Value'])

    # Sort by magnitude and select the top 10
    top_features_df = feature_impact_df.sort_values(by='Impact Magnitude', ascending=False).head(10)
         

    return shap_values_for_plot, shap_plot, top_features_df
