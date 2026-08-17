
import streamlit as st
import requests
import pandas as pd
import json

# --- Configuration ---
# IMPORTANT: Use the container name 'backend' and port 7860 for inter-container communication
# when running within a Docker network.
MODEL_ROOT_URL = "http://backend:7860" # Updated to use Docker service name

SINGLE_PREDICT_URL = f"{MODEL_ROOT_URL}/v1/predict"
BATCH_PREDICT_URL = f"{MODEL_ROOT_URL}/v1/predictbatch"
HEALTH_CHECK_URL = f"{MODEL_ROOT_URL}/health"

# --- Page Configuration ---
st.set_page_config(page_title="SuperKart Sales Predictor", layout="wide")
st.title("🛒 SuperKart Sales Forecasting Application")
st.write("Predicting Product-Store Sales for SuperKart Retail Chain")

# --- Health Check ---
def check_backend_health():
    try:
        response = requests.get(HEALTH_CHECK_URL, timeout=5)
        if response.status_code == 200 and response.json().get("status") == "ok":
            st.success("Backend API is healthy!")
            return True
        else:
            st.error(f"Backend API Health Check Failed: {response.status_code} - {response.text}")
            return False
    except requests.exceptions.ConnectionError:
        st.error(f"Could not connect to backend API at {MODEL_ROOT_URL}. Please ensure the Flask backend is running and the URL is correct.")
        return False
    except Exception as e:
        st.error(f"An error occurred during health check: {e}")
        return False

if 'backend_healthy' not in st.session_state:
    st.session_state.backend_healthy = False

if st.button("Check Backend Health"):
    st.session_state.backend_healthy = check_backend_health()

st.markdown("--- ---")

# --- Prediction Mode Selection ---
prediction_mode = st.radio(
    "Select Prediction Mode",
    ("Single Prediction", "Batch Prediction"),
    horizontal=True
)

# --- Feature Definitions for Input --- (Based on X_train columns after preprocessing)

# Numerical Features
NUMERICAL_FEATURES = {
    'Product_Weight': {'min_val': 0.0, 'max_val': 30.0, 'default': 12.66},
    'Product_Allocated_Area': {'min_val': 0.0, 'max_val': 0.3, 'default': 0.027},
    'Product_MRP': {'min_val': 0.0, 'max_val': 300.0, 'default': 117.08},
    'Store_Age_Years': {'min_val': 0, 'max_val': 100, 'default': 17},
}

# Categorical Feature Mappings for one-hot encoding
CATEGORICAL_MAPPINGS = {
    'Product_Sugar_Content': {
        'options': ['Regular', 'Low Sugar', 'No Sugar'],
        'mapping': {
            'Low Sugar': {'Product_Sugar_Content_Low Sugar': 1, 'Product_Sugar_Content_No Sugar': 0},
            'No Sugar': {'Product_Sugar_Content_Low Sugar': 0, 'Product_Sugar_Content_No Sugar': 1},
            'Regular': {'Product_Sugar_Content_Low Sugar': 0, 'Product_Sugar_Content_No Sugar': 0} # Base category
        },
        'default': 'Regular'
    },
    'Store_Size': {
        'options': ['High', 'Medium', 'Small'],
        'mapping': {
            'Medium': {'Store_Size_Medium': 1, 'Store_Size_Small': 0},
            'Small': {'Store_Size_Medium': 0, 'Store_Size_Small': 1},
            'High': {'Store_Size_Medium': 0, 'Store_Size_Small': 0} # Base category
        },
        'default': 'Medium'
    },
    'Store_Location_City_Type': {
        'options': ['Tier 1', 'Tier 2', 'Tier 3'],
        'mapping': {
            'Tier 2': {'Store_Location_City_Type_Tier 2': 1, 'Store_Location_City_Type_Tier 3': 0},
            'Tier 3': {'Store_Location_City_Type_Tier 2': 0, 'Store_Location_City_Type_Tier 3': 1},
            'Tier 1': {'Store_Location_City_Type_Tier 2': 0, 'Store_Location_City_Type_Tier 3': 0} # Base category
        },
        'default': 'Tier 2'
    },
    'Store_Type': {
        'options': ['Departmental Store', 'Supermarket Type1', 'Supermarket Type2', 'Supermarket Type3'],
        'mapping': {
            'Supermarket Type1': {'Store_Type_Supermarket Type1': 1, 'Store_Type_Supermarket Type2': 0, 'Store_Type_Supermarket Type3': 0},
            'Supermarket Type2': {'Store_Type_Supermarket Type1': 0, 'Store_Type_Supermarket Type2': 1, 'Store_Type_Supermarket Type3': 0},
            'Supermarket Type3': {'Store_Type_Supermarket Type1': 0, 'Store_Type_Supermarket Type2': 0, 'Store_Type_Supermarket Type3': 1},
            'Departmental Store': {'Store_Type_Supermarket Type1': 0, 'Store_Type_Supermarket Type2': 0, 'Store_Type_Supermarket Type3': 0} # Base category
        },
        'default': 'Supermarket Type2'
    },
    'Product_Id_char': {
        'options': ['FD', 'NC', 'DR'],
        'mapping': {
            'NC': {'Product_Id_char_DR': 0, 'Product_Id_char_NC': 1},
            'DR': {'Product_Id_char_DR': 1, 'Product_Id_char_NC': 0},
            'FD': {'Product_Id_char_DR': 0, 'Product_Id_char_NC': 0} # Base category
        },
        'default': 'FD'
    },
    'Product_Type_Category': {
        'options': ['Non Perishables', 'Perishables'],
        'mapping': {
            'Perishables': {'Product_Type_Category_Perishables': 1},
            'Non Perishables': {'Product_Type_Category_Perishables': 0} # Base category
        },
        'default': 'Non Perishables'
    }
}


# --- Single Prediction UI ---
if prediction_mode == "Single Prediction":
    st.header("🚀 Single Prediction")
    st.markdown("Enter the product and store details to get a sales forecast.")

    with st.form("single_prediction_form"):
        col1, col2, col3 = st.columns(3)

        input_features = {}

        # Numerical inputs
        with col1:
            for feature, props in NUMERICAL_FEATURES.items():
                input_features[feature] = st.number_input(
                    feature.replace('_', ' '),
                    min_value=float(props['min_val']),
                    max_value=float(props['max_val']),
                    value=float(props['default']),
                    step=0.01 if feature != 'Store_Age_Years' else 1,
                    format="%.2f" if feature != 'Store_Age_Years' else "%d"
                )

        # Categorical inputs
        # Using columns to spread out the categorical inputs
        cat_cols = list(CATEGORICAL_MAPPINGS.keys())
        for i, cat_feature in enumerate(cat_cols):
            with (col2 if i < (len(cat_cols) + 1) // 2 else col3):
                selected_option = st.selectbox(
                    cat_feature.replace('_', ' '),
                    CATEGORICAL_MAPPINGS[cat_feature]['options'],
                    index=CATEGORICAL_MAPPINGS[cat_feature]['options'].index(CATEGORICAL_MAPPINGS[cat_feature]['default'])
                )
                # Apply one-hot encoding logic
                one_hot_values = CATEGORICAL_MAPPINGS[cat_feature]['mapping'][selected_option]
                input_features.update(one_hot_values)

        submitted = st.form_submit_button("Get Prediction")

        if submitted:
            if st.session_state.backend_healthy:
                # Prepare payload with all features, including one-hot encoded ones
                payload = {
                    **{f: input_features[f] for f in NUMERICAL_FEATURES.keys()},
                    **{f: input_features[f] for f in input_features if f not in NUMERICAL_FEATURES.keys()}
                }

                st.write("Sending request with payload:", payload)
                try:
                    response = requests.post(SINGLE_PREDICT_URL, json=payload)
                    if response.status_code == 200:
                        result = response.json()
                        st.success(f"Predicted Sales: ${result.get('predicted_sales'):,.2f}")
                    else:
                        st.error(f"Error: {response.status_code} - {response.text}")
                except requests.exceptions.ConnectionError:
                    st.error(f"Could not connect to the backend at {SINGLE_PREDICT_URL}. Is the Flask app running?")
                except Exception as e:
                    st.error(f"An unexpected error occurred: {e}")
            else:
                st.warning("Backend API is not healthy. Please run the health check first.")


# --- Batch Prediction UI ---
elif prediction_mode == "Batch Prediction":
    st.header("📁 Batch Prediction")
    st.markdown("Upload a CSV file containing multiple product entries for batch sales forecasting.")

    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        st.write("Uploaded Data Preview:")
        st.dataframe(batch_df.head())

        if st.button("Get Batch Predictions"):
            if st.session_state.backend_healthy:
                files = {'file': (uploaded_file.name, uploaded_file.getvalue(), 'text/csv')}
                st.write("Sending batch request...")
                try:
                    response = requests.post(BATCH_PREDICT_URL, files=files)

                    if response.status_code == 200:
                        predictions = response.json()
                        # Convert predictions to a DataFrame for better display
                        predicted_sales_df = pd.DataFrame(predictions.items(), columns=['Original Index', 'Predicted Sales'])
                        predicted_sales_df['Original Index'] = predicted_sales_df['Original Index'].astype(int)
                        predicted_sales_df = predicted_sales_df.set_index('Original Index')

                        st.success("Batch predictions received!")
                        st.dataframe(predicted_sales_df)

                        # Option to download predictions
                        csv_output = predicted_sales_df.to_csv().encode('utf-8')
                        st.download_button(
                            label="Download Predictions as CSV",
                            data=csv_output,
                            file_name="batch_predictions.csv",
                            mime="text/csv",
                        )

                    else:
                        st.error(f"Error: {response.status_code} - {response.text}")
                except requests.exceptions.ConnectionError:
                    st.error(f"Could not connect to the backend at {BATCH_PREDICT_URL}. Is the Flask app running?")
                except Exception as e:
                    st.error(f"An unexpected error occurred: {e}")
            else:
                st.warning("Backend API is not healthy. Please run the health check first.")
