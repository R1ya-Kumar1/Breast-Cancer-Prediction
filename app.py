import streamlit as st
import numpy as np
import pandas as pd
import sklearn.datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense

# Set a random seed for reproducibility (as in the original code)
# Note: np.random.seed is still the standard way to set the seed for NumPy
np.random.seed(3)

# ------------------------------------------------
# Caching Functions for Performance
# ------------------------------------------------

# Use st.cache_data to load the dataset and feature names once
@st.cache_data
def load_data():
    """Load and prepare the Breast Cancer dataset."""
    breast_cancer_dataset = sklearn.datasets.load_breast_cancer()
    # Create DataFrame for ease of use
    data_frame = pd.DataFrame(
        breast_cancer_dataset.data, 
        columns = breast_cancer_dataset.feature_names
    )
    data_frame['label'] = breast_cancer_dataset.target
    return data_frame, breast_cancer_dataset.feature_names

# Use st.cache_resource to train the model and fit the scaler once
@st.cache_resource
def train_model_and_scaler(df):
    """
    Separates data, fits the scaler, and trains the Neural Network model.
    """
    # Separating features (X) and target (Y)
    X = df.drop(columns='label', axis=1)
    Y = df['label']
    
    # Splitting data into training and testing (test_size=0.2)
    X_train, _, Y_train, _ = train_test_split(
        X, Y, test_size=0.2, random_state=2
    )

    # Standardize the data
    scaler = StandardScaler()
    X_train_std = scaler.fit_transform(X_train)

    # Building the Neural Network Model
    model = Sequential([
        Input(shape=(X_train_std.shape[1],)),
        Dense(20, activation='relu'),
        Dense(1, activation='sigmoid') # 1 unit, sigmoid for binary classification
    ])

    # Compile the model
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy', 
        metrics=['accuracy']
    )

    # Train the model (using epochs=5 as in the document)
    model.fit(
        X_train_std, 
        Y_train, 
        epochs=5, 
        validation_split=0.1,
        verbose=0 # Suppress output during Streamlit execution
    )
    
    return model, scaler

# ------------------------------------------------
# Main Streamlit Application
# ------------------------------------------------

def main():
    """Defines the Streamlit application layout and logic."""
    
    # Configuration
    st.set_page_config(
        page_title="Breast Cancer Prediction App", 
        layout="wide"
    )

    st.title("Breast Cancer Classification with Neural Network 🩺")
    st.markdown("---")
    st.markdown(
        "Enter the 30 features from the Fine Needle Aspirate (FNA) test "
        "to predict if the mass is *Malignant (Cancerous)* or *Benign (Non-Cancerous)*."
    )
    
    # Load data and get the trained components
    data_frame, feature_names = load_data()
    model, scaler = train_model_and_scaler(data_frame)

    # --- Sidebar for Data Info ---
    with st.sidebar:
        st.header("Model Information")
        st.markdown(
            "The Neural Network was trained on the *Breast Cancer Wisconsin (Diagnostic) Dataset*."
        )
        st.write(f"*Total Instances:* {data_frame.shape[0]}")
        st.write(f"*Total Features:* {data_frame.shape[1] - 1}")
        st.markdown("---")
        st.write(":green[1]** $\\rightarrow$ *Benign*")
        st.write(":red[0]** $\\rightarrow$ *Malignant*")


    # --- Feature Input Fields ---
    st.subheader("Input Patient Features (Using Mean as Default)")
    
    user_input = {}
    
    # Use columns for layout
    for i, feature in enumerate(feature_names):
        # Place 5 inputs per row
        if i % 5 == 0:
            cols = st.columns(5)
        
        # Use default values from the mean of the dataset for an example
        default_val = data_frame[feature].mean()
        
        # Determine the label based on feature group
        label_text = feature.replace(' mean', '').replace(' error', ' S.E.').replace(' worst', '').replace(' ', '_').title()
        
        with cols[i % 5]:
            user_input[feature] = st.number_input(
                label=label_text,
                value=float(f"{default_val:.4f}"),
                key=f"input_{i}",
                format="%.4f"
            )

    st.markdown("---")
    
    # --- Prediction Logic ---
    if st.button("Get Classification Prediction", type="primary"):
        # 1. Convert input data to a NumPy array
        # Use np.array() and reshape in a single step
        input_data_as_numpy_array = np.array(
            list(user_input.values()), dtype=np.float32
        ).reshape(1, -1)
        
        # 2. Standardize the input data
        std_data = scaler.transform(input_data_as_numpy_array)
        
        # 3. Make prediction
        prediction_probability_array = model.predict(std_data)

        # *IMPORTANT NUMPY/KERAS UPDATE:*
        # Keras predict often returns a shape like (1, 1) for a single input/output.
        # We use .flatten() to ensure we get a single scalar probability value.
        prediction_probability = prediction_probability_array.flatten()[0]
        
        # 4. Convert prediction probability to class label (0 or 1)
        # Using np.where is a robust way to apply the threshold
        prediction_label = np.where(prediction_probability > 0.5, 1, 0)
        
        st.subheader("Prediction Result")
        
        # Display probability and classification
        if prediction_label == 0:
            st.error(
                f"The model predicts the mass is *Malignant (Cancerous)*."
            )
            st.caption(
                f"Prediction Probability (P(Malignant)): *{1 - prediction_probability:.4f}* | "
                f"Prediction Probability (P(Benign)): *{prediction_probability:.4f}*"
            )
        else:
            st.success(
                f"The model predicts the mass is *Benign (Non-Cancerous)*."
            )
            st.caption(
                f"Prediction Probability (P(Benign)): *{prediction_probability:.4f}* | "
                f"Prediction Probability (P(Malignant)): *{1 - prediction_probability:.4f}*"
            )
            
        st.balloons()
        
        
if __name__ == '__main__':
    main()