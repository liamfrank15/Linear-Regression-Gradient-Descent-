import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import StandardScaler

st.title("Custom Gradient Descent for Life Expectancy Prediction")

csv_file = st.file_uploader("Upload CSV", type=["csv"])

if csv_file is not None:
    try:
        df = pd.read_csv(csv_file)
        st.success("CSV loaded successfully!")
    except Exception as e:
        st.error(f"Error reading CSV: {e}")
        st.stop()
    df = df.dropna()
    df.columns = df.columns.str.strip()
    df.columns = df.columns.str.lower()
    target_col_input = st.text_input("Enter target column name", "")
    target_col = target_col_input.strip().lower()
    if target_col not in df.columns:
        st.error(f"Target column '{target_col}' not found in dataset.")
        st.stop()

    learning_rate = st.number_input(
        "Learning Rate",
        min_value=0.0001,
        max_value=0.01,
        value=0.001,
        step=0.0001,
        format="%.4f")
    epochs = st.slider("Epochs", 0, 500, value=250, step=10)
    train_split = st.slider("Train Split", 0.1, 0.9, value=0.8, step=0.05)

    if st.button("Run Gradient Descent"):

        y = df[target_col].values.reshape(-1, 1)
        X = df.drop(columns=[target_col])

        categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
        if categorical_cols:
            X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        X_scaled_b = np.c_[np.ones((X_scaled.shape[0], 1)), X_scaled]

        X_train, X_val, y_train, y_val = train_test_split(
            X_scaled_b, y, train_size=float(train_split), random_state=42
        )

        m = len(X_train)
        theta = np.random.randn(X_train.shape[1], 1)

        train_losses = []
        val_losses = []

        for epoch in range(int(epochs)):
            y_pred_train = X_train.dot(theta)
            y_pred_val = X_val.dot(theta)

            train_loss = np.mean((y_pred_train - y_train) ** 2)
            val_loss = np.mean((y_pred_val - y_val) ** 2)

            train_losses.append(train_loss)
            val_losses.append(val_loss)

            gradients = 2 / m * X_train.T.dot(y_pred_train - y_train)
            theta = theta - float(learning_rate) * gradients

        y_val_pred_final = X_val.dot(theta)
        val_mae = mean_absolute_error(y_val, y_val_pred_final)

  
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(range(1, int(epochs) + 1), train_losses, label='Train Loss')
        ax.plot(range(1, int(epochs) + 1), val_losses, label='Validation Loss')
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE Loss")
        ax.set_title("Gradient Descent Loss Curve")
        ax.legend()
        plt.tight_layout()

        st.pyplot(fig)
        st.success(f"Final MAE on validation set: {val_mae:.3f}")
