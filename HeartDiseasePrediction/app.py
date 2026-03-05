"""
Heart Disease Prediction App
- Train and test data are in the data folder (data/train.csv, data/test.csv).
- Statistics and visualizations from train data; optional test set overview.
- Interactive prediction using the trained model.
"""
import os
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
TRAIN_PATH = os.path.join(DATA_DIR, "train.csv")
TEST_PATH = os.path.join(DATA_DIR, "test.csv")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "heart_disease_model.pkl")
ENCODER_PATH = os.path.join(os.path.dirname(__file__), "label_encoder.pkl")
FIGURES_DIR = os.path.join(os.path.dirname(__file__), "figures")

TARGET_COL = "Heart Disease"
ID_COL = "id"

# Feature metadata for the prediction form (name, min, max, default, step)
FEATURES = [
    ("Age", 18, 100, 55, 1),
    ("Sex", 0, 1, 1, 1),  # 0 F, 1 M
    ("Chest pain type", 1, 4, 2, 1),
    ("BP", 80, 200, 130, 1),
    ("Cholesterol", 100, 450, 220, 1),
    ("FBS over 120", 0, 1, 0, 1),
    ("EKG results", 0, 2, 0, 1),
    ("Max HR", 60, 220, 140, 1),
    ("Exercise angina", 0, 1, 0, 1),
    ("ST depression", 0.0, 6.0, 0.0, 0.1),
    ("Slope of ST", 1, 3, 2, 1),
    ("Number of vessels fluro", 0, 3, 0, 1),
    ("Thallium", 3, 7, 3, 1),
]


@st.cache_data
def load_train_data(sample_size=15000):
    """Load and optionally sample train data for dashboard."""
    df = pd.read_csv(TRAIN_PATH)
    if ID_COL in df.columns:
        df = df.drop(ID_COL, axis=1)
    if len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42)
    return df


@st.cache_data
def load_test_data():
    """Load test data from data folder (cached)."""
    if not os.path.exists(TEST_PATH):
        return None
    return pd.read_csv(TEST_PATH)


@st.cache_resource
def load_model():
    """Load trained model and label encoder."""
    if not os.path.exists(MODEL_PATH):
        return None, None
    model = joblib.load(MODEL_PATH)
    encoder = joblib.load(ENCODER_PATH)
    return model, encoder


def main():
    st.set_page_config(page_title="Heart Disease Prediction", page_icon="❤️", layout="wide")
    st.title("❤️ Heart Disease Prediction")
    st.markdown("Train data statistics, visualizations, and interactive prediction.")

    # Load data (cached)
    if not os.path.exists(TRAIN_PATH):
        st.error(f"Train data not found at {TRAIN_PATH}. Place train.csv in the data folder.")
        return
    df = load_train_data()

    tab1, tab2, tab3 = st.tabs(["📊 Statistics", "📈 Visualizations", "🔮 Predict"])

    with tab1:
        st.subheader("Train set overview")
        st.dataframe(df.head(100), use_container_width=True)
        st.caption(f"Showing first 100 rows (total in sample: {len(df):,})")

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total rows", f"{len(df):,}")
        with col2:
            st.metric("Features", len(df.columns) - 1)
        with col3:
            presence_pct = (df[TARGET_COL].value_counts().get("Presence", 0) / len(df)) * 100
            st.metric("Heart Disease (Presence) %", f"{presence_pct:.1f}%")

        st.subheader("Target distribution")
        target_counts = df[TARGET_COL].value_counts()
        st.dataframe(target_counts.rename("Count"))

        st.subheader("Numeric statistics")
        st.dataframe(df.describe().round(2), use_container_width=True)

        st.subheader("Missing values")
        missing = df.isnull().sum()
        if missing.sum() == 0:
            st.info("No missing values in the train set.")
        else:
            st.dataframe(missing[missing > 0])

        st.subheader("Test set (data/test.csv)")
        test_df = load_test_data()
        if test_df is not None:
            st.caption(f"Test set has {len(test_df):,} rows and same features as train (no target).")
            st.dataframe(test_df.head(50), use_container_width=True)
        else:
            st.info("No data/test.csv found in the data folder.")

    with tab2:
        st.subheader("Data visualizations")
        # Use saved figures if available, else generate on the fly
        if os.path.exists(FIGURES_DIR):
            for name, fname in [
                ("Target distribution", "target_dist.png"),
                ("Age by Heart Disease", "age_by_target.png"),
                ("Feature correlation", "correlation.png"),
                ("ROC Curve (model evaluation)", "roc_curve.png"),
                ("Confusion Matrix", "confusion_matrix.png"),
            ]:
                path = os.path.join(FIGURES_DIR, fname)
                if os.path.exists(path):
                    st.markdown(f"**{name}**")
                    st.image(path, use_container_width=True)
        else:
            # Generate inline
            st.caption("Generating from train sample (run train_model.py to save figures).")
            fig, ax = plt.subplots(figsize=(6, 3))
            df[TARGET_COL].value_counts().plot(kind="bar", ax=ax, color=["#2ecc71", "#e74c3c"])
            ax.set_title("Heart Disease (Train sample)")
            st.pyplot(fig)
            plt.close()

            fig, ax = plt.subplots(figsize=(7, 3))
            for label in df[TARGET_COL].unique():
                subset = df[df[TARGET_COL] == label]["Age"]
                ax.hist(subset, bins=20, alpha=0.6, label=label)
            ax.set_title("Age by Heart Disease")
            ax.legend()
            st.pyplot(fig)
            plt.close()

            numeric = df.select_dtypes(include=[np.number])
            if len(numeric.columns) > 1:
                fig, ax = plt.subplots(figsize=(8, 6))
                sns.heatmap(numeric.corr(), annot=False, cmap="RdBu_r", center=0, ax=ax)
                ax.set_title("Feature correlation")
                st.pyplot(fig)
                plt.close()

    with tab3:
        model, encoder = load_model()
        if model is None or encoder is None:
            st.warning("Model not found. Run `python train_model.py` first to train and save the model.")
        else:
            st.subheader("Enter patient features")
            inputs = {}
            cols = st.columns(3)
            for i, (fname, lo, hi, default, step) in enumerate(FEATURES):
                with cols[i % 3]:
                    if step >= 1:
                        inputs[fname] = st.number_input(
                            fname, min_value=lo, max_value=hi, value=default, step=int(step)
                        )
                    else:
                        inputs[fname] = st.number_input(
                            fname, min_value=float(lo), max_value=float(hi),
                            value=float(default), step=step, format="%.1f"
                        )

            if st.button("Predict"):
                X = pd.DataFrame([inputs])
                X = X[list(inputs.keys())]
                pred_proba = model.predict_proba(X)[0]
                pred_label = model.predict(X)[0]
                pred_str = encoder.inverse_transform([pred_label])[0]
                proba_presence = pred_proba[1]

                st.subheader("Result")
                if pred_str == "Presence":
                    st.error(f"**Prediction: Heart Disease Presence** (probability: {proba_presence:.2%})")
                else:
                    st.success(f"**Prediction: Heart Disease Absence** (probability of Presence: {proba_presence:.2%})")
                st.progress(float(proba_presence))


if __name__ == "__main__":
    main()
