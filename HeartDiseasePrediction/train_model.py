"""
Train on data/train.csv with multiple ML models; pick the best by ROC AUC.
Evaluate on a holdout split, then predict on data/test.csv.
Saves best model, encoder, figures, and test submission.
"""
import os
import argparse
import pandas as pd
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
TRAIN_PATH = os.path.join(DATA_DIR, "train.csv")
TEST_PATH = os.path.join(DATA_DIR, "test.csv")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "heart_disease_model.pkl")
ENCODER_PATH = os.path.join(os.path.dirname(__file__), "label_encoder.pkl")
FIGURES_DIR = os.path.join(os.path.dirname(__file__), "figures")
TEST_PREDICTIONS_PATH = os.path.join(DATA_DIR, "test_predictions.csv")
TEST_SUBMISSION_PATH = os.path.join(DATA_DIR, "test_submission.csv")

TARGET_COL = "Heart Disease"
ID_COL = "id"

# Scoring metric for model selection
SCORING = "roc_auc"
CV_FOLDS = 3


def get_models():
    """Return list of (name, pipeline, param_grid) for model comparison."""
    return [
        (
            "Logistic Regression",
            Pipeline([
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(random_state=42, max_iter=1000)),
            ]),
            {"model__C": [0.1, 1.0, 10.0], "model__solver": ["lbfgs"]},
        ),
        (
            "Random Forest",
            Pipeline([
                ("scaler", StandardScaler()),
                ("model", RandomForestClassifier(random_state=42)),
            ]),
            {
                "model__n_estimators": [100, 200],
                "model__max_depth": [None, 10, 20],
                "model__min_samples_split": [2, 5],
            },
        ),
        (
            "Gradient Boosting",
            Pipeline([
                ("scaler", StandardScaler()),
                ("model", GradientBoostingClassifier(random_state=42)),
            ]),
            {
                "model__n_estimators": [50, 100],
                "model__max_depth": [3, 5],
                "model__learning_rate": [0.05, 0.1],
            },
        ),
        (
            "SVC",
            Pipeline([
                ("scaler", StandardScaler()),
                ("model", SVC(probability=True, random_state=42)),
            ]),
            {"model__C": [0.1, 1.0], "model__kernel": ["rbf"], "model__gamma": ["scale"]},
        ),
        (
            "K-Nearest Neighbors",
            Pipeline([
                ("scaler", StandardScaler()),
                ("model", KNeighborsClassifier()),
            ]),
            {"model__n_neighbors": [5, 15, 25], "model__weights": ["uniform", "distance"]},
        ),
    ]


def select_best_model(X_train, y_train):
    """Compare models with cross-validation and return the best pipeline (fitted with best params)."""
    models = get_models()
    best_name = None
    best_estimator = None
    best_score = -np.inf
    results = []

    for name, pipeline, param_grid in models:
        print(f"\n--- {name} ---")
        grid = GridSearchCV(
            pipeline, param_grid, cv=CV_FOLDS, scoring=SCORING, n_jobs=-1
        )
        grid.fit(X_train, y_train)
        score = grid.best_score_
        results.append((name, score, grid.best_params_))
        print(f"  Best CV {SCORING}: {score:.4f}")
        if score > best_score:
            best_score = score
            best_name = name
            best_estimator = grid.best_estimator_

    print("\n--- Model comparison ---")
    for name, score, params in results:
        marker = " * BEST" if name == best_name else ""
        print(f"  {name}: {score:.4f}{marker}")
    print(f"\nSelected: {best_name} (CV {SCORING}={best_score:.4f})")
    return best_estimator, best_name


def load_and_prepare(sample_size=None):
    """Load train.csv, drop id, encode target. Optionally sample rows."""
    df = pd.read_csv(TRAIN_PATH)
    if ID_COL in df.columns:
        df = df.drop(ID_COL, axis=1)
    if sample_size and len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42)
    le = LabelEncoder()
    df[TARGET_COL] = le.fit_transform(df[TARGET_COL])
    return df, le


def save_training_figures(X_train, y_train, y_test, y_pred, y_prob, le):
    """Generate and save EDA and evaluation figures for use in app."""
    os.makedirs(FIGURES_DIR, exist_ok=True)

    # Sample for heavy plots if needed
    train_df = X_train.copy()
    train_df[TARGET_COL] = le.inverse_transform(y_train)
    sample = train_df.sample(n=min(10000, len(train_df)), random_state=42)

    # 1. Target distribution
    fig, ax = plt.subplots(figsize=(6, 4))
    target_counts = train_df[TARGET_COL].value_counts()
    target_counts.plot(kind="bar", ax=ax, color=["#2ecc71", "#e74c3c"])
    ax.set_title("Heart Disease (Train Set)")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "target_dist.png"), dpi=120, bbox_inches="tight")
    plt.close()

    # 2. Age distribution by target
    fig, ax = plt.subplots(figsize=(7, 4))
    for label in sample[TARGET_COL].unique():
        subset = sample[sample[TARGET_COL] == label]["Age"]
        ax.hist(subset, bins=25, alpha=0.6, label=label)
    ax.set_title("Age distribution by Heart Disease")
    ax.set_xlabel("Age")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "age_by_target.png"), dpi=120, bbox_inches="tight")
    plt.close()

    # 3. Correlation heatmap (numeric columns only)
    numeric = train_df.select_dtypes(include=[np.number])
    if len(numeric.columns) > 1:
        corr = numeric.corr()
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(corr, annot=False, cmap="RdBu_r", center=0, ax=ax, fmt=".2f")
        ax.set_title("Feature correlation (train sample)")
        plt.tight_layout()
        plt.savefig(os.path.join(FIGURES_DIR, "correlation.png"), dpi=120, bbox_inches="tight")
        plt.close()

    # 4. ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, color="#3498db", lw=2)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve (Test Set)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "roc_curve.png"), dpi=120, bbox_inches="tight")
    plt.close()

    # 5. Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Absence", "Presence"],
                yticklabels=["Absence", "Presence"])
    ax.set_ylabel("True")
    ax.set_xlabel("Predicted")
    ax.set_title("Confusion Matrix (Test Set)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "confusion_matrix.png"), dpi=120, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Train Heart Disease model")
    parser.add_argument("--sample", type=int, default=None, help="Use N rows for faster training")
    args = parser.parse_args()

    print("Loading data from", TRAIN_PATH)
    df, le = load_and_prepare(sample_size=args.sample)
    if args.sample:
        print(f"Using sample of {len(df):,} rows")

    X = df.drop(TARGET_COL, axis=1)
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Comparing models (GridSearchCV with ROC AUC)...")
    best_model, best_name = select_best_model(X_train, y_train)

    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    print("\n--- Evaluation of best model on holdout test set ---")
    print("Best model:", best_name)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("ROC AUC:", roc_auc_score(y_test, y_prob))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

    # Save figures (use train data for EDA, test for ROC/CM)
    print("\nSaving figures to", FIGURES_DIR)
    save_training_figures(X_train, y_train, y_test, y_pred, y_prob, le)

    joblib.dump(best_model, MODEL_PATH)
    joblib.dump(le, ENCODER_PATH)
    print("\nModel saved to", MODEL_PATH, f"({best_name})")
    print("Label encoder saved to", ENCODER_PATH)

    # Predict on test set (data/test.csv) and save submission (same format as sample_submission.csv)
    # 0 = no heart disease (Absence), 1 = heart disease (Presence)
    if os.path.exists(TEST_PATH):
        print("\nLoading test set from", TEST_PATH)
        test_df = pd.read_csv(TEST_PATH)
        test_ids = test_df[ID_COL].copy()
        X_test_file = test_df.drop(ID_COL, axis=1)
        preds_encoded = best_model.predict(X_test_file)  # already 0/1 from label encoder
        out = pd.DataFrame({ID_COL: test_ids, TARGET_COL: preds_encoded.astype(int)})
        out.to_csv(TEST_SUBMISSION_PATH, index=False)
        print("Test submission saved to", TEST_SUBMISSION_PATH, "(0=no heart disease, 1=heart disease)")
    else:
        print("\nNo data/test.csv found; skipping test submission.")


if __name__ == "__main__":
    main()
