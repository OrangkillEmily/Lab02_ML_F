from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent


def stage_dir(run_id, stage):
    path = ROOT / "reports" / "figures" / str(run_id) / stage
    path.mkdir(parents=True, exist_ok=True)
    return path


def create_preprocessing_figures(run_id):
    data_dir = ROOT / "data" / "processed"
    X_train = pd.read_pickle(data_dir / "X_train.pkl")
    X_test = pd.read_pickle(data_dir / "X_test.pkl")
    y_train = pd.read_pickle(data_dir / "y_train.pkl")
    y_test = pd.read_pickle(data_dir / "y_test.pkl")
    out = stage_dir(run_id, "preprocessing")

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(["Train", "Test"], [len(X_train), len(X_test)])
    ax.set_title("Train/Test Sample Distribution")
    ax.set_ylabel("Number of rows")
    fig.tight_layout()
    fig.savefig(out / "train_test_distribution.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    means = X_train.mean(numeric_only=True).sort_values()
    means.tail(12).plot(kind="barh", ax=ax)
    ax.set_title("Feature Mean Overview (Train)")
    ax.set_xlabel("Mean value")
    fig.tight_layout()
    fig.savefig(out / "feature_mean_overview.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(["y_train", "y_test"], [y_train.mean(), y_test.mean()])
    ax.set_title("Mean of Log-transformed Target")
    ax.set_ylabel("Mean log1p(Purchase Amount)")
    fig.tight_layout()
    fig.savefig(out / "target_distribution_summary.png", dpi=150)
    plt.close(fig)


def create_training_figures(run_id):
    out = stage_dir(run_id, "training")
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    params = config.get("hyperparameters", {})
    model_names = ["Linear Regression", "Decision Tree", "Random Forest", "XGBoost"]
    labels, values = [], []
    for key, settings in params.items():
        labels.append(key.replace("_", " ").title())
        values.append(len(settings))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(labels, values)
    ax.set_title("Number of Configured Hyperparameters")
    ax.set_ylabel("Parameter count")
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(out / "training_configuration.png", dpi=150)
    plt.close(fig)

    model_files = [
        ROOT / "models" / "linear_regression.pkl",
        ROOT / "models" / "decision_tree.pkl",
        ROOT / "models" / "random_forest.pkl",
        ROOT / "models" / "xgboost.pkl"
    ]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(model_names, [p.exists() for p in model_files])
    ax.set_title("Trained Model Artifacts")
    ax.set_ylabel("Saved (1 = yes)")
    ax.set_ylim(0, 1.2)
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(out / "trained_models_overview.png", dpi=150)
    plt.close(fig)
