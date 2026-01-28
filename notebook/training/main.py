import pandas as pd

from models.logistic_regression_model import get_model as lr_model
from models.decision_tree_model import get_model as dt_model
from models.random_forest_model import get_model as rf_model
from models.gradient_boosting_model import get_model as gb_model
from models.mlp_model import get_model as mlp_model

from evaluation import evaluate_model

# =========================
# Load data
# =========================
X_train = pd.read_csv(
    r"D:\projects\graduation_project_depi_heart_disease_attack\notebook\data\X_train_final.csv"
)

y_train = pd.read_csv(
    r"D:\projects\graduation_project_depi_heart_disease_attack\notebook\data\y_train_final.csv"
).squeeze()

X_test = pd.read_csv(
    r"D:\projects\graduation_project_depi_heart_disease_attack\notebook\data\X_test_final.csv"
)

y_test = pd.read_csv(
    r"D:\projects\graduation_project_depi_heart_disease_attack\notebook\data\y_test_final.csv"
).squeeze()

# =========================
# Models
# =========================
models = {
    "Logistic Regression": lr_model(),
    "Decision Tree": dt_model(),
    "Random Forest": rf_model(),
    "Gradient Boosting": gb_model(),
    "MLP": mlp_model()
}

# =========================
# Train & Evaluate
# =========================
for name, model in models.items():
    print(f"\n{'='*60}")
    print(f"🔹 Training {name}")
    print('='*60)

    model.fit(X_train, y_train)
    metrics = evaluate_model(model, X_test, y_test)

    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")
