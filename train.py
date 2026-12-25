"""Predict which telecom customers are likely to leave (churn)."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score, roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"

df = pd.read_csv(URL)
# TotalCharges is blank for brand-new customers
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
y = (df["Churn"] == "Yes").astype(int)
X = df.drop(columns=["customerID", "Churn"])

num = X.select_dtypes("number").columns.tolist()
cat = [c for c in X.columns if c not in num]
prep = ColumnTransformer([
    ("num", StandardScaler(), num),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

models = {
    "Baseline": DummyClassifier(strategy="prior"),
    "Logistic regression": LogisticRegression(max_iter=1000),
    "Random forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=42),
}

print(f"Rows: {len(df)}, churn rate: {y.mean():.1%}")
scores = {}
for name, model in models.items():
    pipe = make_pipeline(prep, model)
    scores[name] = cross_val_score(pipe, X_train, y_train, cv=5, scoring="roc_auc").mean()
    print(f"{name}: cross-validation ROC-AUC {scores[name]:.3f}")

# Pick the winner using training data only, then test it once
best = max(scores, key=scores.get)
pipe = make_pipeline(prep, models[best]).fit(X_train, y_train)
prob = pipe.predict_proba(X_test)[:, 1]
print(f"Best: {best}")
print(f"Test ROC-AUC: {roc_auc_score(y_test, prob):.3f}")
print(f"Test recall at 0.5: {recall_score(y_test, prob > 0.5):.1%}")
print(f"Test recall at 0.3: {recall_score(y_test, prob > 0.3):.1%}")
print(df.groupby("Contract")["Churn"].apply(lambda s: (s == "Yes").mean()))
