import time  # Built into Python — gives us a stopwatch (no install needed)
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

# Load scikit-learn's built-in Breast Cancer dataset as neat pandas tables
# Dataset size: 569 rows (samples) and 30 numeric columns (measurements)
data = load_breast_cancer(as_frame=True)
X = data.data    # 30 numeric input measurements (clues)
y = data.target  # Answers: 0 = malignant (212, ~37%), 1 = benign (357, ~63%)

# Split into 80% training (455 rows) and 20% hidden test (114 rows)
# - random_state=42 fixes the shuffle so you get the same split every run
# - stratify=y keeps the benign/malignant ratio (~63% / ~37%) very close
#   in both the training set and the test set
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# --- Model 1: Logistic Regression (with scaling) ---
# StandardScaler puts all 30 columns on the same scale (average 0, std 1)
# so mean area (>1000) doesn't dwarf mean radius (~18-21)
lr_model = make_pipeline(
    StandardScaler(),
    LogisticRegression()
)
start = time.perf_counter()                # Press "start" on stopwatch
lr_model.fit(X_train, y_train)
lr_ms = (time.perf_counter() - start) * 1000  # Stop, subtract, convert sec -> ms
lr_score = lr_model.score(X_test, y_test)
print("Logistic Regression | Accuracy:", round(lr_score, 3), "| Time (ms):", round(lr_ms, 1))

# --- Model 2: Random Forest (parallel trees, no scaling needed) ---
# Builds 100 independent decision trees side by side and combines them.
# No StandardScaler needed because trees split one column at a time.
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
start = time.perf_counter()
rf_model.fit(X_train, y_train)
rf_ms = (time.perf_counter() - start) * 1000
rf_score = rf_model.score(X_test, y_test)
print("Random Forest       | Accuracy:", round(rf_score, 3), "| Time (ms):", round(rf_ms, 1))

# --- Model 3: XGBoost (sequential trees, no scaling needed) ---
# Builds 100 trees one after another, so each new tree focuses on fixing
# the mistakes made by the earlier ones.
xgb_model = XGBClassifier(n_estimators=100, random_state=42)
start = time.perf_counter()
xgb_model.fit(X_train, y_train)
xgb_ms = (time.perf_counter() - start) * 1000
xgb_score = xgb_model.score(X_test, y_test)
print("XGBoost             | Accuracy:", round(xgb_score, 3), "| Time (ms):", round(xgb_ms, 1))