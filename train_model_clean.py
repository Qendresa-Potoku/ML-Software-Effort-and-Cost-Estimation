# =========================
# CLEAN SOFTWARE EFFORT MODEL
# =========================

import pandas as pd
from scipy.io import arff
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

# =========================
# 1. LOAD DATASET
# =========================

data = arff.loadarff("nasa93.arff")
df = pd.DataFrame(data[0])

# =========================
# 2. FIX BYTE STRINGS
# =========================

for col in df.columns:
    if df[col].dtype == object:
        df[col] = df[col].apply(lambda x: x.decode("utf-8"))

# =========================
# 3. DEFINE TARGET + FEATURES
# =========================

y = df["act_effort"]
X = df.drop("act_effort", axis=1)

# =========================
# 4. REMOVE NON-IMPORTANT FEATURES
# =========================

drop_cols = ["recordnumber", "projectname", "center", "year", "cat2", "forg"]

for col in drop_cols:
    if col in X.columns:
        X = X.drop(col, axis=1)

print("\nRemaining features:")
print(X.columns)

# =========================
# 5. ENCODE CATEGORICAL DATA
# =========================

encoders = {}

for col in X.columns:
    if X[col].dtype == object:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        encoders[col] = le

# =========================
# 6. SPLIT DATA
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# 7. TRAIN MODEL
# =========================

model = RandomForestRegressor(random_state=42)
model.fit(X_train, y_train)

# =========================
# 8. EVALUATE MODEL
# =========================

y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)

print("\nModel trained successfully!")
print(f"MAE (error): {mae:.2f}")

# =========================
# 9. TEST SAMPLE
# =========================

sample = X.iloc[[0]]
prediction = model.predict(sample)[0]

print("\nSample prediction:")
print(f"Predicted effort: {prediction:.2f}")

# =========================
# DONE
# =========================