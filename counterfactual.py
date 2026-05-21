# =========================
# COUNTERFACTUAL ANALYSIS
# =========================

import pandas as pd
from scipy.io import arff
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
import dice_ml
from dice_ml import Dice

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
# 3. TARGET + FEATURES
# =========================

y = df["act_effort"]
X = df.drop("act_effort", axis=1)

# REMOVE USELESS COLUMNS
for col in ["recordnumber", "projectname"]:
    if col in X.columns:
        X = X.drop(col, axis=1)

# =========================
# 4. ENCODE DATA
# =========================

encoders = {}

for col in X.columns:
    if X[col].dtype == object:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        encoders[col] = le

# =========================
# 5. TRAIN MODEL
# =========================

model = RandomForestRegressor(random_state=42)
model.fit(X, y)

# =========================
# 6. PREPARE DiCE
# =========================

data_dice = dice_ml.Data(
    dataframe=pd.concat([X, y], axis=1),
    continuous_features=X.columns.tolist(),
    outcome_name='act_effort'
)

model_dice = dice_ml.Model(model=model, backend="sklearn", model_type='regressor')

dice = Dice(data_dice, model_dice)

# =========================
# 7. SELECT PROJECT
# =========================

query = X.iloc[[0]]

print("\nOriginal Project:")
print(query)

original_prediction = model.predict(query)[0]
print(f"\nOriginal Effort: {original_prediction:.2f}")

# =========================
# 8. GENERATE COUNTERFACTUALS
# =========================

cf = dice.generate_counterfactuals(
    query,
    total_CFs=3,
    desired_range=[0, original_prediction * 0.8]  # duam 20% më pak effort
)

# =========================
# 9. SHOW RESULTS
# =========================

print("\nRecommended Changes:")
cf.visualize_as_dataframe()