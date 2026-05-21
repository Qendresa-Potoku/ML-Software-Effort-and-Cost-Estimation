# =========================
# FINAL SOFTWARE EFFORT SYSTEM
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

# =========================
# 4. REMOVE NON-IMPORTANT FEATURES
# =========================

drop_cols = ["recordnumber", "projectname", "center", "year", "cat2", "forg"]

for col in drop_cols:
    if col in X.columns:
        X = X.drop(col, axis=1)

# =========================
# 5. ENCODE DATA
# =========================

encoders = {}

for col in X.columns:
    if X[col].dtype == object:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        encoders[col] = le

# =========================
# 6. TRAIN MODEL
# =========================

model = RandomForestRegressor(random_state=42)
model.fit(X, y)

# =========================
# 7. SETUP DiCE
# =========================

data_dice = dice_ml.Data(
    dataframe=pd.concat([X, y], axis=1),
    continuous_features=X.columns.tolist(),
    outcome_name='act_effort'
)

model_dice = dice_ml.Model(
    model=model,
    backend="sklearn",
    model_type='regressor'
)

dice = Dice(data_dice, model_dice)

# =========================
# 8. TEST WITH DATASET SAMPLE
# =========================

print("\n======================")
print("DATASET SAMPLE TEST")

query = X.iloc[[0]]

print("\nOriginal Project:")
print(query)

original_prediction = model.predict(query)[0]
print(f"\nOriginal Effort: {original_prediction:.2f}")

cf = dice.generate_counterfactuals(
    query,
    total_CFs=2,
    desired_range=[0, original_prediction * 0.8]
)

print("\nRecommended Changes:")
cf.visualize_as_dataframe()

# =========================
# 9. CUSTOM PROJECTS
# =========================

print("\n======================")
print("CUSTOM PROJECT TESTS")

custom_projects = [
    {
        "name": "Small Project",
        "data": {
            "mode": 2, "rely": 0, "data": 1, "cplx": 0,
            "time": 1, "stor": 1, "virt": 1, "turn": 1,
            "acap": 1, "aexp": 1, "pcap": 1, "vexp": 1,
            "lexp": 1, "modp": 0, "tool": 2, "sced": 1,
            "equivphyskloc": 5.0
        }
    },
    {
        "name": "Medium Project",
        "data": {
            "mode": 2, "rely": 1, "data": 1, "cplx": 2,
            "time": 2, "stor": 1, "virt": 1, "turn": 1,
            "acap": 1, "aexp": 1, "pcap": 1, "vexp": 1,
            "lexp": 1, "modp": 1, "tool": 2, "sced": 2,
            "equivphyskloc": 25.0
        }
    },
    {
        "name": "Large Complex Project",
        "data": {
            "mode": 2, "rely": 2, "data": 2, "cplx": 3,
            "time": 2, "stor": 2, "virt": 2, "turn": 2,
            "acap": 0, "aexp": 0, "pcap": 0, "vexp": 0,
            "lexp": 0, "modp": 0, "tool": 1, "sced": 2,
            "equivphyskloc": 60.0
        }
    }
]

# =========================
# 10. RUN CUSTOM TESTS
# =========================

for proj in custom_projects:

    print("\n======================")
    print(f"PROJECT: {proj['name']}")

    custom_df = pd.DataFrame([proj["data"]])

    pred = model.predict(custom_df)[0]
    print(f"Estimated Effort: {pred:.2f}")

    try:
        cf_custom = dice.generate_counterfactuals(
            custom_df,
            total_CFs=2,
            desired_range=[0, pred * 0.8]
        )

        print("\nRecommended Changes:")
        cf_custom.visualize_as_dataframe()

    except:
        print("\nNo meaningful reduction possible for this project.")

# =========================
# DONE
# =========================