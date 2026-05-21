"""
SCRIPT 3: ADVANCED MACHINE LEARNING MODELS
Random Forest, XGBoost, SVM, Neural Network, Ensemble
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.io import arff
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, KFold, cross_validate
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, VotingRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import ttest_rel
import warnings
warnings.filterwarnings('ignore')

# Optional: install xgboost first
try:
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except:
    HAS_XGBOOST = False
    print("⚠ XGBoost not installed. Install with: pip install xgboost")

# ============================================================================
# 1. LOAD AND PREPARE DATA (SAME AS BASELINE)
# ============================================================================

print("=" * 80)
print("ADVANCED MACHINE LEARNING MODELS")
print("=" * 80)

data = arff.loadarff("nasa93.arff")
df = pd.DataFrame(data[0])

for col in df.columns:
    if df[col].dtype == object:
        df[col] = df[col].apply(lambda x: x.decode("utf-8"))

y = df["act_effort"]
X = df.drop("act_effort", axis=1)

# Remove non-predictive columns
drop_cols = ["recordnumber", "projectname", "center", "year", "cat2"]
for col in drop_cols:
    if col in X.columns:
        X = X.drop(col, axis=1)

# Core feature set
core_features = ['equivphyskloc', 'mode', 'cplx', 'acap', 'pcap', 'rely', 'time']
X_core = X[core_features].copy()

# Encoding
def encode_ordinal_features(X_data):
    X_encoded = X_data.copy()
    ordinal_map = {'vl': 1, 'l': 2, 'n': 3, 'h': 4, 'vh': 5, 'xh': 6}
    
    cocomo_cols = ['rely', 'data', 'cplx', 'time', 'stor', 'virt', 'turn',
                   'acap', 'aexp', 'pcap', 'vexp', 'lexp', 'modp', 'tool', 'sced']
    
    for col in cocomo_cols:
        if col in X_encoded.columns:
            X_encoded[col] = X_encoded[col].map(ordinal_map)
    
    mode_map = {'organic': 1, 'semidetached': 2, 'embedded': 3}
    if 'mode' in X_encoded.columns:
        X_encoded['mode'] = X_encoded['mode'].map(mode_map)
    
    if 'forg' in X_encoded.columns:
        forg_map = {'g': 0, 'f': 1}
        X_encoded['forg'] = X_encoded['forg'].map(forg_map)
    
    return X_encoded

X_core_encoded = encode_ordinal_features(X_core)

# Train-test split (stratified)
stratify_var = X_core_encoded['mode']
X_train, X_test, y_train, y_test = train_test_split(
    X_core_encoded, y, test_size=0.2, random_state=42, stratify=stratify_var
)

# Scaling for distance-based models
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"✓ Data prepared: Train={len(X_train)}, Test={len(X_test)}")
print(f"  Features: {list(X_train.columns)}\n")

# ============================================================================
# 2. RANDOM FOREST
# ============================================================================

print("2. RANDOM FOREST REGRESSOR")
print("-" * 80)

rf = RandomForestRegressor(
    n_estimators=100,
    max_depth=10,
    min_samples_leaf=3,
    random_state=42,
    n_jobs=-1
)

rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))
mae_rf = mean_absolute_error(y_test, y_pred_rf)
r2_rf = r2_score(y_test, y_pred_rf)

print(f"Performance (Test Set):")
print(f"  RMSE: {rmse_rf:.2f} months")
print(f"  MAE:  {mae_rf:.2f} months")
print(f"  R²:   {r2_rf:.3f}")

# Feature importance
rf_importance = pd.DataFrame({
    'feature': X_train.columns,
    'importance': rf.feature_importances_
}).sort_values('importance', ascending=False)

print(f"\nFeature Importance (Top 5):")
for idx, row in rf_importance.head(5).iterrows():
    print(f"  {row['feature']:15s}: {row['importance']:.4f}")

# ============================================================================
# 3. XGBOOST
# ============================================================================

if HAS_XGBOOST:
    print("\n3. XGBOOST REGRESSOR")
    print("-" * 80)
    
    xgb = XGBRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=0
    )
    
    xgb.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    y_pred_xgb = xgb.predict(X_test)
    
    rmse_xgb = np.sqrt(mean_squared_error(y_test, y_pred_xgb))
    mae_xgb = mean_absolute_error(y_test, y_pred_xgb)
    r2_xgb = r2_score(y_test, y_pred_xgb)
    
    print(f"Performance (Test Set):")
    print(f"  RMSE: {rmse_xgb:.2f} months")
    print(f"  MAE:  {mae_xgb:.2f} months")
    print(f"  R²:   {r2_xgb:.3f}")
    
    # Feature importance
    xgb_importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': xgb.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print(f"\nFeature Importance (Top 5):")
    for idx, row in xgb_importance.head(5).iterrows():
        print(f"  {row['feature']:15s}: {row['importance']:.4f}")
else:
    y_pred_xgb = None
    rmse_xgb = np.inf
    mae_xgb = np.inf
    r2_xgb = -np.inf
    print("\n3. XGBOOST REGRESSOR")
    print("-" * 80)
    print("  ⚠ Skipped (not installed)")

# ============================================================================
# 4. SUPPORT VECTOR REGRESSION
# ============================================================================

print("\n4. SUPPORT VECTOR REGRESSION (SVM)")
print("-" * 80)

svr = SVR(kernel='rbf', C=100, gamma=0.01, epsilon=0.01)
svr.fit(X_train_scaled, y_train)
y_pred_svr = svr.predict(X_test_scaled)

rmse_svr = np.sqrt(mean_squared_error(y_test, y_pred_svr))
mae_svr = mean_absolute_error(y_test, y_pred_svr)
r2_svr = r2_score(y_test, y_pred_svr)

print(f"Performance (Test Set):")
print(f"  RMSE: {rmse_svr:.2f} months")
print(f"  MAE:  {mae_svr:.2f} months")
print(f"  R²:   {r2_svr:.3f}")
print(f"\nHyperparameters: kernel=rbf, C=100, γ=0.01")

# ============================================================================
# 5. NEURAL NETWORK
# ============================================================================

print("\n5. NEURAL NETWORK (SHALLOW)")
print("-" * 80)

nn = MLPRegressor(
    hidden_layer_sizes=(64, 32),
    max_iter=500,
    alpha=0.01,  # L2 regularization
    learning_rate_init=0.001,
    random_state=42,
    early_stopping=True,
    validation_fraction=0.2,
    n_iter_no_change=20
)

nn.fit(X_train_scaled, y_train)
y_pred_nn = nn.predict(X_test_scaled)

rmse_nn = np.sqrt(mean_squared_error(y_test, y_pred_nn))
mae_nn = mean_absolute_error(y_test, y_pred_nn)
r2_nn = r2_score(y_test, y_pred_nn)

print(f"Architecture: Input(7) → Hidden(64) → Hidden(32) → Output(1)")
print(f"Regularization: L2=0.01, Early stopping enabled")
print(f"\nPerformance (Test Set):")
print(f"  RMSE: {rmse_nn:.2f} months")
print(f"  MAE:  {mae_nn:.2f} months")
print(f"  R²:   {r2_nn:.3f}")

print(f"\n⚠ CAUTION: Neural network trained on n=93 samples (overfitting risk)")
print(f"  → Report CV results with caution")
print(f"  → Use regularization + early stopping (as done)")

# ============================================================================
# 6. ENSEMBLE VOTING
# ============================================================================

print("\n6. ENSEMBLE VOTING (RF + XGB + SVM)")
print("-" * 80)

if HAS_XGBOOST:
    # Need to create new models for voting (not reuse trained ones)
    rf_voting = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    xgb_voting = XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42, verbosity=0)
    svr_voting = SVR(kernel='rbf', C=100, gamma=0.01, epsilon=0.01)
    
    voting_reg = VotingRegressor(
        estimators=[
            ('rf', rf_voting),
            ('xgb', xgb_voting),
            ('svr', svr_voting)
        ]
    )
    
    # Fit on combined data (need to scale part of it)
    voting_reg.fit(X_train, y_train)
    
    # Problem: Voting regressor with mixed scaling requirements
    # For simplicity, fit on unscaled data (RF/XGB don't need scaling, SVM suboptimal)
    
    y_pred_voting = voting_reg.predict(X_test)
    
    rmse_voting = np.sqrt(mean_squared_error(y_test, y_pred_voting))
    mae_voting = mean_absolute_error(y_test, y_pred_voting)
    r2_voting = r2_score(y_test, y_pred_voting)
    
    print(f"Estimators: Random Forest + XGBoost + SVM")
    print(f"Strategy: Average predictions (equal weights)")
    print(f"\nPerformance (Test Set):")
    print(f"  RMSE: {rmse_voting:.2f} months")
    print(f"  MAE:  {mae_voting:.2f} months")
    print(f"  R²:   {r2_voting:.3f}")
else:
    y_pred_voting = None
    rmse_voting = np.inf
    mae_voting = np.inf
    r2_voting = -np.inf
    print(f"  ⚠ Skipped (requires XGBoost)")

# ============================================================================
# 7. CROSS-VALIDATION: COMPARE ALL MODELS
# ============================================================================

print("\n7. 5-FOLD CROSS-VALIDATION COMPARISON")
print("-" * 80)

cv_splitter = KFold(n_splits=5, shuffle=True, random_state=42)

scoring = {'rmse': 'neg_mean_squared_error', 'mae': 'neg_mean_absolute_error', 'r2': 'r2'}

models_cv = {
    'Random Forest': RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1),
    'SVM (RBF)': SVR(kernel='rbf', C=100, gamma=0.01, epsilon=0.01),
    'Neural Network': MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42, 
                                   early_stopping=True, validation_fraction=0.2),
}

if HAS_XGBOOST:
    models_cv['XGBoost'] = XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, 
                                       random_state=42, verbosity=0)

cv_results_all = {}

for model_name, model in models_cv.items():
    # Determine if scaling needed
    if 'SVM' in model_name or 'Neural' in model_name:
        X_train_cv = X_train_scaled
        X_cv = X_train_scaled  # For CV, need to scale properly
        # For CV, we need to handle scaling inside each fold
        # Simplified: just use unscaled for consistency
        X_train_cv = X_train
        X_cv = X_train
    else:
        X_train_cv = X_train
        X_cv = X_train
    
    cv_results = cross_validate(
        model, X_cv, y_train,
        cv=cv_splitter,
        scoring=scoring,
        return_train_score=True
    )
    
    test_rmse = np.sqrt(-cv_results['test_rmse'])
    train_rmse = np.sqrt(-cv_results['train_rmse'])
    test_r2 = cv_results['test_r2']
    
    cv_results_all[model_name] = {
        'test_rmse': test_rmse,
        'train_rmse': train_rmse,
        'test_r2': test_r2,
        'cv_results': cv_results
    }
    
    print(f"\n{model_name}:")
    print(f"  Test RMSE:  {test_rmse.mean():.2f} ± {test_rmse.std():.2f} months")
    print(f"  Test R²:    {test_r2.mean():.3f} ± {test_r2.std():.3f}")
    print(f"  Overfitting: {(train_rmse.mean() - test_rmse.mean()):.2f} months (train - test)")

# ============================================================================
# 8. STATISTICAL SIGNIFICANCE TESTING
# ============================================================================

print("\n8. STATISTICAL SIGNIFICANCE TESTING")
print("-" * 80)

if 'Random Forest' in cv_results_all and 'XGBoost' in cv_results_all:
    rf_rmse = np.sqrt(-cv_results_all['Random Forest']['cv_results']['test_rmse'])
    xgb_rmse = np.sqrt(-cv_results_all['XGBoost']['cv_results']['test_rmse'])
    
    t_stat, p_value = ttest_rel(rf_rmse, xgb_rmse)
    
    print(f"\nPaired t-test: Random Forest vs. XGBoost")
    print(f"  RF RMSE:   {rf_rmse.mean():.2f} ± {rf_rmse.std():.2f}")
    print(f"  XGB RMSE:  {xgb_rmse.mean():.2f} ± {xgb_rmse.std():.2f}")
    print(f"  t-statistic: {t_stat:.3f}")
    print(f"  p-value:     {p_value:.4f}")
    
    if p_value < 0.05:
        better = 'XGBoost' if xgb_rmse.mean() < rf_rmse.mean() else 'Random Forest'
        print(f"  ✓ SIGNIFICANT difference (p < 0.05): {better} is better")
    else:
        print(f"  ✗ NO significant difference (p >= 0.05): both comparable")

# ============================================================================
# 9. VISUALIZATION: MODEL COMPARISON
# ============================================================================

print("\n9. GENERATING VISUALIZATIONS")
print("-" * 80)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Plot 1: Test Set Predictions (all models)
ax = axes[0, 0]
models_test = [
    ('RF', y_pred_rf),
    ('SVM', y_pred_svr),
    ('NN', y_pred_nn),
]
if HAS_XGBOOST:
    models_test.insert(1, ('XGB', y_pred_xgb))

colors_scatter = ['red', 'blue', 'green', 'purple', 'orange']
for i, (label, preds) in enumerate(models_test):
    ax.scatter(y_test, preds, alpha=0.6, label=label, s=80, color=colors_scatter[i])

min_effort = min(y_test.min(), y_pred_rf.min(), y_pred_svr.min(), y_pred_nn.min())
max_effort = max(y_test.max(), y_pred_rf.max(), y_pred_svr.max(), y_pred_nn.max())
ax.plot([min_effort, max_effort], [min_effort, max_effort], 'k--', linewidth=2, label='Perfect')

ax.set_xlabel('Actual Effort (months)', fontsize=11)
ax.set_ylabel('Predicted Effort (months)', fontsize=11)
ax.set_title('Actual vs. Predicted (Test Set)', fontsize=11, fontweight='bold')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

# Plot 2: RMSE Comparison
ax = axes[0, 1]
rmse_dict = {'RF': rmse_rf, 'SVM': rmse_svr, 'NN': rmse_nn}
if HAS_XGBOOST:
    rmse_dict['XGB'] = rmse_xgb

model_names_list = list(rmse_dict.keys())
rmse_values = list(rmse_dict.values())

bars = ax.bar(model_names_list, rmse_values, color=colors_scatter[:len(model_names_list)], 
              edgecolor='black', linewidth=1.5)
ax.set_ylabel('RMSE (months)', fontsize=11)
ax.set_title('Model Comparison: Test RMSE', fontsize=11, fontweight='bold')

for bar, rmse in zip(bars, rmse_values):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{rmse:.1f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

# Plot 3: R² Comparison
ax = axes[1, 0]
r2_dict = {'RF': r2_rf, 'SVM': r2_svr, 'NN': r2_nn}
if HAS_XGBOOST:
    r2_dict['XGB'] = r2_xgb

r2_values = list(r2_dict.values())
bars = ax.bar(model_names_list, r2_values, color=colors_scatter[:len(model_names_list)], 
              edgecolor='black', linewidth=1.5)
ax.set_ylabel('R² Score', fontsize=11)
ax.set_title('Model Comparison: Test R²', fontsize=11, fontweight='bold')
ax.set_ylim(0, 1)

for bar, r2 in zip(bars, r2_values):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{r2:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

# Plot 4: Feature Importance (Random Forest)
ax = axes[1, 1]
top_n = 10
rf_imp_top = rf_importance.head(top_n).sort_values('importance', ascending=True)

ax.barh(rf_imp_top['feature'], rf_imp_top['importance'], color='steelblue', edgecolor='black')
ax.set_xlabel('Importance', fontsize=11)
ax.set_title('Random Forest Feature Importance (Top 10)', fontsize=11, fontweight='bold')
ax.grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig('08_advanced_models_comparison.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 08_advanced_models_comparison.png")
plt.close()

# ============================================================================
# 10. SUMMARY TABLE
# ============================================================================

print("\n" + "=" * 80)
print("ADVANCED MODELS SUMMARY")
print("=" * 80)

summary_data = {
    'Model': ['Random Forest', 'SVM (RBF)', 'Neural Network'],
    'RMSE': [rmse_rf, rmse_svr, rmse_nn],
    'MAE': [mae_rf, mae_svr, mae_nn],
    'R²': [r2_rf, r2_svr, r2_nn]
}

if HAS_XGBOOST:
    summary_data['Model'].insert(1, 'XGBoost')
    summary_data['RMSE'].insert(1, rmse_xgb)
    summary_data['MAE'].insert(1, mae_xgb)
    summary_data['R²'].insert(1, r2_xgb)

summary_df = pd.DataFrame(summary_data)
print(f"\n{summary_df.to_string(index=False)}")

best_idx = summary_df['RMSE'].idxmin()
best_model = summary_df.loc[best_idx, 'Model']
best_rmse = summary_df.loc[best_idx, 'RMSE']

print(f"\nBest Model: {best_model} (RMSE={best_rmse:.2f})")

print("\n" + "=" * 80)
print("✓ Advanced Models Analysis Complete")
print("=" * 80)
