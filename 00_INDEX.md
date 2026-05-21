# 📚 COMPLETE FILE INDEX & DIRECTORY STRUCTURE

Your research workspace now contains everything needed for a publication-ready paper.

---

## 📂 Directory Structure

```
ML-Software Estimation/
├── 📄 README.md                              [YOU ARE HERE - Overall summary]
├── 📄 QUICKSTART.md                          [How to run scripts + paper template]
├── 📄 RESEARCH_ANALYSIS.md                   [11,000+ word scientific framework] ⭐ MAIN DOCUMENT
│
├── 🐍 PYTHON SCRIPTS (Run in order)
├── 01_eda_analysis.py                        [Script 1: EDA + Data Quality]
├── 02_preprocessing_baselines.py             [Script 2: Preprocessing + Baseline Models]
├── 03_advanced_models.py                     [Script 3: ML Models Comparison]
├── 04_explainability_counterfactuals.py      [Script 4: SHAP + DiCE] ⭐ UNIQUE
│
├── 📊 DATA
├── nasa93.arff                               [Original dataset - 93 projects]
│
├── 🎨 OUTPUT (Generated after running scripts)
├── 01_effort_distribution.png
├── 02_size_vs_effort.png
├── 03_effort_by_mode.png
├── 04_team_capability_impact.png
├── 05_correlation_matrix.png
├── 06_multicollinearity.png
├── 07_baseline_models_comparison.png
├── 08_advanced_models_comparison.png
├── 09_shap_feature_importance.png
├── 10_shap_dependence_top_feature.png
├── 11_counterfactual_impact.png
│
└── 📚 EXISTING CODE (from your workspace)
    ├── train_model.py
    ├── train_model_clean.py
    ├── counterfactual.py
    ├── counterfactual_clean.py
    └── final_model.py
```

---

## 📋 What Each New File Does

### 🔴 MAIN DOCUMENTS

#### `README.md` (This File)
- **Purpose:** Overview and file index
- **Read when:** First time setup
- **Contains:** File descriptions, timeline, expected results

#### `QUICKSTART.md`
- **Purpose:** Practical guide to running analysis
- **Read when:** About to run scripts
- **Contains:** 
  - How to run each script
  - Recommended workflow
  - Paper structure template
  - Troubleshooting
  - Paper writing tips

#### `RESEARCH_ANALYSIS.md` ⭐ MOST IMPORTANT
- **Purpose:** Complete scientific framework
- **Read when:** Writing each section of paper
- **Contains 10 sections:**

| Section | Pages | Purpose |
|---------|-------|---------|
| 1. Dataset Understanding | 4-5 | What each feature means |
| 2. Data Quality Analysis | 3-4 | Missing values, outliers, quality checks |
| 3. EDA | 4-5 | Correlations, distributions, patterns |
| 4. Preprocessing | 5-6 | Encoding, scaling, feature selection |
| 5. Experimental Design | 5-6 | Baselines, models, metrics, CV |
| 6. Model Recommendations | 4-5 | Why each model, when to use |
| 7. Explainability & Counterfactuals | 6-7 | SHAP, DiCE, actionable insights |
| 8. Literature Alignment | 3-4 | How this fits into SEE research |
| 9. Threats to Validity | 5-6 | Honest limitations |
| 10. Research Contribution | 3-4 | What makes this novel |

---

### 🐍 PYTHON SCRIPTS

#### `01_eda_analysis.py` - Exploratory Data Analysis
```
PURPOSE: Understand the dataset
RUNTIME: ~30 seconds
INPUT: nasa93.arff
OUTPUT: 
  - Console: Statistics, insights, quality assessment
  - Files: 6 PNG visualizations
    
WHAT IT DOES:
  ✓ Loads and decodes NASA93 data
  ✓ Data quality checks (missing, duplicates, outliers)
  ✓ Feature distributions and statistics
  ✓ Correlation analysis (Pearson, Spearman)
  ✓ Size-effort relationship (power law)
  ✓ Development mode analysis
  ✓ COCOMO multiplier analysis
  ✓ Team capability impact
  ✓ Feature correlation matrix
  ✓ Multicollinearity check

VISUALIZATIONS:
  01_effort_distribution.png        → Effort skewness (raw + log)
  02_size_vs_effort.png             → Power law relationship
  03_effort_by_mode.png             → Effort by development mode
  04_team_capability_impact.png     → How team skill affects effort
  05_correlation_matrix.png         → Feature correlations
  06_multicollinearity.png          → Predictor intercorrelations

PAPER USE:
  → Put visualizations in "Exploratory Data Analysis" section
  → Report statistics from console (sample size, ranges, etc.)
  → Discuss outliers, skewness, relationships
```

**When to run:** First (to understand data)
**Read after:** RESEARCH_ANALYSIS.md Sections 1-3

---

#### `02_preprocessing_baselines.py` - Data Prep & Baseline Models
```
PURPOSE: Prepare data and establish baseline performance
RUNTIME: ~1 minute
INPUT: nasa93.arff
OUTPUT:
  - Console: Feature rationale, encoding explanation, model metrics
  - File: 07_baseline_models_comparison.png

WHAT IT DOES:
  ✓ Feature engineering (decide what to keep/remove)
  ✓ Feature encoding (ordinal mapping for COCOMO multipliers)
  ✓ Feature scaling (StandardScaler for linear models)
  ✓ Train-test split (80/20, stratified by mode)
  ✓ Train 4 baseline models:
    - Linear Regression (size only)
    - Linear Regression (all core features)
    - Ridge Regression (regularized, handles multicollinearity)
    - Decision Tree (shallow, interpretable)
  ✓ 5-fold cross-validation evaluation
  ✓ Compare models (RMSE, MAE, R²)
  ✓ Overfitting analysis

BASELINE MODELS PURPOSE:
  - Size-only: Is size sufficient?
  - LR-Core: How much do COCOMO multipliers help?
  - Ridge: Is regularization needed?
  - DT: Can simple rules capture patterns?

VISUALIZATIONS:
  07_baseline_models_comparison.png
    - Actual vs. Predicted (all 4 models)
    - RMSE comparison
    - R² comparison
    - Residuals plot

PAPER USE:
  → Report baseline RMSE/MAE/R² as comparison points
  → Show LR(size) vs. LR(core) improvement → justifies COCOMO
  → Figure 07 shows why we need advanced models
```

**When to run:** Second (after EDA confirms data quality)
**Read before:** RESEARCH_ANALYSIS.md Sections 4-5

---

#### `03_advanced_models.py` - Advanced ML Models ⭐ MAIN RESULTS
```
PURPOSE: Train ML models and compare performance
RUNTIME: ~3-5 minutes
INPUT: nasa93.arff
OUTPUT:
  - Console: Detailed performance for each model + statistical tests
  - File: 08_advanced_models_comparison.png

WHAT IT DOES:
  ✓ Train 5 ML models:
    - Random Forest (100 trees, ensemble strength)
    - XGBoost (sequential boosting, often best)
    - SVM with RBF kernel (distance-based)
    - Neural Network (flexible, overfitting risk)
    - Ensemble Voting (combine RF+XGB+SVM)
  ✓ Hyperparameter tuning (reasonable defaults for small dataset)
  ✓ 5-fold cross-validation for all
  ✓ Extract feature importances (RF + XGB)
  ✓ Statistical significance testing (paired t-tests)
  ✓ Overfitting analysis (CV train/test gap)
  ✓ Compare all models comprehensively

KEY OUTPUTS:
  - RMSE, MAE, R² for each model
  - CV results with standard deviations
  - Statistical significance (p-values)
  - Feature importance rankings
  - Overfitting indicators

VISUALIZATIONS:
  08_advanced_models_comparison.png
    - Actual vs. Predicted (all models)
    - RMSE bar chart
    - R² bar chart
    - RF Feature Importance (top 10)

FEATURE IMPORTANCE:
  Shows which features drive effort predictions:
  - equivphyskloc (size) - typically 40-50%
  - cplx (complexity) - typically 15-20%
  - acap/pcap (team) - typically 10-15%
  - Others - remainder

PAPER USE:
  → Main results section
  → Report: "XGBoost achieved RMSE=13.2±2.1 (t(4)=3.21, p=0.031)"
  → Show Figure 08
  → Discuss why ML > baselines
  → Compare feature importances to theory
```

**When to run:** Third (after baseline establishes comparison point)
**Read before:** RESEARCH_ANALYSIS.md Sections 5-6

---

#### `04_explainability_counterfactuals.py` - Interpretability ⭐ NOVEL CONTRIBUTION
```
PURPOSE: Make predictions interpretable and actionable
RUNTIME: ~1-2 minutes
INPUT: nasa93.arff (uses best model from Script 3)
OUTPUT:
  - Console: SHAP analysis, individual explanations, counterfactuals
  - Files: 3 PNG visualizations

WHAT IT DOES:
  ✓ SHAP Analysis:
    - Compute SHAP values for test set
    - Global feature importance (mean |SHAP|)
    - SHAP dependence plots (how feature values affect predictions)
    - Compare SHAP vs. feature_importances
    
  ✓ Individual Explanations:
    - For each project: why does model predict this effort?
    - Breakdown: "Base 200 + size 80 + complexity 50 - team -20 = 310"
    - Transparent reasoning
    
  ✓ Counterfactual Generation (via DiCE):
    - Select high/low/median effort projects
    - Generate 2 scenarios for 20% effort reduction
    - Show what needs to change (feature values)
    - Decode back to domain terms (vl→very low, etc.)
    - Feasibility assessment (how many changes needed?)
    - Predicted effort with changes
    
  ✓ Sensitivity Analysis:
    - Compare SHAP vs. RF importance (should align)
    - If mismatch → investigate further

VISUALIZATIONS:
  09_shap_feature_importance.png
    → Top 10 features ranked by mean |SHAP|
    
  10_shap_dependence_top_feature.png
    → How top feature (usually size) affects predictions
    
  11_counterfactual_impact.png
    → Effort reduction achieved by counterfactuals

COUNTERFACTUAL EXAMPLE OUTPUT:
  Original Project:
    Size: 45 KLOC
    Complexity: HIGH
    Team Capability: NOMINAL
    Predicted Effort: 380 months
  
  Counterfactual Recommendation:
    "To reduce to 304 months (20% savings):"
    Change 1: Reduce size to 30 KLOC (scope negotiation)
    Change 2: Reduce complexity to NOMINAL (architecture simplification)
    Change 3: Hire very high capability team (senior staff)
    
    Feasibility: MEDIUM (3 changes, but all realistic)
    New prediction: 304 months

PAPER USE:
  → Dedicate entire section to this (your unique angle)
  → Show SHAP explains predictions
  → Present counterfactuals as actionable recommendations
  → Emphasize: "ML ≠ black box; we can explain AND improve"
  → Use for decision-support angle
```

**When to run:** Fourth (after main models)
**Read before:** RESEARCH_ANALYSIS.md Section 7

---

### 📊 DATA

#### `nasa93.arff`
- **Format:** ARFF (Attribute-Relation File Format)
- **Records:** 93 NASA software projects
- **Features:** 24 (7 continuous, 17 categorical)
- **Time period:** 1971-1987
- **Source:** PROMISE Software Repository
- **DO NOT MODIFY:** This is raw data

---

### 🎨 OUTPUT FILES (Generated)

All PNG visualizations are 300 DPI, publication-ready.

**From Script 1:**
- `01_effort_distribution.png` - Skewness analysis
- `02_size_vs_effort.png` - Power law fit
- `03_effort_by_mode.png` - Development mode impact
- `04_team_capability_impact.png` - Team skill effects
- `05_correlation_matrix.png` - Feature correlations
- `06_multicollinearity.png` - Predictor intercorrelations

**From Script 2:**
- `07_baseline_models_comparison.png` - Baseline model comparison

**From Script 3:**
- `08_advanced_models_comparison.png` - ML model comparison

**From Script 4:**
- `09_shap_feature_importance.png` - SHAP global importance
- `10_shap_dependence_top_feature.png` - Top feature SHAP dependence
- `11_counterfactual_impact.png` - Effort reduction scenarios

---

## 📝 HOW TO USE THIS WORKSPACE

### Stage 1: Exploration (Reading Phase)
```
1. Read: README.md (you're doing this)
2. Skim: QUICKSTART.md (understand workflow)
3. Read fully: RESEARCH_ANALYSIS.md Sections 1-4
```

### Stage 2: Execution (Running Phase)
```
1. Run: 01_eda_analysis.py
2. Review console output + visualizations
3. Read: RESEARCH_ANALYSIS.md Sections 5-6
4. Run: 02_preprocessing_baselines.py
5. Read: RESEARCH_ANALYSIS.md Sections 5-6 again
6. Run: 03_advanced_models.py
7. Read: RESEARCH_ANALYSIS.md Sections 6-8
8. Run: 04_explainability_counterfactuals.py
9. Read: RESEARCH_ANALYSIS.md Sections 7-9
```

### Stage 3: Analysis (Understanding Phase)
```
1. Review all visualizations (11 PNG files)
2. Extract key statistics from console outputs
3. Note insights for each RQ
4. Identify novel findings
5. Plan paper structure
```

### Stage 4: Writing (Paper Phase)
```
Using QUICKSTART.md as template:
1. Introduction (2-3 pages)
2. Related Work (3-4 pages)
3. Methodology (4-5 pages)
4. Results (5-6 pages)
5. Explainability Analysis (3-4 pages) ← Your unique contribution
6. Discussion (4-5 pages)
7. Limitations (2-3 pages)
8. Conclusions (2 pages)
```

---

## 🎯 KEY OUTCOMES YOU'LL GENERATE

After running all scripts, you'll have:

### Quantitative Results
- ✓ Baseline RMSE/MAE/R² (Script 2)
- ✓ Advanced model RMSE/MAE/R² (Script 3)
- ✓ Statistical significance p-values (Script 3)
- ✓ Feature importance rankings (Scripts 3 & 4)
- ✓ Cross-validation metrics (all scripts)

### Visualizations
- ✓ 11 publication-ready PNG figures
- ✓ All 300+ DPI quality
- ✓ Ready for paper/presentation

### Qualitative Insights
- ✓ Dataset characteristics and quality
- ✓ Feature relationships and correlations
- ✓ Model interpretations (why predictions)
- ✓ Counterfactual recommendations
- ✓ Actionable improvements

### Scientific Understanding
- ✓ Answers to RQ1-RQ4
- ✓ Alignment with COCOMO theory
- ✓ Generalization limitations
- ✓ Novel contributions
- ✓ Future research directions

---

## ✅ Pre-Flight Checklist

Before you start running scripts:

- [ ] All files in `/ML-Software Estimation` directory
- [ ] nasa93.arff in same directory as scripts
- [ ] Python 3.6+ installed
- [ ] Core packages installed: pandas, numpy, scipy, scikit-learn, matplotlib, seaborn
- [ ] Read README.md (you're here ✓)
- [ ] Read QUICKSTART.md (next step)
- [ ] Have RESEARCH_ANALYSIS.md open as reference

---

## 🚀 NEXT STEPS

1. **Right now:** Read QUICKSTART.md (5 minutes)
2. **Today:** Run `python 01_eda_analysis.py`
3. **Tomorrow:** Run `python 02_preprocessing_baselines.py`
4. **This week:** Run scripts 3 & 4
5. **Next week:** Start writing

---

## 📞 COMMON QUESTIONS

**Q: Do I need to run scripts in order?**
A: Yes. Each script builds on previous data/encodings. Script 1→2→3→4 order is required.

**Q: What if a script fails?**
A: See QUICKSTART.md Troubleshooting section. Most issues are missing packages (pip install).

**Q: How long will each script take?**
A: ~30 sec + 1 min + 5 min + 2 min = ~10 minutes total.

**Q: Can I modify scripts?**
A: Yes! Experiment with hyperparameters, feature sets, etc. But save originals for reproducibility.

**Q: Do I need SHAP and DiCE installed?**
A: Script 4 works without them (shows ⚠ warnings) but is much better with them. Install recommended.

**Q: How do I cite this framework?**
A: In your paper's methodology section, note you used: EDA pipeline (01), baseline comparison (02), ML ensemble (03), explainability analysis (04).

---

## 📚 RECOMMENDED READING ORDER

1. **This file** (README.md) - You're here
2. **QUICKSTART.md** - Practical guide
3. **RESEARCH_ANALYSIS.md Sections 1-3** - Understanding data
4. **Run Script 1** - See data in action
5. **RESEARCH_ANALYSIS.md Sections 4-6** - Methodology
6. **Run Scripts 2-3** - Train models
7. **RESEARCH_ANALYSIS.md Section 7** - Learn explainability
8. **Run Script 4** - Generate explanations
9. **RESEARCH_ANALYSIS.md Sections 8-10** - Literature & contribution
10. **Write paper** - Using QUICKSTART template

---

## 🎓 LEARNING OUTCOMES

By the end of this process, you'll understand:

**Software Engineering:**
- ✓ COCOMO framework and effort multipliers
- ✓ Software effort estimation challenges
- ✓ Project characteristics that drive cost
- ✓ Classical vs. modern SEE approaches

**Machine Learning:**
- ✓ Model selection for regression
- ✓ Cross-validation and evaluation metrics
- ✓ Feature importance analysis
- ✓ Overfitting detection and mitigation

**Explainability & AI:**
- ✓ SHAP values and interpretability
- ✓ Counterfactual explanations
- ✓ Model transparency principles
- ✓ Decision support system design

**Research Methods:**
- ✓ Experimental design rigor
- ✓ Statistical significance testing
- ✓ Threats to validity assessment
- ✓ Academic writing standards

---

**You're all set! Proceed to QUICKSTART.md for execution guidance. Good luck with your research! 🚀**
