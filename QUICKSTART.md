# QUICK START GUIDE: Running Your Research Analysis

## Overview

You now have **comprehensive research infrastructure** for your paper on ML-based Software Effort Estimation. This includes:

1. **RESEARCH_ANALYSIS.md** - Full 11,000+ word scientific framework (the main document)
2. **4 Python scripts** - Executable analysis pipeline
3. **This guide** - How to run everything

---

## What You Have

### Main Document: `RESEARCH_ANALYSIS.md`

This is your **complete research guide** structured as:

1. **Section 1:** Dataset Understanding (24 features explained, target variable analysis)
2. **Section 2:** Data Quality (missing values, outliers, distributions)
3. **Section 3:** Exploratory Data Analysis (correlations, relationships, patterns)
4. **Section 4:** Preprocessing (encoding, scaling, feature selection)
5. **Section 5:** Experimental Design (hypotheses, baseline models, metrics)
6. **Section 6:** Model Recommendations (which ML models for this dataset)
7. **Section 7:** Explainability & Counterfactuals (SHAP, DiCE, actionable insights)
8. **Section 8:** Literature Alignment (how this fits into SEE research)
9. **Section 9:** Threats to Validity (honest limitations)
10. **Section 10:** Research Contribution (what makes this novel)

**How to use:** Read this document as you write your paper. It provides:
- Complete explanations of what each analysis does and why
- Code examples and interpretation guidance
- Literature context
- Limitations and caveats
- Paper writing templates

### Python Scripts: The Analysis Pipeline

Run these scripts **in order** to reproduce all analyses:

#### Script 1: `01_eda_analysis.py` - Exploratory Data Analysis
**What it does:**
- Loads NASA93 dataset
- Data quality checks (missing, duplicates, outliers)
- Statistical summaries
- Feature distributions
- Correlations with effort
- Team capability impact analysis
- Generates 6 PNG visualizations

**Run:** 
```powershell
python 01_eda_analysis.py
```

**Output:**
- Console: Statistics and insights
- Files: `01_effort_distribution.png` through `06_multicollinearity.png`

**Time:** ~30 seconds

**Paper use:** Put these visualizations in your "Exploratory Data Analysis" section

---

#### Script 2: `02_preprocessing_baselines.py` - Data Preparation & Baseline Models
**What it does:**
- Preprocessing: Encoding, scaling, train-test split
- Trains 4 baseline models:
  - Linear Regression (size only)
  - Linear Regression (all core features)
  - Ridge Regression (regularized)
  - Decision Tree (shallow)
- Cross-validation evaluation (5-fold)
- Generates comparison visualizations

**Run:**
```powershell
python 02_preprocessing_baselines.py
```

**Output:**
- Console: Detailed model comparison with statistics
- File: `07_baseline_models_comparison.png`

**Time:** ~1 minute

**Paper use:** 
- Use metrics for "Baseline Models" section
- Figure shows feature coefficients + residuals
- Justifies moving to advanced ML models

---

#### Script 3: `03_advanced_models.py` - Machine Learning Models
**What it does:**
- Trains advanced models:
  - Random Forest
  - XGBoost (if installed)
  - Support Vector Regression (SVM)
  - Neural Network
  - Ensemble Voting
- Cross-validation for all
- Statistical significance testing
- Feature importance analysis
- Comprehensive model comparison

**Run:**
```powershell
python 03_advanced_models.py
```

**Output:**
- Console: Model performance + statistical tests
- File: `08_advanced_models_comparison.png`

**Time:** ~3-5 minutes

**Paper use:**
- Main results section
- Shows ML outperforms baselines
- Statistical tests for significance claims
- Feature importance ranking

---

#### Script 4: `04_explainability_counterfactuals.py` - Interpretability Analysis
**What it does:**
- SHAP feature importance (if installed)
- SHAP dependence plots
- Individual prediction explanations
- DiCE counterfactual generation (if installed)
- Counterfactual feasibility assessment
- Actionable recommendations

**Run:**
```powershell
python 04_explainability_counterfactuals.py
```

**Optional dependencies** (make analysis richer if you install them):
```powershell
pip install shap
pip install dice-ml
```

**Output:**
- Console: Detailed explanations + counterfactuals
- Files: `09_shap_*.png`, `10_shap_*.png`, `11_counterfactual_*.png`

**Time:** ~1-2 minutes (faster without SHAP/DiCE)

**Paper use:**
- **Unique contribution**: Counterfactual recommendations
- Show: "To reduce effort by 20%, change X from A to B"
- Actionable insights for practitioners

---

## Recommended Workflow

### Step 1: Run EDA (Understand Data)
```powershell
cd "c:\Users\W11\OneDrive\Desktop\Master\Semestri 2\Metodologjite hulumtuese\ML-Software Estimation"
python 01_eda_analysis.py
```

Review the console output and visualizations. Make notes on:
- What features are most important?
- Are there outliers/quality issues?
- Is the dataset suitable for your models?

### Step 2: Read RESEARCH_ANALYSIS.md Sections 1-4

Now that you've seen the data, read the theory:
- Dataset Understanding → explains what each feature means
- Data Quality → validation of what you found
- EDA → interpretation guidelines
- Preprocessing → decisions about encoding/scaling

### Step 3: Run Preprocessing & Baselines
```powershell
python 02_preprocessing_baselines.py
```

This establishes:
- How much improvement do we get by adding COCOMO features?
- What's the baseline performance (linear models)?

### Step 4: Read Sections 5-6 (Experimental Design & Models)

Understand:
- Why each model was chosen
- What evaluation metrics matter
- How to interpret cross-validation results

### Step 5: Run Advanced Models
```powershell
python 03_advanced_models.py
```

This is your **main results**:
- Do RF/XGB significantly outperform baselines?
- Which model is best?
- What are the feature importances?

### Step 6: Read Section 7 (Explainability)

Before running script 4, understand:
- What is SHAP and why use it?
- What are counterfactuals?
- How to interpret them for practitioners?

### Step 7: Run Explainability Analysis
```powershell
python 04_explainability_counterfactuals.py
```

This gives you **novel insights**:
- Why does each project need predicted effort?
- What changes would reduce effort?
- Are these recommendations feasible?

### Step 8: Read Sections 8-10 (Literature & Contribution)

Now synthesize:
- How does this compare to literature?
- What's truly novel in your work?
- What are honest limitations?

---

## Paper Structure Template

Use this template + the analysis results:

### 1. Introduction (2-3 pages)
- Software effort estimation importance
- ML opportunity vs. interpretability challenge
- Your research questions (RQ1-RQ4 in document)

### 2. Related Work (3-4 pages)
- COCOMO and classical SEE
- ML for SEE (recent papers)
- Explainable AI (SHAP, counterfactuals)
- **Use document Section 8 for literature alignment**

### 3. Dataset & Methodology (4-5 pages)
- NASA93 description + features
- **Use document Section 1 for complete feature description**
- Data quality + EDA
- **Use document Section 2-3 + Script 1 visualizations**
- Preprocessing rationale
- **Use document Section 4**
- Experimental design (models, metrics, CV)
- **Use document Section 5**

### 4. Results (5-6 pages)
- Baseline model performance (Script 2)
- Advanced model comparison (Script 3)
- Statistical significance testing
- Feature importance analysis
- **Use Figure 08_advanced_models_comparison.png**

### 5. Explainability Analysis (3-4 pages)
- SHAP feature importance
- Individual prediction explanations
- Counterfactual scenarios
- Actionable recommendations
- **Use Figures 09, 10, 11 from Script 4**
- **THIS IS YOUR NOVEL CONTRIBUTION**

### 6. Discussion (4-5 pages)
- How results answer RQ1-RQ4
- Alignment with COCOMO theory
- Practical implications
- Comparison to literature

### 7. Limitations (2-3 pages)
- **Use document Section 9 extensively**
- Be honest about threats to validity
- Generalization concerns
- Data age/domain specificity

### 8. Conclusions & Future Work (2 pages)
- Key findings
- Suggested improvements
- Next research directions

---

## Important Installation Notes

### Required (should work out of box):
```
pandas, numpy, scipy, scikit-learn, matplotlib, seaborn
```

### Optional but Strongly Recommended (enhance Script 4):
```powershell
pip install shap
pip install dice-ml
pip install xgboost
```

If you have issues:
- For SHAP: `pip install --upgrade shap`
- For DiCE: May need `pip install scikit-learn xgboost` first
- For XGBoost: `pip install xgboost`

The scripts will still run without these (show ⚠ warnings), but you'll miss key visualizations.

---

## Key Insights to Extract

As you run these analyses, note:

### From Script 1 (EDA):
- [ ] What's the effort range? (e.g., 7-1458 months)
- [ ] Is effort right-skewed? (yes, log transform helps)
- [ ] What's the strongest correlation? (size? capability?)
- [ ] Are there multicollinearity issues?

### From Script 2 (Baselines):
- [ ] Does size-only model suffice? (probably not)
- [ ] How much do COCOMO features help? (e.g., 30% improvement)
- [ ] Is regularization (Ridge) needed? (check if helps)
- [ ] Why use tree models? (capture non-linearity)

### From Script 3 (Advanced):
- [ ] Which model wins? (likely XGB or RF)
- [ ] How much better vs. baselines? (is it significant?)
- [ ] Top 3 features ranked how?
- [ ] Are there overfitting signs? (CV train/test gap)

### From Script 4 (Explainability):
- [ ] SHAP agrees with feature_importances? (should align)
- [ ] Can you explain a prediction? (e.g., "400 months because...")
- [ ] Do counterfactuals look realistic? (or require contradictions)
- [ ] What's the most actionable change? (scope? team? complexity?)

---

## Common Issues & Solutions

### Issue: "AttributeError: module 'shap' has no attribute 'TreeExplainer'"
**Solution:** Update SHAP: `pip install --upgrade shap`

### Issue: "ModuleNotFoundError: No module named 'xgboost'"
**Solution:** Install it: `pip install xgboost`
(Script will still run, just skips XGBoost)

### Issue: "PermissionError: [Errno 13] Permission denied"
**Likely cause:** File is open in another program
**Solution:** Close any PNG files, Excel sheets, or Jupyter notebooks using the data

### Issue: "ValueError: not enough values to unpack"
**Likely cause:** Script tried to split results differently than expected
**Solution:** Check if data file is still nasa93.arff and in same directory

### Issue: "DiCE generates warnings about 'continuous_features'"
**Solution:** This is normal; it's trying to determine if features are continuous
**Action:** Ignore warnings, results are still valid

---

## Writing Tips Using These Scripts

1. **Show your work:** Include visualizations from scripts in paper
2. **Report uncertainty:** Use CV std devs, not just mean metrics
3. **Statistical rigor:** Run script 3 multiple times (different seeds) to check stability
4. **Be critical:** Acknowledge overfitting risks, small dataset size, etc.
5. **Actionable insights:** Script 4's counterfactuals are your unique angle

---

## Next Steps After Scripts

### Option 1: Local Calibration Study
Extend with your own effort estimation dataset to validate generalization

### Option 2: Causal Analysis
Use counterfactuals to investigate causal vs. correlational relationships

### Option 3: Stakeholder Validation
Show counterfactual recommendations to actual project managers; get feedback

### Option 4: Tool Development
Package the model + SHAP + DiCE into web app for practitioners

---

## Questions While Writing?

Refer back to RESEARCH_ANALYSIS.md:
- **"Why is feature X important?"** → Section 6 explains each model
- **"What's a threat to validity?"** → Section 9 lists 10+
- **"How does this compare to literature?"** → Section 8
- **"How do I interpret RMSE?"** → Section 5.4
- **"What does this counterfactual mean?"** → Section 7.3-7.4

---

## Final Checklist Before Submitting Paper

- [ ] All 4 scripts run without errors
- [ ] Generate visualizations look reasonable
- [ ] Results section includes both baselines + advanced models
- [ ] Statistical significance claims are backed by tests
- [ ] Explainability section discusses SHAP + counterfactuals
- [ ] Limitations section honestly addresses threats to validity
- [ ] Paper cites COCOMO papers + recent ML-for-SEE work
- [ ] Figures are high-quality (300+ DPI PNG)
- [ ] Tables show means ± std devs (from 5-fold CV)
- [ ] Conclusion emphasizes novel contribution (explainability)

---

**Good luck with your research! You have a solid, scientifically rigorous framework. Execute it systematically, and you'll produce a publishable paper.**
