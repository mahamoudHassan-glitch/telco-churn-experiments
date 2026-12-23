# 📉 Telco Customer Churn — Prediction & Retention Strategy

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR-USERNAME/telco-churn-analysis/blob/main/telco_churn_analysis.ipynb)
![Python](https://img.shields.io/badge/Python-3.10+-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![XGBoost](https://img.shields.io/badge/XGBoost%20%7C%20LightGBM-tuned-green)
![Streamlit](https://img.shields.io/badge/Streamlit-live%20app-FF4B4B?logo=streamlit&logoColor=white)
![Status](https://img.shields.io/badge/status-complete-brightgreen)

🌐 **Live dashboard:** [Open the retention app](https://your-app-name.streamlit.app) — score a customer's churn risk, see the reasons, and download a contact list.

> **TL;DR** — 1 in 4 customers (26.6%) left the company. Churn is driven mainly by **month-to-month contracts, short tenure, fiber-optic service and electronic-check payments**. A logistic regression model (ROC-AUC **0.84**) catches **80%** of churners, and targeting just the **top 20% riskiest customers reaches ~50% of all churners** — three times better than random outreach. A **cost–benefit threshold** of 29% raises expected campaign profit from ~$41K to **~$52K**, and **survival analysis** shows high-risk customers have only a **41%** chance of staying 12 months. A designed **A/B test + uplift model** shows that targeting customers who *respond* to an offer beats targeting by risk alone (+26% campaign value), and a **usage-history model** shows monthly behaviour lifts prediction from ROC-AUC 0.53 to 0.74.

---

## 📑 Table of Contents
1. [Business Problem](#-business-problem)
2. [Dataset](#-dataset)
3. [Data Dictionary](#-data-dictionary)
4. [Data Quality & Preparation](#-data-quality--preparation)
5. [Key Insights (EDA)](#-key-insights-eda)
6. [Modelling Approach](#-modelling-approach)
7. [Results](#-results)
8. [Advanced Modelling](#-advanced-modelling)
9. [Retention Dashboard (Streamlit)](#-retention-dashboard-streamlit)
10. [A/B Test Design & Uplift Modelling](#-ab-test-design--uplift-modelling)
11. [Churn from Usage History (time-based)](#-churn-from-usage-history-time-based)
12. [Business Recommendations](#-business-recommendations)
13. [Limitations & Ethics](#-limitations--ethics)
14. [How to Reproduce](#-how-to-reproduce)
15. [Repository Structure](#-repository-structure)
16. [Next Steps](#-next-steps)
17. [Acknowledgements & Author](#-acknowledgements--author)

---

## 🎯 Business Problem

A telecom provider is losing customers every month. Winning a new customer usually costs far more than keeping an existing one, so the company wants to know:

1. **Who** is likely to leave?
2. **Why** do customers leave?
3. **What** should the retention team do, and for whom?

**Impact:** churned customers in this dataset accounted for **~$139K in monthly recurring revenue (30.5% of the total)** — a larger share of revenue than of customers, because churners pay more per month on average.

**Success criteria:** a model that ranks customers by churn risk well (ROC-AUC ≥ 0.80) and catches most churners (recall ≥ 0.75), plus clear, actionable drivers.

---

## 📂 Dataset

| Item | Detail |
|------|--------|
| Source | [Kaggle — Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (IBM sample dataset) |
| File | `WA_Fn-UseC_-Telco-Customer-Churn.csv` |
| Rows × Columns | 7,043 customers × 21 columns (1 ID, 19 features, 1 target) |
| Target | `Churn` — customer left within the last month (Yes / No) |
| Class balance | 1,869 churned (26.6%) · 5,163 stayed (73.4%) — *imbalanced* |
| Unit of analysis | One row = one customer, single point-in-time snapshot |

---

## 📖 Data Dictionary

| Column | Type | Description / Values |
|--------|------|----------------------|
| `customerID` | ID | Unique customer identifier (dropped for modelling) |
| `gender` | Categorical | Male, Female |
| `SeniorCitizen` | Binary | 1 = aged 65+, 0 = otherwise |
| `Partner` | Binary | Has a partner (Yes/No) |
| `Dependents` | Binary | Has dependents (Yes/No) |
| `tenure` | Numeric | Months with the company (0–72) |
| `PhoneService` | Binary | Has phone service |
| `MultipleLines` | Categorical | Yes, No, No phone service |
| `InternetService` | Categorical | DSL, Fiber optic, No |
| `OnlineSecurity` | Categorical | Yes, No, No internet service |
| `OnlineBackup` | Categorical | Yes, No, No internet service |
| `DeviceProtection` | Categorical | Yes, No, No internet service |
| `TechSupport` | Categorical | Yes, No, No internet service |
| `StreamingTV` | Categorical | Yes, No, No internet service |
| `StreamingMovies` | Categorical | Yes, No, No internet service |
| `Contract` | Categorical | Month-to-month, One year, Two year |
| `PaperlessBilling` | Binary | Yes/No |
| `PaymentMethod` | Categorical | Electronic check, Mailed check, Bank transfer (automatic), Credit card (automatic) |
| `MonthlyCharges` | Numeric | Current monthly bill (USD) |
| `TotalCharges` | Numeric* | Total billed to date (USD) — *stored as text in the raw file* |
| `Churn` | **Target** | Yes / No |

---

## 🧹 Data Quality & Preparation

| Issue | Finding | Action |
|-------|---------|--------|
| Wrong data type | `TotalCharges` stored as text | Converted with `pd.to_numeric(errors="coerce")` |
| Missing values | 11 blank `TotalCharges`, all with `tenure = 0` (brand-new customers, not yet billed) | Removed (0.16% of rows) → **7,032 rows** |
| Duplicates | 0 duplicate `customerID`s | None needed |
| Multicollinearity | `TotalCharges` ≈ `tenure × MonthlyCharges` (r = 0.83 with tenure) | Kept for tree models; noted when interpreting logistic coefficients |
| Redundant categories | "No internet service" repeats across 6 columns | Kept; one-hot encoded |
| Class imbalance | 26.6% positive class | Stratified split + `class_weight="balanced"`; evaluated with recall, PR-AUC, ROC-AUC (not accuracy) |

**Pre-processing pipeline (scikit-learn `Pipeline` + `ColumnTransformer`):** numeric features standardised, categorical features one-hot encoded. All transformations are fitted **only on the training data** to prevent data leakage.

---

## 🔍 Key Insights (EDA)

![Churn rate by driver](images/churn_by_driver.png)
![Churn rate by tenure](images/churn_by_tenure.png)

| Driver | Churn rate by group | Takeaway |
|--------|--------------------|----------|
| **Contract** | Month-to-month **42.7%** · One year 11.3% · Two year **2.8%** | Strongest single driver — 15× gap |
| **Tenure** | 0–6 months **53.3%** · 7–12: 35.9% · 13–24: 28.7% · 25–48: 20.4% · 49–72: **9.5%** | Risk is highest in the first 6 months |
| **Internet service** | Fiber optic **41.9%** · DSL 19.0% · None 7.4% | Fiber customers are unhappy despite paying more |
| **Payment method** | Electronic check **45.3%** · Mailed check 19.2% · Bank transfer (auto) 16.7% · Credit card (auto) 15.3% | Automatic payment ≈ loyalty |
| **Tech support** | No **41.6%** · Yes 15.2% | Support add-ons protect retention |
| **Online security** | No **41.8%** · Yes 14.6% | Same pattern as tech support |
| **Paperless billing** | Yes 33.6% · No 16.4% | Linked to e-check / digital users |
| **Senior citizen** | Senior 41.7% · Non-senior 23.7% | Higher-risk segment |
| **Household** | No partner 33.0% vs 19.7% · No dependents 31.3% vs 15.5% | Single-person households churn more |
| **Gender** | Female 27.0% · Male 26.2% | No meaningful difference |

**Charges:** churners pay a median **$79.65/month** vs **$64.45** for those who stay, and have a median tenure of **10 months** vs **38 months**.

---

## 🤖 Modelling Approach

- **Split:** 80% train / 20% test, stratified on `Churn` (`random_state=42`)
- **Validation:** 5-fold stratified cross-validation on the training set
- **Models compared:**
  - Logistic Regression (interpretable baseline)
  - Random Forest
  - Gradient Boosting (`HistGradientBoostingClassifier`)
- **Imbalance handling:** `class_weight="balanced"`
- **Metrics:** ROC-AUC (ranking quality), PR-AUC (performance on the minority class), recall (share of churners caught), precision (share of flagged customers who really churn), F1
- **Why not accuracy?** A model that predicts "nobody churns" already scores **73.4%** accuracy — so accuracy alone is misleading.

---

## 📊 Results

**Test set: 1,407 customers (374 churners), threshold = 0.5**

| Model | CV ROC-AUC (5-fold) | Test ROC-AUC | PR-AUC | Recall | Precision | F1 |
|-------|--------------------|--------------|--------|--------|-----------|----|
| **Logistic Regression** ⭐ | 0.846 ± 0.005 | **0.835** | 0.618 | **0.80** | 0.49 | 0.61 |
| Random Forest | 0.847 ± 0.004 | 0.833 | 0.634 | 0.78 | 0.52 | 0.62 |
| Gradient Boosting | 0.846 ± 0.004 | 0.836 | 0.648 | 0.80 | 0.49 | 0.61 |

![ROC curves](images/roc_curves.png)

**Chosen model: Logistic Regression.** All three models perform almost the same, so the simplest and most explainable model wins — managers can see exactly why a customer is flagged.

**Business lift:** ranking customers by predicted risk and contacting only the **top 20%** reaches **49.5% of all churners**, and **65.8%** of the customers contacted really are at risk (vs 26.6% if chosen at random).

![Cumulative gains chart](images/gains_chart.png)

**Top drivers (logistic regression coefficients):**

![Churn drivers](images/churn_drivers.png)

| ⬆ Increases churn risk | ⬇ Decreases churn risk |
|------------------------|------------------------|
| Month-to-month contract | Longer tenure (strongest) |
| Fiber optic internet | Two-year contract |
| Paperless billing | DSL internet |
| Streaming TV / Movies | No internet service (phone-only) |

> *Numbers above come from a reference run of this notebook. Re-running with the same seed should give the same results; small differences can appear with other library versions.*

---

## 🧠 Advanced Modelling

Notebook: [`telco_churn_advanced.ipynb`](telco_churn_advanced.ipynb) — runs in a few minutes on Colab.

| Step | Method | Result |
|------|--------|--------|
| **1. Stronger models** | XGBoost & LightGBM, tuned with `RandomizedSearchCV` (20 settings × 3-fold CV) | Test ROC-AUC **0.840** vs 0.836 for logistic regression — a tiny gain, so the simpler model stays the default |
| **2. Calibration** | `CalibratedClassifierCV` (isotonic) + reliability diagram & Brier score | Risk scores are honest: customers scored 50–70% churned **63%** of the time. The `class_weight="balanced"` model overstates risk, so it is used for ranking only |
| **3. Cost–benefit threshold** | Expected profit = churns × 30% offer success × 12 × monthly charge − $50 offer cost | Best threshold **0.29** → contact 593 customers for **~$52K** expected profit vs ~$41K at 0.50 and ~$29K contacting everyone |
| **4. SHAP** | `TreeExplainer` on tuned XGBoost | Per-customer reasons for call scripts — e.g. top-risk customer: 1-month tenure, month-to-month contract, fiber internet |
| **5. Survival analysis** | Kaplan–Meier curves + Cox proportional-hazards model (`lifelines`) | Concordance **0.86**. Two-year contracts leave at only **~7.5%** of the month-to-month rate (hazard ratio 0.075). High-risk profile: **41%** still a customer after 12 months vs **99%** for a low-risk profile |

### 1. Tuned models vs baseline
![Tuned models ROC](images/adv_tuned_roc.png)

### 2. Probability calibration
Points on the diagonal = honest probabilities. The dashed class-weighted model sits below it, meaning it overstates risk.

![Reliability diagram](images/adv_calibration.png)

### 3. Cost–benefit threshold
Expected campaign profit peaks at a **29% risk threshold**, well below the default 50%.

![Profit curve](images/adv_profit_curve.png)

**Threshold sensitivity** — the best cut-off depends on the offer cost:

| Offer cost | Best threshold | Customers contacted | Expected profit |
|-----------|----------------|---------------------|-----------------|
| $20 | 0.05 | 1,017 | ~$76.9K |
| $50 | 0.29 | 593 | ~$52.0K |
| $100 | 0.43 | 363 | ~$28.2K |
| $150 | 0.51 | 284 | ~$11.8K |

> *The $50 cost, 30% success rate and 12 months are illustrative assumptions — replace them with real business figures.*

### 4. SHAP explanations
**All customers** — red = high feature value; dots to the right raise churn risk:

![SHAP summary](images/adv_shap_summary.png)

**One customer** — why the highest-risk customer (88% risk) was flagged:

![SHAP single customer](images/adv_shap_customer.png)

### 5. Survival analysis — *when* do customers leave?
Month-to-month customers drop off quickly from the very first months; two-year customers almost never leave.

![Kaplan-Meier by contract](images/adv_survival_contract.png)
![Cox predicted retention](images/adv_survival_profiles.png)

---

## 📱 Retention Dashboard (Streamlit)

🌐 **[Open the live app](https://your-app-name.streamlit.app)** · code: [`app.py`](app.py)

| Tab | What it does |
|-----|--------------|
| 👤 **Score one customer** | Enter a customer's details → churn risk %, risk level, expected value of contacting them, main reasons and suggested retention actions |
| 📋 **Score a customer list** | Upload a CSV (or use a 500-customer sample) → customers sorted by risk with a *contact / don't contact* decision, and a downloadable contact list |
| 📊 **Insights** | Churn rate by contract, internet type, payment method, tenure and more |
| 🔍 **What drives churn (SHAP)** | Most important churn drivers across all customers, and how each feature (e.g. contract, tenure) moves risk up or down |

**SHAP explanations inside the app:** every scored customer gets a SHAP waterfall chart showing exactly which features pushed their risk up (red) or down (blue), and the customer list includes a **main reason** column — ready for a retention agent's call script.

![SHAP explanation in the app](images/app_shap_waterfall.png)

Campaign assumptions (offer cost, success rate, months saved) can be changed in the sidebar, and every decision updates instantly. The app uses a **calibrated logistic regression**, so a 40% score means roughly 4 in 10 similar customers leave.

---

## 🧪 A/B Test Design & Uplift Modelling

Notebook: [`telco_churn_experiments.ipynb`](telco_churn_experiments.ipynb)

> ⚠️ **Simulated experiment.** The dataset has no record of anyone receiving an offer, so outcomes are **simulated** on the real 7,032 customers with a known, realistic offer effect. This shows the full method and lets us check that uplift modelling recovers the true effect. With a real experiment, replace two columns (`treated`, `churned_after`) and re-run.

### A/B test design
| Item | Decision |
|------|----------|
| Hypothesis | The retention offer (1 month free on a 12-month plan, ~$50) reduces 3-month churn |
| Randomisation | 50/50, **stratified** by contract and risk band; SRM check p = 0.96 ✅ |
| Primary metric | 3-month churn rate · α = 0.05 · power = 80% |
| Sample size | **3,275 per group** to detect a 3-point drop (26.6% → 23.6%) — we have ~3,516 per group |

![Power analysis](images/exp_power_curve.png)

**Result:** churn fell from **26.7% to 22.8%** (−4.0 points, 95% CI −6.0 to −1.9, p = 0.0001). But giving the offer to **everyone** loses money (≈ −$135K), because most customers would have stayed anyway, and customers on 1–2-year contracts churned **more** after the offer (+3.1 points).

![A/B test result](images/exp_ab_result.png)

| Segment | Control churn | Treated churn | Effect |
|---------|--------------|---------------|--------|
| Month-to-month, tenure ≤ 3 | 51.8% | 47.9% | −3.8 pts (barely responds) |
| Month-to-month, tenure 4–24 | 46.1% | 29.9% | **−16.2 pts** |
| Month-to-month, tenure > 24 | 30.2% | 25.6% | −4.6 pts |
| 1–2-year contract | 6.8% | 9.8% | **+3.1 pts** (offer backfires) |

### Uplift modelling — who should get the offer?
**Uplift = P(churn without offer) − P(churn with offer).** A **T-learner** (two logistic regressions with a tenure spline) predicts each customer's uplift; its predictions correlate **0.73** with the true simulated uplift.

| Offer given to | Targeting by | Churners prevented | Expected net value |
|----------------|--------------|--------------------|--------------------|
| Top 20% (422) | Churn risk | 41.5 | $20.5K |
| Top 20% (422) | Uplift × value | **51.5** | **$29.0K** |
| Top 30% (633) | Churn risk | 60.2 | $26.6K |
| Top 30% (633) | Uplift × value | **70.6** | **$33.5K** (+26%) |

![Qini curve](images/exp_qini_curve.png)

**The four customer groups:** *Persuadables* (high risk, respond → target), *Lost causes* (high risk, don't respond), *Sure things* (stay anyway) and *Sleeping dogs* (offer makes them leave → avoid).

![Uplift segments](images/exp_uplift_segments.png)

---

## 📈 Churn from Usage History (time-based)

Notebook: [`churn_usage_history.ipynb`](churn_usage_history.ipynb)

> ⚠️ **Simulated data.** No public telecom dataset with monthly usage could be loaded directly, so the notebook generates a realistic **12-month history for 5,000 subscribers** (data, voice, top-ups, late payments, support tickets). **Section 1b shows how to load a real monthly file** — everything else runs unchanged.

**Method**
- **Snapshot design:** features from the last 3 months (T-2 → T), label = left within the next 2 months (T+1 → T+2) — no future information leaks into the features
- **Behavioural features:** last month, 3-month average, trend, last-vs-average ratio and volatility for each usage measure, plus late payments and tickets
- **Out-of-time validation:** train on snapshots Mar–Aug 2025, test on Oct 2025

**Results (out-of-time test month)**

| Features | ROC-AUC | PR-AUC |
|----------|---------|--------|
| Static info only (plan, region, tenure) | 0.53 | 0.10 |
| Static + 3-month usage history | **0.74** | **0.25** |

Contacting the **top 10%** riskiest customers each month reaches **~32%** of upcoming churners (28% of them churn vs a 9% base rate).

![Early warning signals](images/usage_early_warning.png)
![Model comparison](images/usage_model_comparison.png)
![Signal importance](images/usage_feature_importance.png)

**Takeaway:** behaviour declines for months before customers leave, and support tickets spike just before — monthly data gives the retention team time to act.

---

## 💡 Business Recommendations

| # | Action | Target segment | Evidence |
|---|--------|----------------|----------|
| 1 | **Contract upgrade offers** — discount or free month for moving to 1- or 2-year plans | Month-to-month customers | 42.7% vs 2.8% churn |
| 2 | **First-6-months onboarding programme** — welcome calls, setup help, early check-ins | New customers (tenure ≤ 6) | 53.3% churn in this group |
| 3 | **Bundle tech support & online security** — free trial for 3 months | Internet customers without add-ons | ~42% vs ~15% churn |
| 4 | **Auto-pay incentive** — small discount for switching to bank transfer / card | Electronic-check payers | 45.3% vs ~16% churn |
| 5 | **Fiber service review** — check pricing, speed and outage complaints | Fiber optic customers | 41.9% churn despite premium price |
| 6 | **Weekly risk scoring** — score all customers in the dashboard; contact those above the cost–benefit threshold (~29% risk with a $50 offer) | Whole customer base | ~$52K expected profit vs ~$41K with the default 50% cut-off |
| 7 | **Act early** — focus effort in the first year, when month-to-month customers drop off fastest | New month-to-month customers | Survival curves: high-risk profile has only 41% chance of staying 12 months |
| 8 | **Test before rolling out** — run a stratified A/B test of every new offer | All offers | A blanket offer reduced churn but lost ≈ $135K (simulated) |
| 9 | **Target persuadables, not just high risk** — rank by uplift × value; skip sleeping dogs | Retention budget | +26% campaign value vs risk-only targeting (simulated) |
| 10 | **Track monthly behaviour** — usage trends, top-ups, late payments, complaints | Data team | Usage history lifts ROC-AUC from 0.53 to 0.74 (simulated) |

**Next step for the business:** run a controlled test (A/B) of these offers on high-risk customers to measure real retention and ROI before rolling out.

---

## ⚠️ Limitations & Ethics

- **Sample data:** this is an IBM sample dataset, not real customers of a specific company — findings show the *method*, not real market facts.
- **Single snapshot:** no history over time, so the model cannot see changes in behaviour (e.g. a customer reducing usage before leaving). Real deployments should use time-based features and time-based validation.
- **No reason for leaving:** the data says *who* left, not *why*; customer surveys or complaint logs would add context.
- **Correlation ≠ causation:** e.g. electronic-check users churn more, but switching their payment method will not necessarily keep them.
- **Fairness:** senior citizens churn more (41.7% vs 23.7%). Use this to offer *better support*, never to treat any group unfairly. Avoid using `gender` or age alone to decide who gets offers.
- **Cost assumptions:** the profit figures depend on assumed offer cost, success rate and months saved — they show the method, not guaranteed returns.
- **Simulated experiment & usage data:** the A/B test, uplift and usage-history results come from simulations with assumed effects — they demonstrate methods, not measured real-world results.
- **Survival model:** the Cox proportional-hazards assumption is only approximately met (check with `cph.check_assumptions`).

---

## ▶️ How to Reproduce

**Option 1 — Google Colab (easiest)**
1. Click the **Open in Colab** badge at the top (or open `telco_churn_advanced.ipynb` from the GitHub tab in Colab).
2. Go to **Runtime → Run all**. The data loads straight from this repository.

**Option 2 — Live dashboard**
Open the [Streamlit app](https://your-app-name.streamlit.app) — nothing to install.

**Option 3 — Run locally**
```bash
git clone https://github.com/YOUR-USERNAME/telco-churn-analysis.git
cd telco-churn-analysis
pip install -r requirements.txt
jupyter notebook telco_churn_analysis.ipynb   # or telco_churn_advanced.ipynb
streamlit run app.py                          # opens the dashboard at localhost:8501
```

**`requirements.txt`**
```
pandas
numpy
matplotlib
seaborn
scikit-learn
xgboost
lightgbm
shap
lifelines
streamlit
statsmodels
```

---

## 📁 Repository Structure

```
telco-churn-analysis/
├── README.md                                  ← project overview (this file)
├── requirements.txt                           ← Python packages
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv   ← raw dataset
├── telco_churn_analysis.ipynb                 ← main analysis: EDA, 3 models, recommendations
├── telco_churn_advanced.ipynb                 ← tuning, calibration, cost–benefit, SHAP, survival
├── telco_churn_experiments.ipynb              ← A/B test design + uplift modelling
├── churn_usage_history.ipynb                  ← time-based churn model on monthly usage
├── app.py                                     ← Streamlit retention dashboard (with SHAP)
└── images/                                    ← charts used in this README (main, adv_*, exp_*, usage_*)
```

---

## 🚀 Next Steps

- [x] Tune the decision threshold using a cost–benefit model (offer cost vs customer lifetime value)
- [x] Add **SHAP** explanations for individual customers
- [x] Try XGBoost / LightGBM with hyperparameter tuning
- [x] Probability calibration so risk scores can be read as real percentages
- [x] Build a **Streamlit** dashboard for the retention team
- [x] Survival analysis to predict *when* a customer is likely to leave
- [x] Design an A/B test to measure the real effect of retention offers *(simulated outcomes)*
- [x] Uplift modelling — find customers who respond to an offer, not just those at risk *(simulated outcomes)*
- [x] Add SHAP explanations inside the Streamlit app
- [x] Time-based churn pipeline for monthly usage history *(simulated data, ready for a real file)*
- [ ] Run the pipeline and uplift model on a **real** subscriber dataset / real experiment results
- [ ] Add the uplift score and a monthly risk list to the Streamlit app
- [ ] Automate monthly scoring (scheduled notebook or pipeline)

---

## 🙏 Acknowledgements & Author

- Dataset: IBM sample data, published on Kaggle by *blastchar*. Please check the Kaggle page for licence terms.

**Your Name** — Data Analyst
📍 Arusha, Tanzania
📧 your.email@example.com · 🔗 [LinkedIn](https://www.linkedin.com/in/your-profile) · 💻 [GitHub](https://github.com/YOUR-USERNAME)

*Last updated: December 2026*
