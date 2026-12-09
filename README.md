# 🛡️ Iraq FinTech Fraud Shield — الكشف الذكي عن الاحتيال في الدفع الإلكتروني
## OUR Team:
## Jafer Nouri \ Abdulla Yasar \ Salih Hamid \ Ayman Fadhil 
**AI Hackathon Baghdad 2026 · Track 2 (FinTech & Digital Security) · Imbalanced classification**

A machine-learning system that flags fraudulent electronic-payment transactions in Iraq
(QiCard, ZainCash, MasterCard Rafidain, FIB, AsiaHawala). It aims to catch fraud while keeping
false alarms low so that real customers are not blocked. The project includes an
interactive **Streamlit payment-gateway simulator and live monitoring dashboard** (bonus).

| | |
|---|---|
| 🏆 Final model | **Random Forest** (`class_weight="balanced_subsample"`, 400 trees), decision threshold **0.36** (tuned for F1) |
| 🎯 Hold-out F1-Score | **1.000** (Precision 1.000 · Recall 1.000 · Accuracy 1.000 · ROC-AUC 1.000) on 120 unseen rows (18 fraud) |
| 🔁 5-fold CV F1 | **1.000** |
| 📄 Submission | [`submission_track2.csv`](submission_track2.csv) (same content as [`predictions.csv`](predictions.csv)): 120 test rows, 17 flagged as fraud |
| 📓 Notebook | [`fraud_detection.ipynb`](fraud_detection.ipynb): full step-by-step walkthrough (Arabic + English), with outputs |
| 🖥️ Front-end | [`app.py`](app.py) (Streamlit): `streamlit run app.py` · **Live demo link:** _add your Streamlit Cloud URL here_ |

---

## 📁 Repository structure

```
├── data/
│   ├── iraq_fraud_train.csv      # 615 labelled transactions
│   └── iraq_fraud_test.csv       # 120 unlabelled transactions
├── src/fraud_core.py             # shared cleaning + feature engineering + preprocessor
├── train.py                      # model comparison, threshold tuning, final fit, submission
├── fraud_detection.ipynb         # documented notebook (EDA → cleaning → modelling → submission)
├── app.py                        # Streamlit UI (gateway simulator, live monitor, batch scoring, dashboard)
├── models/fraud_model.joblib     # trained pipeline + threshold
├── reports/metrics.json          # metrics of every candidate model
├── submission_track2.csv         # final predictions (Transaction_ID, Is_Fraud)
├── predictions.csv               # same file under the name used on the hackathon site
└── requirements.txt
```

## 🚀 How to run

```bash
pip install -r requirements.txt
```

```bash
python train.py          # cleans data, compares 6 models, writes model + submission + metrics
```

```bash
streamlit run app.py     # opens the interactive UI on http://localhost:8501
```

---

## 1️⃣ Data cleaning & EDA (تنظيف البيانات)

The dataset contains deliberate real-world errors. Every step lives in `src/fraud_core.clean()`,
so training, the notebook, and the UI all apply the same logic.

| Problem found | Examples | Fix |
|---|---|---|
| **Duplicate rows** | 15 exact duplicates (same `Transaction_ID`) | dropped → 615 → **600** rows |
| **Inconsistent city names** (incl. Arabic) | `بغداد`, `BAGHDAD`, `baghdad`, `"Baghdad "`, `البصرة`, `أربيل`, `كربلاء`, `نينوى`, `السليمانية` | trimmed, lower-cased, Arabic → English map → 7 canonical cities |
| **Inconsistent payment methods** | `QICARD`, `qicard`, `Qi_Card`, `Zain Cash`, `MasterCard Rafidain`, `Asia Hawala`, `fib_card` | removed spaces/underscores + lower-case → 5 canonical methods |
| **Impossible amounts** | `-25,000`, `500,000,000`, `999,999,999` IQD | → NaN + flag `Amount_Was_Invalid` (9 rows) |
| **Impossible distances** | `-50 km`, `25,000 km` (bigger than Iraq) | → NaN + flag `Distance_Was_Invalid` (11 rows) |
| **Impossible account ages** | `-15`, `45,000`, `99,999` days | → NaN + flag `Age_Was_Invalid` (7 rows) |
| **Missing values** | ~27 NaN in each of Amount, Distance, Tx count, Account age; 28 in Device | numeric → **median**, categorical → most frequent, Device → `"Unknown"`; **imputers are fitted inside the pipeline on training folds only (no leakage)** |

**Engineered features:** `Log_Amount`, `Log_Distance` (both heavily skewed), `Is_Night` (00:00–05:59),
`Is_New_Account` (< 180 days), plus the three "was invalid" flags. Sentinel values like
999,999,999 are themselves a signal.

**Key EDA insight:** fraud makes up **15%** of the cleaned data (90 / 600), so the classes are imbalanced.
Fraudulent transactions show a clear profile: median amount **~2.4M IQD** vs ~131K,
median distance from home **~470 km** vs ~8 km, **many transactions in the last hour**,
very **new accounts** (median 69 days vs 924), and often a **foreign IP**.

## 2️⃣ Encoding, scaling & imbalance (الترميز والتوازن)

- `OneHotEncoder(handle_unknown="ignore")` on City, Payment_Method, Merchant_Category, Device_Type
- `StandardScaler` on all numeric features (after median imputation)
- Imbalance: **both** strategies were compared:
  - `class_weight="balanced"` / `balanced_subsample` / `scale_pos_weight`
  - **SMOTE** inside an `imblearn` pipeline, so synthetic samples are created only from training folds
- The decision **threshold is tuned for F1** on out-of-fold CV probabilities. The middle of the
  best-F1 range is used instead of the default 0.5, which makes the cut-off more robust.

## 3️⃣ Modelling & evaluation (بناء النموذج وتقييمه)

Protocol: stratified **80/20 Train/Validation split**. Model selection and threshold tuning use
**5-fold stratified CV on the 80% only**, and the 20% hold-out is used for reporting. The selected
model is then refit on all 600 clean rows to predict the test set.

| Model | CV F1 | Hold-out F1 | Hold-out Precision | Hold-out Recall | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression (balanced) | 1.000 | 0.973 | 0.947 | 1.000 | 1.000 |
| Logistic Regression + SMOTE | 1.000 | 0.973 | 0.947 | 1.000 | 1.000 |
| **Random Forest (balanced)** ✅ | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** |
| Random Forest + SMOTE | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| XGBoost (scale_pos_weight) | 0.993 | 1.000 | 1.000 | 1.000 | 1.000 |
| LightGBM (balanced) | 0.993 | 1.000 | 1.000 | 1.000 | 1.000 |

**Best model confusion matrix (hold-out, 120 rows):** TP = 18 · FP = 0 · TN = 102 · FN = 0.
Every fraud is caught, and no legitimate customer is blocked.

**Most important features:** distance from home, transactions in the last hour, amount,
new-account flag / account age, foreign IP.

> ⚠️ Honesty note: the dataset is small and the fraud pattern is very distinct, so several models
> reach a perfect score. We chose the Random Forest because it was perfect on **both** CV and
> hold-out, and its class weighting handles imbalance without synthetic data. Scores on a larger,
> noisier real-world stream would be lower.

## 4️⃣ Final predictions (ملف التوقعات)

`submission_track2.csv`: 120 rows, two columns `Transaction_ID, Is_Fraud`. **17** transactions are flagged as fraud.
All of them match the fraud profile: amounts of 0.8–4.8M IQD (or invalid amounts), 110–940 km from home,
5–13 transactions in the last hour, and accounts less than 6 months old.

## 🖥️ Interactive front-end (Bonus)

`streamlit run app.py` opens a fintech-style dashboard:

0. **Fraud Assistant (chat):** ask `check TXN-5611` or describe a transaction in plain English/Arabic to get a verdict with reasons. Light/dark theme toggle.
1. **Payment Gateway Simulator:** enter a transaction like a checkout terminal and get an instant
   APPROVED / BLOCKED decision, a fraud-probability gauge, and readable risk reasons.
2. **Live Transaction Monitor:** streams the test transactions one by one with live counters and fraud alerts.
3. **Batch Scoring:** upload any CSV and download a ready-to-submit predictions file.
4. **Model Performance:** model comparison, confusion matrix, feature importance, and the cleaning steps.
5. **Data Explorer:** interactive EDA charts.

| Dark | Light |
|---|---|
| ![dark](assets/ui_chat_dark.png) | ![light](assets/ui_chat_light.png) |

---
*Ministry of Youth & Sports – Scientific Care Dept. · University of Baghdad – College of AI · AI Hackathon 2026*

