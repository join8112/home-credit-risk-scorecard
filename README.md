# Home Credit Risk Scorecard

[![Open the live dashboard](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://home-credit-risk-scorecard.streamlit.app/)
[![CI](https://github.com/join8112/home-credit-risk-scorecard/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/join8112/home-credit-risk-scorecard/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**▶ Live demo: [home-credit-risk-scorecard.streamlit.app](https://home-credit-risk-scorecard.streamlit.app/)**

**A bank-style credit scorecard (WOE/IV + logistic regression) vs XGBoost on the
Kaggle Home Credit Default Risk data, with a focus on the trade-off between
predictive power and the explainability regulators require.**

**TL;DR**

- An **8-variable WOE scorecard reaches hold-out AUC 0.747** (KS 0.370) and stays stable on later applicants (score PSI 0.007).
- **XGBoost on 186 features reaches AUC 0.787 and +5.4% profit**, but the same 8 variables under XGBoost add only +0.005 AUC: the gain comes from more features, not the algorithm.
- **Recommendation: scorecard as champion, XGBoost as challenger**, because declines must be explainable and the extra profit does not yet pay for the governance cost.

> **中文摘要**
> 這是一個信用風險建模作品集專案。資料來自 Kaggle Home Credit Default Risk（8 張關聯表、約 5,800 萬列）。
> 流程：用 **DuckDB SQL** 把多張歷史表聚合成每位申請人一列的特徵表 → 做 EDA 與 IV/PSI 篩選 → 建立銀行常用的 **WOE 分箱 + 邏輯斯迴歸評分卡** → 與 **XGBoost + SHAP** 比較 → 討論模型可解釋性、公平性與監理要求（如模型風險管理、拒貸理由說明）之間的取捨。
> **線上互動 dashboard：https://home-credit-risk-scorecard.streamlit.app/**
>
> 專案成果（四個階段皆已完成）：
> - 第 1 階段（SQL 特徵層與 EDA）：詳見 [reports/01_data_and_eda.md](reports/01_data_and_eda.md)。
> - 第 2 階段（WOE/IV 評分卡）：8 個變數、保留樣本 AUC 0.747 / KS 0.370，並分析外部分數依賴、拒絕理由與公平性，詳見 [reports/02_scorecard.md](reports/02_scorecard.md)。
> - 第 3 階段（XGBoost + SHAP 比較）：全特徵 XGBoost AUC 0.787、利潤 +5.4%，但提升主要來自「更多特徵」而非演算法；建議評分卡當主模型、XGBoost 當挑戰者模型，詳見 [reports/03_model_comparison.md](reports/03_model_comparison.md)。
> - 第 4 階段（互動式 dashboard）：可模擬申請人分數與拒貸理由、調整核准率看違約率／利潤／公平性，見下方「Interactive demo」。

## Why this project

Banks still run most retail credit decisions on logistic scorecards, even though
gradient-boosted trees usually score higher on AUC. The reason is not ignorance:
regulators and model-risk teams need to know **why** an applicant was declined,
that the model is **stable** over time, and that it does not discriminate. This
project builds both models on the same data and makes that trade-off concrete.

## Results

| Stage | Status | Highlights |
|---|---|---|
| 1. SQL feature layer + EDA | ✅ done | 7 tables → 356k applicants × 194 features in DuckDB; IV and PSI screening |
| 2. WOE/IV logistic scorecard | ✅ done | 8-feature points card, hold-out AUC 0.747 / Gini 0.495 / KS 0.370, score PSI 0.007 |
| 3. XGBoost + SHAP, regulatory discussion | ✅ done | full XGBoost AUC 0.787 (+0.039), +5.4% profit; champion/challenger recommendation |
| 4. Interactive dashboard | ✅ [live](https://home-credit-risk-scorecard.streamlit.app/) | Streamlit app: score calculator with reason codes, cut-off / profit / fairness explorer |

Key findings from stage 1 ([full report](reports/01_data_and_eda.md)):

- **External bureau scores are the strongest signal** (IV 0.61 combined), which
  raises a governance question: the bank does not control how they are built.
- **Behaviour beats demographics**: past refusals, late installments and recent
  credit-seeking predict default better than income.
- **Income and debt-to-income are almost useless here** (IV ≈ 0.01), most likely
  a selection effect, since loan size was already set from income.
- **A severe population shift** (PSI > 1.3) in bureau_balance coverage between
  train and test means those features must not enter the model, a check that
  training AUC alone would never reveal.

Key findings from stage 2 ([full report](reports/02_scorecard.md)):

- **An 8-feature scorecard reaches AUC 0.747** on a 92k hold-out, is well
  calibrated, and its score barely drifts on the later Kaggle population (PSI 0.007).
- **A cut-off of 537 declines 14.4% of applicants and stops 41% of defaults**,
  cutting the approved default rate from 8.1% to 5.6%.
- **The card leans on external scores**: they are the top reason for every
  decline, and removing them costs 0.034 AUC, a model-risk issue in its own right.
- **Fairness**: gender (not a model input) passes the four-fifths rule, but
  applicants under 30 do not (ratio 0.74), through job tenure acting as a proxy.

![Scorecard points](reports/figures/10_scorecard_points.png)

Key findings from stage 3 ([full report](reports/03_model_comparison.md)):

| Model (same hold-out) | AUC | KS | Defaulters caught at 15% decline | Profit vs scorecard |
|---|---:|---:|---:|---:|
| WOE scorecard, 8 features | 0.747 | 0.370 | 41.9% | – |
| XGBoost, same 8 features, monotone | 0.752 | 0.379 | 42.7% | +0.9% |
| XGBoost, 186 features | **0.787** | **0.433** | **48.1%** | **+5.4%** |

- **The algorithm alone adds almost nothing** (+0.005 AUC); the gain comes from
  using many more features.
- Calibration, stability and approval-rate gaps are similar across all three models,
  but the full XGBoost uses age and marital status directly, which a production
  model could not do without justification.
- The cost is explainability: 46 features needed for 80% of SHAP attribution,
  direction reversals, and 33% of the scorecard's declines would flip.
- **Recommendation: scorecard as champion, XGBoost as challenger**, then
  monotone XGBoost with SHAP reason codes if the extra profit is worth the
  governance work.

## Interactive demo

**Live: [https://home-credit-risk-scorecard.streamlit.app/](https://home-credit-risk-scorecard.streamlit.app/)**

A Streamlit app ([`dashboard/app.py`](dashboard/app.py)) lets you:

- **Score an applicant**: pick a bin for each scorecard variable and see the
  score, PD, rating grade, decision and the top three reason codes.
- **Move the cut-off**: compare default rate, defaulters caught, profit and
  age / gender approval ratios for the scorecard and both XGBoost models.
- **Browse the models**: IV ranking, SHAP importance, rating grades and the full
  points table.

![Dashboard: score an applicant](reports/figures/dashboard_score.png)

Run it locally:

```bash
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py
```

The app reads only the aggregated files in `dashboard/data/` (score histograms,
cut-off tables, report tables), so it needs **no Kaggle data** and is deployed as-is
on [Streamlit Community Cloud](https://streamlit.io/cloud) (*New app* → this
repository → main file `dashboard/app.py`); a fork can be deployed the same way. Regenerate the data with
`make dashboard-data` after re-running the models.

## Repository layout

```
sql/
  staging/        cleaned application table (train + test)
  features/       one SQL file per source table, then the final join
src/hcrisk/
  build_features.py   load CSVs into DuckDB, run SQL, grain checks, export parquet
  eda.py              IV / PSI tables and figures
  scorecard.py        WOE binning, stepwise logistic, points, validation
  compare.py          XGBoost (monotone + full), SHAP, profit curve, fairness
  export_dashboard.py aggregated data for the dashboard (no applicant rows)
dashboard/
  app.py              Streamlit app
  data/               aggregated inputs, safe to publish
reports/
  01_data_and_eda.md  stage 1 write-up
  02_scorecard.md     stage 2 write-up
  03_model_comparison.md  stage 3 write-up
  figures/  tables/
scripts/download_data.sh
```

Raw data and the DuckDB file live in `data/` and are git-ignored.

## Reproduce

Requirements: Python 3.10+, a Kaggle account with the
[competition rules](https://www.kaggle.com/c/home-credit-default-risk/rules)
accepted, and API credentials in `KAGGLE_USERNAME` / `KAGGLE_KEY` (or
`~/.kaggle/kaggle.json`).

```bash
make setup      # pip install
make data       # download + unzip into data/raw (~2.5 GB)
make features   # DuckDB load + SQL feature layer (~2 min)
make eda        # regenerate reports/figures and reports/tables
make scorecard  # stage 2 scorecard (~10 min)
make compare    # stage 3 XGBoost + SHAP comparison (~25 min)
make dashboard-data && make app   # stage 4 Streamlit demo
```

## Tech stack

DuckDB (SQL), pandas, scikit-learn, statsmodels, optbinning, XGBoost, SHAP,
matplotlib, Streamlit, Plotly.

## Data

[Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk),
Kaggle competition data, used under the competition rules. The data is not
redistributed in this repository.

## License

The code is released under the [MIT License](LICENSE). The Kaggle data is not
covered by this license and is subject to the competition rules.
