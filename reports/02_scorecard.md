# 02 · WOE/IV Logistic Scorecard

> **中文摘要**
> 本階段建立銀行常用的申請評分卡（application scorecard）：以 optbinning 做**監督式、單調的最佳分箱**，轉成 WOE 後用邏輯斯迴歸建模，最後換算成「600 分 = 好壞比 50:1、每 20 分好壞比加倍（PDO）」的整數點數表。
> - **變數篩選流程**：186 個候選 → 穩定性（PSI ≤ 0.25）→ IV ≥ 0.02（83 個）→ WOE 相關性 ≤ 0.6（40 個）→ 逐步選取（forward stepwise），並要求每個係數方向符合業務直覺 → 最終 **8 個變數**，全部 p < 0.001、VIF < 1.2。
> - **成效（30% 保留樣本）**：**AUC 0.747、Gini 0.494、KS 0.373**，訓練與保留樣本幾乎一致（無過擬合）；校準曲線貼近 45 度線；分數 PSI 僅 0.006，模型穩定。
> - **授信政策模擬**：以分數的第 15 百分位為門檻（cut-off 538 分，實際拒絕 14.9%），可擋下 **41% 的違約戶**，核准戶違約率由 8.1% 降至 **5.6%**。
> - **治理與監理議題**：
>   1. **過度依賴外部分數**：EXT_SOURCE_MEAN 是所有拒件案件的首要拒絕理由；若移除外部分數，AUC 從 0.747 降到 0.713。外部供應商模型若改版，評分卡會受到直接衝擊，需要列入模型風險管理。
>   2. **拒絕理由（reason codes）**：每位申請人都能用「相對於最高分少了幾分」列出前三個拒絕理由，滿足消費者保護對「說明拒貸原因」的要求。
>   3. **公平性**：模型未使用性別，男女核准率比 0.94，通過 4/5 原則；但 30 歲以下族群核准率比僅 **0.73（低於 0.8）**，即使年齡不在模型中，就業年資等變數仍會產生代理效果，需要業務與法遵共同判斷是否合理。

---

## 1. Why a scorecard?

A points-based scorecard is still the default for retail credit decisions because:

- **Every point is explainable.** A credit officer can read the whole model on
  one page and see why an applicant scored 534.
- **Monotonic by design.** Binning forces "more late payments = fewer points",
  so the model can never reward risky behaviour because of noise.
- **Regulators know how to validate it.** Model risk management guidance
  (e.g. the US agencies' SR 26-2, which replaced SR 11-7 in April 2026, and the
  Basel IRB requirements) expects a model to be validated and monitored, and
  consumer-credit law expects reasons for a decline. A scorecard answers both
  directly.

The cost is predictive power, which stage 3 will measure against XGBoost.

## 2. Pipeline

Code: [`src/hcrisk/scorecard.py`](../src/hcrisk/scorecard.py). Run with
`python -m hcrisk.scorecard` (~10 minutes on 4 CPUs).

**Samples.** The 307,511 labelled applications are split 70/30 (stratified on
default) into a **development** sample and a **hold-out** sample that is used only to
report results, never to choose features or settings. (The numbers have been recomputed
on it after bug fixes.) Inside development, a further 80/20 split gives a
*fit* and a *validation* fold, so feature selection is judged on data the
coefficients did not see. The unlabelled Kaggle test set is used only to measure
stability.

### 2.1 Feature funnel

| Step | Rule | Features left |
|---|---|---:|
| Start | stage-1 feature layer | 194 |
| Stage-1 exclusions | drop `CODE_GENDER` (fair lending), `BUREAU_BB_*` (coverage shift), raw `DAYS_*` duplicates | 187 |
| Stability | PSI (Kaggle test vs train) ≤ 0.25; drops `CREDIT_TERM_MONTHS` (PSI 1.04) | 186 |
| Supervised binning + IV | optimal monotonic bins (each non-missing bin ≥ 5% of applicants), IV ≥ 0.02 | 83 |
| Redundancy | \|Pearson r\| between WOE values ≤ 0.6, keep the higher-IV feature | 40 |
| Forward stepwise | add the feature that most improves validation AUC; stop when the gain < 0.0015 or a coefficient has the wrong sign | **8** |

Examples of what the redundancy filter removed
([full list](tables/corr_drops.csv)): `EXT_SOURCE_2` (r = 0.72 with the mean
score), `PREV_N_REFUSED` (0.85 with `PREV_REFUSED_RATE`), `INST_AVG_DPD` (0.90 with
`INST_LATE_RATE`).

**What the stability rule cost.** Adding the unstable `CREDIT_TERM_MONTHS` back
raises hold-out AUC only from 0.7470 to 0.7475. Giving up about 0.0006 AUC for a model
that will not drift when the product mix changes is an easy trade.

**Where the selection stopped.** The ninth feature would have been
`PREV_AVG_GRANTED_TO_ASKED`, with a validation gain of 0.0014, just under the
0.0015 limit. The limit was fixed beforehand and is not relaxed after seeing the
results, so the card stays at eight features.

### 2.2 Binning

`optbinning` solves for the bins that maximise IV, under these constraints:

- the bad rate is **monotonic** across bins of every numeric feature (ascending or
  descending, whichever fits the data better);
- every non-missing bin holds at least 5% of applicants, so its points do not rest on a
  handful of cases;
- **missing values get their own bin** with their own WOE, whatever its size. For
  `EXT_SOURCE_MEAN` and `CREDIT_TO_GOODS` it holds only 122 and 187 applicants, so those
  two point values are weakly supported;
- the bin edges of the final card are **rounded to two decimals**, as printed.

Three details mattered. First, `optbinning` reports a WOE for the missing bin but
scores missing values at WOE 0 unless told otherwise. The scoring code asks for the
bin's own WOE (`metric_missing="empirical"`), so the points an applicant earns are
the points in the published table; a test checks this bin by bin. It matters here
because missing is common and informative: pensioners have no `EMPLOYED_YEARS` (18%
of applicants) and default less than average (5.4%).

Second, with a rare-category cut-off, "Academic degree" (164
applicants, 0.05%) became its own bin with an extreme WOE worth 78 points, more
than any other education level. Removing the cut-off lets the optimiser merge it
with "Higher education", which is both statistically safer and easier to defend.

Third, the optimiser returns edges such as 1.099, which a table prints as 1.10. With the
exact edges in the code and the rounded ones in the table, scoring by hand gave 25% of
applicants a different score, by up to 25 points. So the final fit rounds the edges and
solves again on them, and the code and the table now agree for every applicant. The cost
is negligible on the validation fold (AUC 0.7455 instead of 0.7456). One edge needs care: the
debt ratio separates "no debt" from "some debt" just above 0, which would print as
"< 0.00", so it is rounded up to 0.01.

### 2.3 Logistic regression on WOE

| Feature | What it measures | IV | Coef. | VIF |
|---|---|---:|---:|---:|
| EXT_SOURCE_MEAN | average of the external credit scores | 0.625 | −0.85 | 1.10 |
| EMPLOYED_YEARS | years in current employment | 0.116 | −0.60 | 1.05 |
| BUREAU_ACTIVE_DEBT_RATIO | debt ÷ credit on active loans at other lenders | 0.089 | −0.59 | 1.03 |
| PREV_REFUSED_RATE | share of past Home Credit applications refused | 0.071 | −0.52 | 1.04 |
| CREDIT_TO_GOODS | loan amount ÷ price of goods financed | 0.069 | −0.65 | 1.02 |
| CC_AVG_UTILISATION_LAST_6M | card balance ÷ limit, last 6 months | 0.065 | −0.64 | 1.02 |
| INST_LATE_RATE | share of past installments paid late | 0.063 | −0.70 | 1.03 |
| NAME_EDUCATION_TYPE | education level | 0.048 | −0.68 | 1.02 |

All coefficients are negative, as they must be: WOE is positive for safer bins, so
a higher WOE lowers the predicted default probability. All p-values are below
1e-20 and every VIF is below 1.2, so the coefficients are stable.

Four of the eight features come from the SQL history tables, which shows the
value of the stage-1 joins: application-form data alone would not get here.

`ORGANIZATION_TYPE` (employer type) has a similar IV but is not selected. It is
missing for the same pensioners as `EMPLOYED_YEARS`, so once job tenure is in the
card it adds only 0.0012 validation AUC. A credit committee would welcome that: its
57 categories have to be merged by default rate into groups that are statistically
sound but hard to defend one by one, and employer type can act as a proxy for
protected characteristics.

## 3. From coefficients to points

The model's log-odds are scaled to a points system:

- **600 points = odds of 50 : 1** (good : bad), i.e. a PD of about 2%;
- **every 20 points doubles the odds** (PDO = 20).

With `factor = 20 / ln 2` and `offset = 600 − factor · ln 50`, each bin is worth

```
points = −(β · WOE + β₀ / n) · factor + offset / n
```

rounded to an integer, where *n* = 8 features. An applicant's score is the sum
of their 8 bin values. The table allows **461 to 647** points; the hold-out
applicants range from 470 to 643.

![Scorecard points](figures/10_scorecard_points.png)

The external score has by far the widest range (35 to 109 points, a 74-point
spread). Every other feature moves the score by 11 to 19 points. The full table
is in [`tables/scorecard_points.csv`](tables/scorecard_points.csv).

## 4. Validation (hold-out, 92,254 applicants)

| Sample | AUC | Gini | KS |
|---|---:|---:|---:|
| Development | 0.747 | 0.494 | 0.371 |
| **Hold-out** | **0.747** | **0.494** | **0.373** |

Development and hold-out performance are practically the same, so the model is not
overfitted. A Gini around 0.50 is typical for an application scorecard on a
thin-file population.

![ROC and KS](figures/08_roc_ks.png)

**Calibration.** The predicted PD follows the observed default rate across all
ten deciles, so the score can be read directly as a probability (important if it
feeds pricing or IFRS 9 provisions).

![Calibration](figures/09_calibration.png)

**Rating grades.** Banks present a score as a small number of grades with a
clear risk ordering. Eight equal-sized grades on the hold-out:

| Grade | Score range | Applicants | Default rate |
|---|---|---:|---:|
| A | 599 – 643 | 11,206 | 1.4% |
| B | 588 – 598 | 11,304 | 2.5% |
| C | 579 – 587 | 11,253 | 3.7% |
| D | 570 – 578 | 11,707 | 4.5% |
| E | 561 – 569 | 11,308 | 6.0% |
| F | 550 – 560 | 11,604 | 8.7% |
| G | 535 – 549 | 12,095 | 13.0% |
| H | 470 – 534 | 11,777 | 23.8% |

Default rate rises steadily from A to H, with a 16× spread between the best
and the worst grade.

**Stability.** Score PSI is 0.0001 between development and hold-out and
**0.006 between development and the Kaggle test population**, well under the
0.1 monitoring threshold. The stage-1 decision to drop the shifting bureau_balance
features pays off here.

## 5. Using the score: a cut-off decision

![Score distribution](figures/07_score_distribution.png)

As an illustration, set the cut-off at the 15th percentile of the score, **538**.
Many applicants share that score and are approved, so 14.9% are declined, not
exactly 15%:

| | Value |
|---|---:|
| Approval rate | 85.1% |
| Default rate, all applicants | 8.1% |
| Default rate, approved | **5.6%** |
| Default rate, declined | 22.5% |
| Share of all defaulters declined | **41%** |

The right cut-off depends on the margin on a good loan and the loss on a bad one.
Stage 3 will add a profit curve to choose it.

## 6. Reason codes (why was I declined?)

Consumer-protection rules expect a lender to tell a declined applicant the main
reasons (e.g. adverse-action notices under the US ECOA, and the Taiwan FSC's
Treating Customers Fairly principles). A
scorecard provides them directly: for each feature, compare the applicant's
points with the maximum available, and report the features with the largest
shortfall.

Example, applicant 389379, score 534 (declined):

| Reason | Applicant's value | Points | Max points | Shortfall |
|---|---|---:|---:|---:|
| 1. External credit score | 0.16 | 35 | 109 | 74 |
| 2. Education | Secondary / secondary special | 67 | 78 | 11 |
| 3. Years in current job | 7.6 | 72 | 81 | 9 |

**Finding: one variable drives almost every decline.** The external score is the
top reason for **every declined applicant**, because its points range is
nearly four times wider than any other feature. For a customer, "your external
credit score is low" is not actionable, and the lender cannot explain how that
score was built. This is the strongest argument for the challenger below.

## 7. Governance check: dependence on the external scores

The same pipeline, re-run with every `EXT_SOURCE_*` feature removed, selects 15
features from internal and bureau data (job tenure, loans recently opened
elsewhere, past refusals, late installments, debt ratio, region rating, education,
card utilisation, employer type, …):

| Model | Hold-out AUC | Gini | KS |
|---|---:|---:|---:|
| Scorecard with external scores | 0.747 | 0.494 | 0.373 |
| Scorecard **without** external scores | 0.713 | 0.426 | 0.313 |

The external scores are worth about **0.034 AUC (0.07 Gini)**. That is a material
dependency on a model the bank does not own. A model risk team would ask for:
vendor documentation, monitoring of the external score's own PSI, and a fallback
(the internal-only card above) if the vendor changes or stops the score.

## 8. Fairness check

Gender is not a model input, but the outcome can still differ by gender through
correlated features. At the 538 cut-off:

| Group | Applicants | Approval rate | Adverse impact ratio | Default rate if approved |
|---|---:|---:|---:|---:|
| Female | 60,826 | 87.0% | 1.00 | 5.0% |
| Male | 31,426 | 81.5% | **0.94** | 6.8% |

The adverse impact ratio (each group's approval rate ÷ the highest group's) is
above the common **four-fifths (0.8) rule**. The gap that remains is explained by
risk: approved men still default more often (6.8% vs 5.0%), so the model is not
being unfair to them.

Age tells a different story:

| Age | Approval rate | Adverse impact ratio | Default rate |
|---|---:|---:|---:|
| < 30 | 68.5% | **0.73** | 11.3% |
| 30 – 39 | 82.3% | 0.88 | 9.6% |
| 40 – 49 | 88.6% | 0.95 | 7.6% |
| 50 – 59 | 91.2% | 0.97 | 6.2% |
| 60 + | 93.7% | 1.00 | 4.9% |

Age is **not** in the scorecard, yet applicants under 30 fall below the 0.8
threshold, through `EMPLOYED_YEARS` (young people have short job tenure) and the
external scores. Their higher default rate (11.3%) means the score is
risk-consistent, so this is not necessarily unlawful (US ECOA, for example, allows
age-related factors in an empirically derived system as long as older applicants
are not disadvantaged). But it is a decision for the business and compliance
teams, not for the modeller alone. Options include a separate young-applicant
strategy, a lower cut-off with smaller limits, or accepting the gap with
documented justification.

## 9. Summary for the model committee

| Question | Answer |
|---|---|
| Is it accurate? | AUC 0.747 / Gini 0.49 / KS 0.37 on the hold-out, no overfitting |
| Is it calibrated? | yes, predicted PD matches observed default by decile |
| Is it stable? | score PSI 0.006 vs the later Kaggle population |
| Can we explain each decision? | yes, integer points and top-3 reason codes |
| Is it fair? | gender passes the 4/5 rule; under-30s do not, needs a policy decision |
| Main risk | 0.034 AUC depends on external scores the bank does not control |

**Next (stage 3):** train XGBoost on the same samples, explain it with SHAP, and
compare accuracy, stability, reason codes and fairness side by side, to show what
the scorecard gives up and what it gains.

## Reproduce

```bash
pip install -r requirements.txt && pip install -e .
python -m hcrisk.build_features   # if data/processed is empty (see stage 1)
python -m hcrisk.scorecard        # ~10 min; writes figures/ and tables/
```
