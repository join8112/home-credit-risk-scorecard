# 03 · Scorecard vs XGBoost: Accuracy, Explainability and Regulation

> **中文摘要**
> 本階段在**完全相同的訓練／保留樣本**上訓練兩個 XGBoost，與第 2 階段的評分卡比較：
> - **XGBoost monotone**：只用評分卡的 8 個變數，並加上與評分卡同方向的單調限制 → 用來區分「演算法」本身的貢獻。
> - **XGBoost full**：使用全部 186 個穩定特徵、不加限制 → 代表「機器學習最大潛力」。
>
> 主要結果（保留樣本 92,254 人）：
> | 模型 | AUC | KS | 拒絕 15% 時擋下的違約戶 | 最大利潤（相對評分卡）|
> |---|---|---|---|---|
> | 評分卡 | 0.747 | 0.373 | 41.6% | 基準 |
> | XGBoost monotone | 0.752 | 0.379 | 42.7% | +1.1% |
> | XGBoost full | **0.787** | **0.438** | **48.4%** | **+5.9%** |
>
> 解讀：
> 1. **同樣 8 個變數時，XGBoost 只比評分卡多 0.005 AUC**，代表評分卡的 WOE 分箱已經把這些變數的非線性關係抓得差不多；**真正的提升來自「用更多特徵」**（+0.035 AUC）。
> 2. 三個模型的校準、穩定性（PSI ≤ 0.007）與公平性（性別、年齡的核准率比）都相近，XGBoost 並沒有比較「不公平」或「不穩定」。但 XGBoost full 直接使用了年齡與婚姻狀態，正式上線前必須移除或提出正當理由。
> 3. **可解釋性的代價**：XGBoost full 需要 41 個特徵才能解釋 80% 的 SHAP 貢獻；7 個數值型評分卡變數中有 3 個的效果方向會在不同區間反轉；評分卡拒絕的人中有 31% 會被 XGBoost 核准；而且模型可能用 AMT_ANNUITY 與 AMT_GOODS_PRICE「重建」我們因穩定性而刪掉的貸款期數變數。
> 4. **監理面**：歐盟 AI Act 將個人信用評分列為高風險 AI；美國 ECOA／Reg B 要求「具體」的拒貸理由，用評分系統拒貸時也適用（CFPB 2022 年針對複雜模型的通函已於 2025 年 5 月撤回，但規定本身仍在）；台灣金管會《金融業運用人工智慧(AI)指引》強調可解釋性與公平性。SHAP 可以提供個別理由，但它是對模型的「近似說明」，驗證成本高。
> 5. **建議**：以評分卡作為核准決策的**主模型（champion）**，XGBoost 作為**挑戰者模型（challenger）**，用來發掘評分卡漏掉的特徵（如 POS 還款月數、月付金額）、做監控與分群策略；若要直接上線 XGBoost，應採用單調限制版本並建立 SHAP 拒貸理由流程。

---

## 1. Setup

Code: [`src/hcrisk/compare.py`](../src/hcrisk/compare.py), run with
`python -m hcrisk.compare` after the scorecard (about 25 minutes on 4 CPUs).

All three models use **exactly the same samples** as stage 2 (the script asserts
the hold-out IDs match): 215k development applicants, of which 80% are used to fit
and 20% to choose hyperparameters with early stopping, and the same 92k hold-out.

| Model | Inputs | Constraints | Purpose |
|---|---|---|---|
| **A. Scorecard** | 8 WOE-binned features | monotonic bins, integer points | the bank standard (stage 2) |
| **B. XGBoost monotone** | the same 8 features, raw values | monotone in the scorecard's direction | isolates the gain from the *algorithm* |
| **C. XGBoost full** | all 186 stable candidates (same stage-1 and PSI exclusions) | none | the gain from algorithm **plus** all features |

XGBoost: histogram trees, learning rate 0.05, row subsample 0.8, column subsample
0.5, L2 = 5, native categorical handling. Depth 3 to 5 was compared on the
validation fold: depth 5 won for the monotone model (255 trees) and depth 3 for the
full model (1,086 trees). For the full model it was nearly a tie, with validation AUC
0.7822 to 0.7827 across the three depths. Gender stays excluded from every model.

## 2. Accuracy

| Model | Hold-out AUC | Gini | KS | Development AUC | Brier |
|---|---:|---:|---:|---:|---:|
| A. Scorecard | 0.747 | 0.494 | 0.373 | 0.747 | 0.0686 |
| B. XGBoost monotone | 0.752 | 0.504 | 0.379 | 0.755 | 0.0682 |
| C. XGBoost full | **0.787** | **0.574** | **0.438** | 0.822 | **0.0657** |

Two separate effects:

- **Algorithm alone (A → B): +0.005 AUC.** Given the same 8 variables, gradient
  boosting barely beats a binned logistic model. The WOE bins already capture the
  non-linear shape of each variable, and with 8 roughly independent inputs there
  are few interactions left to find.
- **More features (B → C): +0.035 AUC.** The real gain comes from letting the
  model use 186 features at once, including many weak ones that stepwise selection
  rejected one at a time.

The full model's development AUC (0.822) is well above its hold-out AUC. That gap
is normal for boosting and is why every decision here uses the hold-out.

## 3. Does the extra AUC make money?

AUC is not a business metric. The profit curve uses deliberately simple, stated
assumptions: an approved good loan earns **8%** of the credit amount over its life,
and an approved bad loan loses **45%** of it (the Basel foundation-IRB LGD for
senior unsecured exposures). Applicants are approved from safest to riskiest.

![Profit curve](figures/11_profit_curve.png)

| Model | Optimal approval rate | Max profit | vs scorecard | Defaulters caught at 15% decline | Default rate of approved |
|---|---:|---:|---:|---:|---:|
| A. Scorecard | 83.9% | 2.479 bn | – | 41.6% | 5.54% |
| B. XGBoost monotone | 85.8% | 2.506 bn | +1.1% | 42.7% | 5.44% |
| C. XGBoost full | 85.6% | **2.627 bn** | **+5.9%** | **48.4%** | **4.90%** |

"15% decline" means exactly 15% for every model. Integer scores have many ties, so
the scorecard's own cut-off (538, stage 2) declines only 14.9%; here applicants tied
at the threshold are split at random, otherwise the scorecard would be compared at a
more lenient policy than the XGBoost models.

On this hold-out, the full model is worth about 6% more profit, roughly
**147 million** in the local currency on 92k applications. Scaled to a real loan book,
that is a material number, and it is why the question "why not use XGBoost?"
is a fair one.

## 4. Calibration, stability and fairness: no clear loser

| Model | Mean PD ÷ actual default rate | Score PSI, Kaggle test vs development |
|---|---:|---:|
| A. Scorecard | 1.01 | 0.007 |
| B. XGBoost monotone | 1.00 | 0.007 |
| C. XGBoost full | 1.00 | 0.005 |

All three are well calibrated on average and stable on the later population
(PSI far below 0.1), because the unstable features were removed before any model
saw them. The scorecard's 1% overestimate comes from rounding the points to
integers; the unrounded model gives 1.00. Its PSI is 0.006 in stage 2 and 0.007 here
because the score is binned as a risk, in the opposite direction, so applicants tied at
a bin edge fall on the other side.

Fairness at the same policy (decline the riskiest 15%), using the adverse impact
ratio (approval rate ÷ best group's approval rate):

| Group | Scorecard | XGBoost monotone | XGBoost full |
|---|---:|---:|---:|
| Male vs female | 0.94 | 0.94 | 0.93 |
| Age < 30 | 0.73 | 0.73 | 0.77 |
| Age 30–39 | 0.88 | 0.86 | 0.85 |

The outcome gaps are **not** larger for the black-box model: the under-30 gap
exists in all three, because young applicants really do default more (11.3%). How
each model gets there differs. The scorecard and model B never see age and pick it
up through job tenure and the external scores. Model C **uses age directly**:
`AGE_YEARS` is among its inputs and ranks 14th by |SHAP|. The male/female ratio
drops a little with XGBoost full but stays above 0.8.

Similar outcomes do not make the inputs acceptable. Only gender was removed up
front, so model C also splits on `NAME_FAMILY_STATUS` (marital status), a
prohibited basis under the US ECOA, which allows age only under conditions. A
production version would have to drop these inputs or justify them. The scorecard
uses neither.

## 5. Explaining XGBoost with SHAP

SHAP (SHapley Additive exPlanations) splits each prediction into a contribution
per feature, in log-odds, so that the contributions plus a base value add up to
the model's output. For tree models it is exact and fast (TreeSHAP, computed here
with XGBoost's native `pred_contribs`).

### 5.1 Global: which features matter?

![SHAP importance](figures/12_shap_importance.png)

The external score still leads, but the influence is spread thin: the top feature
carries **10.0%** of total |SHAP|, the top 10 only **35%**, and it takes **41
features** to account for 80%. A model committee would need to review 41
variables, against 8 for the scorecard.

### 5.2 Shape: how is each feature used?

![SHAP dependence](figures/13_shap_dependence.png)

- **External score**: smooth and monotonic, the same story as the scorecard.
- **Annuity amount (`AMT_ANNUITY`)**: risk rises with the monthly payment up to
  about 40k and then flattens. Combined with `AMT_GOODS_PRICE` and `AMT_CREDIT`,
  which are also in the model, this lets the trees **reconstruct the loan term
  (credit ÷ annuity), the feature that was removed in stage 2 for instability
  (PSI 1.04).** The final score is still stable on the Kaggle test set (PSI 0.005),
  but a validator would want this documented, because the ratio is now hidden
  inside the trees rather than visible and monitored.
- **`BUREAU_ACTIVE_DEBT_RATIO`** (debt ÷ credit on active loans elsewhere): flat
  while less than about half of the credit is still owed, then risk climbs steadily
  until the loans are fully drawn.
- **`CREDIT_TO_GOODS`** (loan ÷ price of goods): risk steps up once the loan
  exceeds the goods price by about 15%, the same direction as in the scorecard.
- **`EXT_SOURCE_1`**: the full model also uses the individual external scores
  next to their mean, so the dependence on external data is even larger than the
  mean alone suggests.
- **`POS_N_MONTHS`** (length of point-of-sale loan history) is the eighth most
  important feature by |SHAP|. Stage 2 removed it as redundant with `POS_N_LOANS`
  (r = 0.85), which stepwise selection then did not pick, so it is a candidate to
  revisit.

**Monotonicity.** For the 7 numeric scorecard features, the binned SHAP mean of
the full model changes direction across deciles for three of them (twice for
`BUREAU_ACTIVE_DEBT_RATIO`, once each for `CREDIT_TO_GOODS` and `EMPLOYED_YEARS`). Most reversals are small,
but each one is a case where the model can say "a higher value is safer" in one
range and "riskier" in another. The scorecard rules this out by construction;
model B shows it can be enforced in XGBoost too, at almost no cost in AUC.

### 5.3 Local: one applicant

The same applicant used in stage 2 (ID 389379, scorecard score 534, declined):

![SHAP local example](figures/14_shap_local_example.png)

| | Scorecard reasons (points below max) | XGBoost SHAP (largest risk-increasing) |
|---|---|---|
| 1 | External score mean (−74 points) | External score mean (+0.82) |
| 2 | Education (−11) | ID document issued 19 days before the application (+0.32) |
| 3 | Years in current job (−9) | POS loan history of only 12 months (+0.18) |

The main reason is the same (a low external score, larger than the next two
reasons combined in both models); the secondary reasons differ, because XGBoost uses
features the scorecard does not have. Across all applicants that **both** models
decline, the scorecard's top reason is among XGBoost's top three SHAP reasons
**92%** of the time.

But the two models do not decline the same people: only **69%** of the
scorecard's declines are also declined by XGBoost full. Switching models would
change the decision for almost a third of today's declines, which is itself
something a bank must be able to justify.

## 6. What regulators ask, and how each model answers

| Requirement | Where it comes from | Scorecard | XGBoost + SHAP |
|---|---|---|---|
| Specific reasons for a decline | US ECOA / Reg B adverse-action notices: [12 CFR 1002.9(b)(2)](https://www.consumerfinance.gov/rules-policy/regulations/1002/9/) asks for the specific principal reasons, also when a scoring system made the decision (CFPB Circular 2022-03, which spelled this out for complex models, was [withdrawn in May 2025](https://www.consumerfinance.gov/compliance/guidance/withdrawn-guidance/); the rule still applies); GDPR Art. 13–15 & 22 "meaningful information about the logic" | points below maximum, exact and the same for everyone | SHAP gives per-applicant reasons, but they explain the model only locally and depend on the background data |
| Model validation and monitoring | US [SR 26-2](https://www.federalreserve.gov/supervisionreg/srletters/sr2602.htm) model risk management (April 2026, replaced SR 11-7; guidance that scales with the model's risk, not an enforceable standard); Basel IRB validation and use test | 8 variables, monotonic, readable on one page | 186 inputs, 1,086 trees; validation needs SHAP, PDPs, stress tests |
| High-risk AI obligations | EU AI Act (credit scoring of natural persons is high-risk, Annex III): data governance, documentation, human oversight, accuracy and robustness | straightforward to document | achievable, but documentation and monitoring cost is much higher |
| Fairness and explainability principles | Taiwan FSC *Guidelines for the Use of AI in the Financial Industry* (2024); FSC Treating Customers Fairly principles | proxies visible in the points table | proxies must be searched for with SHAP / fairness tests |
| Stable, monitorable inputs | supervisory expectations for ongoing monitoring | PSI per variable and per bin | PSI per input plus drift in SHAP attributions; derived interactions (like the hidden loan term) are hard to monitor |

None of these rules forbids machine learning. They raise the bar for evidence:
the explanation, validation and monitoring work is several times larger for model C.

## 7. Recommendation

| Option | Gain vs scorecard | Main cost | When it fits |
|---|---|---|---|
| Keep the scorecard | – | leaves ~6% profit on the table | small team, strict supervisor, need to explain every decision on paper |
| **Scorecard as champion, XGBoost as challenger** | captures most insights, no extra regulatory burden on decisions | needs a model-monitoring process | **recommended starting point** |
| Monotone XGBoost with SHAP reason codes | +1.1% profit with 8 features; more if features are added under constraints | SHAP reason-code process, extra validation | mature model-risk function |
| Unconstrained XGBoost in production | +5.9% profit | 41 features to govern, age and marital status among the inputs, direction reversals, decision changes for ~31% of declines | only with strong validation and an explicit regulatory dialogue |

The recommended path is the champion/challenger set-up:

1. Keep the **scorecard** as the decision model. It is accurate enough, stable,
   fair to the same degree as the alternatives, and fully explainable.
2. Run **XGBoost full as a challenger** on every application, and review the cases
   where the two disagree most. Those cases point to missing features:
   `POS_N_MONTHS`, payment size and recent installment behaviour are the first
   candidates to bring into the next scorecard version.
3. If the business wants the extra 6%, move to a **monotone-constrained XGBoost**
   on a governed feature list, with SHAP reason codes, before considering an
   unconstrained model.

The interview version of this: *the black box is better by about 0.04 AUC and 6%
profit, but most of that comes from using more data, not from the algorithm. A
bank can capture a large part of it while keeping a model it can explain to a
customer, an auditor and a regulator.*

## Reproduce

```bash
python -m hcrisk.scorecard   # stage 2, ~10 min, writes models/scorecard.pkl
python -m hcrisk.compare     # stage 3, ~25 min
```

Try the scorecard, cut-off and fairness trade-offs interactively in the [live dashboard](https://home-credit-risk-scorecard.streamlit.app/).
