-- =====================================================================
-- feat_cc: monthly snapshots of previous Home Credit credit cards.
-- Utilisation (balance / limit) is one of the classic scorecard variables.
-- pay_to_min is NULL in months with no minimum payment due. LEAST() skips NULLs
-- in DuckDB, so LEAST(NULL, 10) would return 10 and count those months as
-- "paid 10x the minimum"; the cap is applied only where a minimum was due.
-- AMT_DRAWINGS_ATM_CURRENT is NULL in 20% of the months, all of them months with
-- total drawings of 0. Those are zeros: AVG() would skip them and overstate cash use.
-- =====================================================================
CREATE OR REPLACE TABLE feat_cc AS
WITH m AS (
    SELECT *,
        AMT_BALANCE / NULLIF(AMT_CREDIT_LIMIT_ACTUAL, 0)            AS utilisation,
        AMT_PAYMENT_TOTAL_CURRENT / NULLIF(AMT_INST_MIN_REGULARITY, 0) AS pay_to_min,
        COALESCE(AMT_DRAWINGS_ATM_CURRENT,
                 CASE WHEN AMT_DRAWINGS_CURRENT = 0 THEN 0 END)     AS atm_drawings
    FROM raw_credit_card_balance
)
SELECT
    SK_ID_CURR,
    COUNT(DISTINCT SK_ID_PREV)                                  AS CC_N_CARDS,
    COUNT(*)                                                    AS CC_N_MONTHS,
    AVG(utilisation)                                            AS CC_AVG_UTILISATION,
    MAX(utilisation)                                            AS CC_MAX_UTILISATION,
    AVG(utilisation) FILTER (WHERE MONTHS_BALANCE >= -6)        AS CC_AVG_UTILISATION_LAST_6M,
    AVG(atm_drawings)                                           AS CC_AVG_ATM_DRAWINGS,
    AVG(LEAST(pay_to_min, 10)) FILTER (WHERE pay_to_min IS NOT NULL)
                                                                AS CC_AVG_PAY_TO_MIN,   -- capped
    MAX(SK_DPD_DEF)                                             AS CC_MAX_DPD_DEF,
    AVG((SK_DPD_DEF > 0)::INTEGER)                              AS CC_SHARE_MONTHS_DPD
FROM m
GROUP BY SK_ID_CURR;
