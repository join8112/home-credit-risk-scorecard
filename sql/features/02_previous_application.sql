-- =====================================================================
-- feat_prev: the applicant's previous applications at Home Credit itself.
-- Grain in: one row per SK_ID_PREV.  Grain out: one row per SK_ID_CURR.
-- 365243 is again a sentinel in the DAYS_* columns: "has not happened yet".
-- A plain NULL is different: ~40,000 approved applications have no dates at all
-- and only 1% of them have any repayment record, so they are not running loans.
-- Credit cards (revolving loans) have no fixed term and are recorded with
-- CNT_PAYMENT = 0, so they are left out of the average term.
-- =====================================================================
CREATE OR REPLACE TABLE feat_prev AS
WITH prev AS (
    SELECT
        * REPLACE (
            NULLIF(DAYS_FIRST_DUE, 365243)   AS DAYS_FIRST_DUE,
            NULLIF(DAYS_LAST_DUE, 365243)    AS DAYS_LAST_DUE,
            NULLIF(DAYS_TERMINATION, 365243) AS DAYS_TERMINATION
        ),
        -- read from the raw columns, before the sentinel becomes NULL
        COALESCE(p.DAYS_TERMINATION = 365243
                 AND COALESCE(p.DAYS_LAST_DUE, 365243) = 365243, FALSE) AS is_running,
        -- a quarter of applicants have several decisions on their latest day, so
        -- SK_ID_PREV breaks the tie; without it the "latest" row changes per run
        ROW_NUMBER() OVER (PARTITION BY SK_ID_CURR
                           ORDER BY DAYS_DECISION DESC, SK_ID_PREV DESC) AS rn_latest
    FROM raw_previous_application AS p
    WHERE FLAG_LAST_APPL_PER_CONTRACT = 'Y'      -- drop duplicate / superseded records
)
SELECT
    SK_ID_CURR,
    COUNT(*)                                                         AS PREV_N_APPS,
    COUNT(*) FILTER (WHERE NAME_CONTRACT_STATUS = 'Approved')        AS PREV_N_APPROVED,
    COUNT(*) FILTER (WHERE NAME_CONTRACT_STATUS = 'Refused')         AS PREV_N_REFUSED,
    AVG(CASE WHEN NAME_CONTRACT_STATUS = 'Refused' THEN 1.0 ELSE 0.0 END)
                                                                     AS PREV_REFUSED_RATE,
    COUNT(*) FILTER (WHERE DAYS_DECISION >= -365)                    AS PREV_N_APPS_LAST_1Y,
    -MAX(DAYS_DECISION)                                              AS PREV_DAYS_SINCE_LAST_DECISION,
    MAX(CASE WHEN rn_latest = 1 AND NAME_CONTRACT_STATUS = 'Refused' THEN 1 ELSE 0 END)
                                                                     AS PREV_LAST_WAS_REFUSED,
    -- asked vs granted: < 1 means Home Credit gave less than requested
    AVG(AMT_CREDIT / NULLIF(AMT_APPLICATION, 0))
        FILTER (WHERE NAME_CONTRACT_STATUS = 'Approved')             AS PREV_AVG_GRANTED_TO_ASKED,
    AVG(AMT_ANNUITY) FILTER (WHERE NAME_CONTRACT_STATUS = 'Approved') AS PREV_AVG_ANNUITY,
    AVG(NULLIF(CNT_PAYMENT, 0))
        FILTER (WHERE NAME_CONTRACT_STATUS = 'Approved')             AS PREV_AVG_TERM,
    AVG(RATE_DOWN_PAYMENT)                                           AS PREV_AVG_DOWN_PAYMENT_RATE,
    COUNT(*) FILTER (WHERE NAME_YIELD_GROUP = 'high')                AS PREV_N_HIGH_YIELD,
    COUNT(*) FILTER (WHERE NAME_CONTRACT_STATUS = 'Approved' AND is_running)
                                                                     AS PREV_N_ACTIVE
FROM prev
GROUP BY SK_ID_CURR;
