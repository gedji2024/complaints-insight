-- One row per complaint in the study window: harmonised label, model text, time split.
CREATE OR REPLACE TABLE complaints AS
WITH source AS (
    SELECT *
    FROM read_parquet('{interim}/CCDB_Export_*.parquet')
    WHERE date_received BETWEEN DATE '2024-10-01' AND DATE '2026-07-31'
),
cleaned AS (
    SELECT
        *,
        -- Remove CFPB redaction marks (XXXX, XX/XX/XXXX, "XX/XX/year>") and extra spaces.
        trim(regexp_replace(
            regexp_replace(narrative, '\bX{{2,}}[X/]*(year>|[0-9]{{2,4}})?', ' ', 'g'),
            '\s+', ' ', 'g')) AS text
    FROM source
)
SELECT
    complaint_id,
    date_received,
    CAST(date_trunc('month', date_received) AS DATE) AS month,
    product,
    -- The complaint form sends "problem with credit report" answers to the credit reporting
    -- issue list. These rare names form a single class here.
    CASE WHEN issue IN (
        'Incorrect information on your report',
        'Problem with a company''s investigation into an existing problem',
        'Improper use of your report',
        'Credit monitoring or identity theft protection services',
        'Problem with fraud alerts or security freezes',
        'Unable to get your credit report or credit score'
    ) THEN 'Problem with a credit report or credit score' ELSE issue END AS label,
    sub_issue,
    company_response,
    narrative,
    text,
    len(string_split(text, ' ')) AS n_words,
    CASE WHEN date_received < DATE '2026-01-01' THEN 'train'
         WHEN date_received < DATE '2026-03-01' THEN 'val'
         ELSE 'test' END AS split
FROM cleaned
ORDER BY date_received, complaint_id;
