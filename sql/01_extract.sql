-- Keep bank account and credit card complaints that have a published narrative.
COPY (
    SELECT
        CAST("Complaint ID" AS BIGINT)      AS complaint_id,
        CAST("Date received" AS DATE)       AS date_received,
        "Product"                           AS product,
        "Sub-product"                       AS sub_product,
        "Issue"                             AS issue,
        "Sub-issue"                         AS sub_issue,
        "Company response to consumer"      AS company_response,
        "Consumer complaint narrative"      AS narrative
    FROM read_csv('{csv}', header = true, all_varchar = true, quote = '"', escape = '"',
                  max_line_size = 10000000)
    WHERE "Product" IN ('Checking or savings account', 'Credit card')
      AND length(trim(coalesce("Consumer complaint narrative", ''))) > 0
) TO '{parquet}' (FORMAT parquet);
