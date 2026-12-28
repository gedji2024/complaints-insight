-- Keep the first complaint of every near-duplicate group, and at least 10 words.
COPY (
    SELECT c.*
    FROM complaints c
    JOIN kept k USING (complaint_id)
    ORDER BY c.date_received, c.complaint_id
) TO '{out}' (FORMAT parquet);
