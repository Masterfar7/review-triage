WITH flagged AS (
    SELECT r.review_id, r.text, s.source, s.channel, p.negative_score
    FROM reviews AS r
    JOIN predictions AS p ON p.review_id = r.review_id
    JOIN sources AS s ON s.source = r.source
    WHERE p.prediction = 0
),
ranked AS (
    SELECT *,
           ROW_NUMBER() OVER (
               PARTITION BY source
               ORDER BY negative_score DESC, review_id
           ) AS channel_rank
    FROM flagged
)
SELECT channel, channel_rank, text, negative_score
FROM ranked
ORDER BY negative_score DESC, review_id;
