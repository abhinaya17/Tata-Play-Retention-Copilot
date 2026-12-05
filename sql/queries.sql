
-- Q1: Revenue by plan
SELECT
    p.plan_id,
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue_inr,
    AVG(r.amount_inr) AS average_recharge_inr,
    COUNT(DISTINCT s.subscriber_id) AS distinct_subscribers
FROM plans p
JOIN subscribers s
    ON p.plan_id = s.plan_id
JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
WHERE r.status = 'success'
GROUP BY p.plan_id, p.plan_name
ORDER BY total_revenue_inr DESC;


-- Q2: Subscribers who never had a successful recharge
SELECT
    COUNT(*) AS never_successful_subscribers,
    SUM(CASE WHEN s.tenure_months = 0 THEN 1 ELSE 0 END)
        AS zero_tenure_subscribers
FROM subscribers s
LEFT JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
    AND r.status = 'success'
WHERE r.subscriber_id IS NULL;


-- Q3: Rank subscribers by successful recharge spending within each city
SELECT
    city,
    subscriber_id,
    total_spend,
    RANK() OVER (
        PARTITION BY city ORDER BY total_spend DESC
    ) AS spend_rank,
    DENSE_RANK() OVER (
        PARTITION BY city ORDER BY total_spend DESC
    ) AS dense_spend_rank,
    ROW_NUMBER() OVER (
        PARTITION BY city ORDER BY total_spend DESC, subscriber_id
    ) AS row_number
FROM (
    SELECT
        s.city,
        s.subscriber_id,
        COALESCE(SUM(r.amount_inr), 0) AS total_spend
    FROM subscribers s
    LEFT JOIN recharges r
        ON s.subscriber_id = r.subscriber_id
        AND r.status = 'success'
    GROUP BY s.city, s.subscriber_id
)
ORDER BY city, spend_rank, subscriber_id;


-- Q4: Running total of successful recharges for TP00010
SELECT
    recharge_id,
    subscriber_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (
        ORDER BY recharge_date, recharge_id
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS running_total
FROM recharges
WHERE subscriber_id = 'TP00010'
AND status = 'success'
ORDER BY recharge_date, recharge_id;
