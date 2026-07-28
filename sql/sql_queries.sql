-- 1
SELECT
    customer_area,
    COUNT(*) AS num_deliveries,
    ROUND(AVG(delivery_time_min), 2) AS avg_delivery_time_min
FROM deliveries
WHERE order_placed_at >= NOW() - INTERVAL '30 days'
GROUP BY customer_area
ORDER BY avg_delivery_time_min DESC
LIMIT 5;

-- 2
SELECT
    d.restaurant_area,
    r.cuisine_type,
    d.traffic_condition,
    COUNT(*) AS num_deliveries,
    ROUND(AVG(d.delivery_time_min), 2) AS avg_delivery_time_min
FROM deliveries d
JOIN orders o ON o.delivery_id = d.delivery_id
JOIN restaurants r ON r.restaurant_id = o.restaurant_id
GROUP BY d.restaurant_area, r.cuisine_type, d.traffic_condition
ORDER BY d.restaurant_area, r.cuisine_type, avg_delivery_time_min DESC;

-- 3
SELECT
    dp.delivery_person_id,
    dp.name,
    dp.region,
    COUNT(*) AS num_deliveries,
    ROUND(AVG(d.delivery_time_min), 2) AS avg_delivery_time_min
FROM deliveries d
JOIN delivery_persons dp
  ON dp.delivery_person_id::VARCHAR = d.delivery_person_id
WHERE dp.is_active = TRUE
GROUP BY dp.delivery_person_id, dp.name, dp.region
HAVING COUNT(*) >= 50
ORDER BY avg_delivery_time_min ASC
LIMIT 10;

-- 4
SELECT
    d.restaurant_area,
    SUM(o.order_value) AS total_order_value,
    COUNT(*) AS num_orders,
    ROUND(AVG(o.order_value)::NUMERIC, 2) AS avg_order_value
FROM deliveries d
JOIN orders o ON o.delivery_id = d.delivery_id
WHERE d.order_placed_at >= NOW() - INTERVAL '3 months'
GROUP BY d.restaurant_area
ORDER BY total_order_value DESC
LIMIT 1;

-- 5
WITH monthly AS (
    SELECT
        d.delivery_person_id,
        DATE_TRUNC('month', d.order_placed_at) AS month,
        AVG(d.delivery_time_min) AS avg_delivery_time_min
    FROM deliveries d
    GROUP BY d.delivery_person_id, DATE_TRUNC('month', d.order_placed_at)
),
indexed AS (
    SELECT
        delivery_person_id,
        avg_delivery_time_min,
        (EXTRACT(YEAR FROM month) * 12 + EXTRACT(MONTH FROM month))::int AS month_idx
    FROM monthly
),
trend AS (
    SELECT
        delivery_person_id,
        COUNT(*) AS num_months,
        regr_slope(avg_delivery_time_min, month_idx) AS slope_min_per_month
    FROM indexed
    GROUP BY delivery_person_id
    HAVING COUNT(*) >= 3
)
SELECT
    dp.delivery_person_id,
    dp.name,
    t.num_months,
    ROUND(t.slope_min_per_month::NUMERIC, 4) AS slope_min_per_month
FROM trend t
JOIN delivery_persons dp
  ON dp.delivery_person_id::VARCHAR = t.delivery_person_id
WHERE t.slope_min_per_month > 0.5
ORDER BY slope_min_per_month DESC;
