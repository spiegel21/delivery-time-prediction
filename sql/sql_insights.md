# SQL Insights

Additional questions worth answering for the Ops team, beyond the five core
queries in `sql_queries.sql`. Queries reference the same schema (`deliveries`, `delivery_persons`,
`restaurants`, `orders`) used there.

## 1. How much of delivery time is preparation vs. transit?

`delivery_time_min` bundles kitchen prep and road transit into one number. If
`restaurants.avg_preparation_time_min` is trustworthy, decomposing the two is
one of the highest-leverage things Ops can do, because the fix for "the
kitchen is slow" (chase the restaurant) is completely different from the fix
for "the road is slow" (reroute / re-staff drivers).

```sql
SELECT
    r.area,
    r.cuisine_type,
    ROUND(AVG(r.avg_preparation_time_min)::NUMERIC, 2) AS avg_prep_min,
    ROUND(AVG(d.delivery_time_min), 2) AS avg_total_min,
    ROUND((AVG(d.delivery_time_min) - AVG(r.avg_preparation_time_min)::NUMERIC), 2) AS implied_transit_min
FROM deliveries d
JOIN orders o ON o.delivery_id = d.delivery_id
JOIN restaurants r ON r.restaurant_id = o.restaurant_id
GROUP BY r.area, r.cuisine_type
ORDER BY implied_transit_min DESC;
```

## 2. Which restaurant areas are systematically under-resourced with drivers?

A high `delivery_distance_km` relative to peers in the same area, combined
with a high delivery-person headcount growth lag, is a proxy for "we don't
have enough drivers assigned near this restaurant cluster."

```sql
SELECT
    d.restaurant_area,
    COUNT(DISTINCT d.delivery_person_id) AS active_drivers_serving_area,
    COUNT(*) AS num_deliveries,
    ROUND(COUNT(*)::NUMERIC / NULLIF(COUNT(DISTINCT d.delivery_person_id), 0), 2) AS deliveries_per_driver,
    ROUND(AVG(d.delivery_distance_km)::NUMERIC, 2) AS avg_distance_km,
    ROUND(AVG(d.delivery_time_min), 2) AS avg_delivery_time_min
FROM deliveries d
JOIN delivery_persons dp ON dp.delivery_person_id::VARCHAR = d.delivery_person_id
WHERE dp.is_active = TRUE
GROUP BY d.restaurant_area
ORDER BY deliveries_per_driver DESC;
```

A high `deliveries_per_driver` paired with a high `avg_delivery_time_min`
flags a capacity-constrained area — the fix is headcount, not routing.

## 3. Does weather x traffic interact, or are they independent risk factors?

Bad weather often *causes* bad traffic, so treating them as independent
features in the model (and independent levers operationally) could double
count the same root cause. This checks whether the interaction term matters.

```sql
SELECT
    weather_condition,
    traffic_condition,
    COUNT(*) AS num_deliveries,
    ROUND(AVG(delivery_time_min), 2) AS avg_delivery_time_min,
    ROUND(STDDEV(delivery_time_min), 2) AS stddev_delivery_time_min
FROM deliveries
GROUP BY weather_condition, traffic_condition
ORDER BY weather_condition, avg_delivery_time_min DESC;
```

If `avg_delivery_time_min` for (bad weather, low traffic) is close to
(good weather, low traffic), weather's effect is mostly *mediated through*
traffic rather than additive — relevant both for the model (avoid double
counting collinear features) and for Ops (fixing traffic routing may buy back
most of the weather penalty).

## 4. Is delivery rating actually correlated with delivery time, or are customers rating something else?

The business assumption "slow delivery = unhappy customer" is testable and
worth checking before it's used to justify investment.

```sql
SELECT
    WIDTH_BUCKET(delivery_time_min, 0, 120, 12) AS delivery_time_bucket_10min,
    COUNT(*) AS num_deliveries,
    ROUND(AVG(delivery_rating)::NUMERIC, 2) AS avg_rating
FROM deliveries
WHERE delivery_rating IS NOT NULL
GROUP BY delivery_time_bucket_10min
ORDER BY delivery_time_bucket_10min;
```

Plotting `avg_rating` against the bucket reveals whether the relationship is
linear, has a "cliff" (rating collapses only past some threshold — actionable
as an SLA target), or is flat (rating is driven by something else, e.g. food
quality, and delivery-time investment won't move satisfaction).

## 5. New hires vs. tenured drivers — is there an onboarding/ramp effect?

```sql
SELECT
    CASE
        WHEN dp.hired_date >= d.order_placed_at - INTERVAL '30 days' THEN '0-30 days tenure'
        WHEN dp.hired_date >= d.order_placed_at - INTERVAL '90 days' THEN '31-90 days tenure'
        ELSE '90+ days tenure'
    END AS tenure_bucket,
    COUNT(*) AS num_deliveries,
    ROUND(AVG(d.delivery_time_min), 2) AS avg_delivery_time_min
FROM deliveries d
JOIN delivery_persons dp ON dp.delivery_person_id::VARCHAR = d.delivery_person_id
WHERE dp.is_active = TRUE
GROUP BY tenure_bucket
ORDER BY tenure_bucket;
```

If new hires are meaningfully slower, that's an operational lever (training,
route familiarization) that's cheaper than hiring more people, and it also
matters for the model: `hired_date`-derived tenure could be a useful feature
that isn't in the raw Kaggle dataset but would be in the real system.

## 6. Order size/value vs. delivery time — do large or high-value orders get deprioritized or delayed?

```sql
SELECT
    WIDTH_BUCKET(o.items_count, 0, 20, 5) AS items_count_bucket,
    COUNT(*) AS num_deliveries,
    ROUND(AVG(o.order_value)::NUMERIC, 2) AS avg_order_value,
    ROUND(AVG(d.delivery_time_min), 2) AS avg_delivery_time_min
FROM deliveries d
JOIN orders o ON o.delivery_id = d.delivery_id
GROUP BY items_count_bucket
ORDER BY items_count_bucket;
```

This checks a plausible-but-unverified Ops hypothesis: large orders take
longer to assemble in the kitchen (more prep, more packaging), which shows up
as delivery delay even though it isn't the driver's fault.

## Why these six

Each targets a different lever Ops actually controls: kitchen vs. road
(#1), driver staffing allocation (#2), whether weather is a real or mediated
cause (#3), whether the KPI they're optimizing (rating) is even the right
one (#4), training/onboarding (#5), and kitchen throughput at high order
volume (#6). The five core queries answer "where and who," these answer
"why and what to do about it."
