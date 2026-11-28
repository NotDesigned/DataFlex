-- Focused queries complement the installed torchprofiler-trace-analysis presets.
-- Run: trace_processor query -f reports/profile_queries.sql path/to/trace.json
-- Host ranges are elapsed CPU time and are inclusive, so do not sum nested rows.
SELECT name, COUNT(*) AS calls,
       ROUND(SUM(dur) / 1e6, 3) AS inclusive_total_ms,
       ROUND(AVG(dur) / 1e6, 3) AS average_ms,
       ROUND(MAX(dur) / 1e6, 3) AS maximum_ms
FROM slice
WHERE dur > 0 AND category = 'user_annotation'
  AND (name GLOB 'dataflex/*' OR name GLOB 'ProfilerStep#*')
GROUP BY name ORDER BY inclusive_total_ms DESC;

-- Chronological scopes expose whether a mixture update coincides with data wait.
SELECT name, ROUND((ts - (SELECT MIN(ts) FROM slice)) / 1e6, 3) AS start_ms,
       ROUND(dur / 1e6, 3) AS elapsed_ms
FROM slice
WHERE dur > 0 AND category = 'user_annotation'
  AND (name GLOB 'dataflex/*' OR name GLOB 'ProfilerStep#*')
ORDER BY ts;

-- Aggregate kernel work; the sum can overlap across CUDA streams.
SELECT name, COUNT(*) AS calls,
       ROUND(SUM(dur) / 1e6, 3) AS summed_kernel_ms
FROM slice WHERE dur > 0 AND category GLOB '*kernel*'
GROUP BY name ORDER BY summed_kernel_ms DESC LIMIT 15;

-- Merge overlapping intervals before reporting wall time containing any kernel.
-- This is activity visible on the profiled device, not achieved FLOPs or rank balance.
WITH kernels AS (
  SELECT ts, ts + dur AS end_ts FROM slice
  WHERE dur > 0 AND category GLOB '*kernel*'
), preceding AS (
  SELECT *, MAX(end_ts) OVER (
    ORDER BY ts, end_ts ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
  ) AS previous_end FROM kernels
), groups AS (
  SELECT *, SUM(CASE WHEN previous_end IS NULL OR ts > previous_end THEN 1 ELSE 0 END)
    OVER (ORDER BY ts, end_ts) AS group_id FROM preceding
), merged AS (
  SELECT MIN(ts) AS begin_ts, MAX(end_ts) AS end_ts FROM groups GROUP BY group_id
), bounds AS (
  SELECT MIN(ts) AS begin_ts, MAX(ts + dur) AS end_ts
  FROM slice WHERE dur > 0 AND category GLOB '*kernel*'
)
SELECT ROUND(SUM(merged.end_ts - merged.begin_ts) / 1e6, 3) AS kernel_active_ms,
       ROUND((bounds.end_ts - bounds.begin_ts) / 1e6, 3) AS kernel_span_ms,
       ROUND(100.0 * SUM(merged.end_ts - merged.begin_ts) /
             NULLIF(bounds.end_ts - bounds.begin_ts, 0), 3) AS kernel_span_active_percent
FROM merged CROSS JOIN bounds;
