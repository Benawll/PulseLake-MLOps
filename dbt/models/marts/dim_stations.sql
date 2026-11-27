{{ config(materialized='table') }}

with events as (
    select * from {{ ref('stg_ev_telemetry') }}
)

select
    station_id,
    count(distinct connector_id) as connector_count,
    count(*) as total_events,
    sum(is_fault) as total_fault_events,
    round(cast(sum(is_fault) as {{ dbt.type_float() }}) / nullif(count(*), 0), 4) as lifetime_fault_rate,
    round(avg(power_kw), 2) as avg_power_kw,
    min(event_timestamp) as first_seen_at,
    max(event_timestamp) as last_seen_at
from events
group by station_id
