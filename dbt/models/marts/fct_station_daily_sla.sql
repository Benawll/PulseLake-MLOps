{{
    config(
        materialized='table',
        partition_by={
            "field": "event_date",
            "data_type": "date",
            "granularity": "day"
        },
        cluster_by=["station_id", "sla_status"]
    )
}}

with events as (
    select * from {{ ref('stg_ev_telemetry') }}
),

daily as (
    select
        station_id,
        event_date,
        count(*) as total_events,
        sum(is_fault) as fault_events,
        sum(is_charging) as charging_events,
        round(avg(power_kw), 2) as avg_power_kw,
        round(max(temperature_c), 2) as max_temperature_c
    from events
    group by station_id, event_date
),

scored as (
    select
        {{ dbt.concat(['station_id', "'_'", 'cast(event_date as ' ~ dbt.type_string() ~ ')']) }} as station_day_id,
        station_id,
        event_date,
        total_events,
        fault_events,
        charging_events,
        avg_power_kw,
        max_temperature_c,
        round((1.0 - cast(fault_events as {{ dbt.type_float() }}) / nullif(total_events, 0)) * 100.0, 2) as availability_pct
    from daily
)

select
    *,
    case
        when availability_pct >= 95.0 then 'HEALTHY'
        when availability_pct >= 90.0 then 'DEGRADED'
        else 'CRITICAL'
    end as sla_status
from scored
