{{
    config(
        materialized='table',
        partition_by={
            "field": "event_hour",
            "data_type": "timestamp",
            "granularity": "day"
        },
        cluster_by=["station_id"]
    )
}}

with events as (
    select * from {{ ref('stg_ev_telemetry') }}
),

hourly as (
    select
        station_id,
        event_hour,
        count(*) as event_count,
        round(avg(power_kw), 2) as avg_power_kw,
        round(max(power_kw), 2) as max_power_kw,
        round(avg(voltage_v), 2) as avg_voltage_v,
        round(avg(temperature_c), 2) as avg_temperature_c,
        round(avg(soc_percent), 2) as avg_soc_percent,
        sum(is_fault) as fault_count,
        sum(is_charging) as charging_count
    from events
    group by station_id, event_hour
)

select
    {{ dbt.concat(['station_id', "'_'", 'cast(event_hour as ' ~ dbt.type_string() ~ ')']) }} as station_hour_id,
    station_id,
    event_hour,
    event_count,
    avg_power_kw,
    max_power_kw,
    avg_voltage_v,
    avg_temperature_c,
    avg_soc_percent,
    fault_count,
    charging_count,
    round(cast(fault_count as {{ dbt.type_float() }}) / nullif(event_count, 0), 4) as fault_rate,
    round(cast(charging_count as {{ dbt.type_float() }}) / nullif(event_count, 0), 4) as charging_ratio
from hourly
