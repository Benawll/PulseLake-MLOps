{{ config(materialized='view') }}

with source_events as (
    select
        event_id,
        station_id,
        connector_id,
        cast(event_timestamp as timestamp) as event_timestamp,
        cast(event_timestamp as date) as event_date,
        {{ dbt.date_trunc('hour', 'event_timestamp') }} as event_hour,
        cast(power_kw as {{ dbt.type_float() }}) as power_kw,
        cast(voltage_v as {{ dbt.type_float() }}) as voltage_v,
        cast(temperature_c as {{ dbt.type_float() }}) as temperature_c,
        cast(soc_percent as {{ dbt.type_float() }}) as soc_percent,
        connector_status,
        case when connector_status = 'FAULT' then 1 else 0 end as is_fault,
        case when connector_status = 'CHARGING' then 1 else 0 end as is_charging
    from {{ source('pulselake_silver', 'ev_telemetry_events') }}
)

select * from source_events
