-- Singular test: ensure no out-of-range Silver telemetry values reach dbt staging
select
    event_id,
    power_kw,
    voltage_v,
    soc_percent
from {{ ref('stg_ev_telemetry') }}
where power_kw < 0
   or power_kw > 350
   or voltage_v < 180
   or voltage_v > 1000
   or soc_percent < 0
   or soc_percent > 100
