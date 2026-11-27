locals {
  common_labels = {
    project     = "pulselake-mlops"
    environment = var.environment
    managed_by  = "terraform"
    cost_tier   = "sandbox-free"
  }
}

resource "google_bigquery_dataset" "silver" {
  dataset_id                 = "${var.dataset_prefix}_silver"
  project                    = var.project_id
  location                   = var.region
  description                = "Cleaned and Pandera-validated EV charging telemetry (Silver layer)"
  delete_contents_on_destroy = true
  labels                     = local.common_labels
}

resource "google_bigquery_dataset" "gold" {
  dataset_id                 = "${var.dataset_prefix}_gold"
  project                    = var.project_id
  location                   = var.region
  description                = "Analytics-ready aggregated tables and ML features (Gold layer)"
  delete_contents_on_destroy = true
  labels                     = local.common_labels
}

resource "google_bigquery_table" "ev_telemetry_silver" {
  dataset_id               = google_bigquery_dataset.silver.dataset_id
  table_id                 = "ev_telemetry_events"
  project                  = var.project_id
  deletion_protection      = false
  require_partition_filter = false
  description              = "Partitioned and clustered EV charging station telemetry events"
  labels                   = local.common_labels

  time_partitioning {
    type  = "DAY"
    field = "event_timestamp"
  }

  clustering = ["station_id", "connector_status"]

  schema = jsonencode([
    {
      name        = "event_id"
      type        = "STRING"
      mode        = "REQUIRED"
      description = "Unique telemetry event UUID"
    },
    {
      name        = "station_id"
      type        = "STRING"
      mode        = "REQUIRED"
      description = "Charging station identifier"
    },
    {
      name        = "connector_id"
      type        = "INT64"
      mode        = "REQUIRED"
      description = "Connector port index"
    },
    {
      name        = "event_timestamp"
      type        = "TIMESTAMP"
      mode        = "REQUIRED"
      description = "UTC event timestamp"
    },
    {
      name        = "power_kw"
      type        = "FLOAT64"
      mode        = "REQUIRED"
      description = "Instantaneous charging power in kW"
    },
    {
      name        = "voltage_v"
      type        = "FLOAT64"
      mode        = "REQUIRED"
      description = "Measured voltage in Volts"
    },
    {
      name        = "temperature_c"
      type        = "FLOAT64"
      mode        = "REQUIRED"
      description = "Charger internal temperature in Celsius"
    },
    {
      name        = "soc_percent"
      type        = "FLOAT64"
      mode        = "REQUIRED"
      description = "Vehicle State of Charge (0-100)"
    },
    {
      name        = "connector_status"
      type        = "STRING"
      mode        = "REQUIRED"
      description = "Connector state (CHARGING, IDLE, FAULT)"
    }
  ])
}
