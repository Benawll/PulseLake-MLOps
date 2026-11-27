output "silver_dataset_id" {
  description = "Provisioned Silver dataset ID"
  value       = google_bigquery_dataset.silver.dataset_id
}

output "gold_dataset_id" {
  description = "Provisioned Gold dataset ID"
  value       = google_bigquery_dataset.gold.dataset_id
}

output "telemetry_table_id" {
  description = "Provisioned Silver telemetry table ID"
  value       = google_bigquery_table.ev_telemetry_silver.table_id
}
