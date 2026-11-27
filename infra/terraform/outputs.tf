output "silver_dataset_id" {
  description = "BigQuery Silver dataset ID"
  value       = module.bigquery_lakehouse.silver_dataset_id
}

output "gold_dataset_id" {
  description = "BigQuery Gold dataset ID"
  value       = module.bigquery_lakehouse.gold_dataset_id
}

output "telemetry_table_id" {
  description = "Partitioned and clustered BigQuery Silver telemetry table ID"
  value       = module.bigquery_lakehouse.telemetry_table_id
}
