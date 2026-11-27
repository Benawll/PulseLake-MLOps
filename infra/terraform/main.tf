module "bigquery_lakehouse" {
  source = "./modules/bigquery_lakehouse"

  project_id     = var.project_id
  region         = var.region
  environment    = var.environment
  dataset_prefix = var.dataset_prefix
}
