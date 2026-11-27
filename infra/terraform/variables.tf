variable "project_id" {
  description = "GCP Project ID (BigQuery Sandbox compatible, 0 EUR)"
  type        = string
  default     = "pulselake-sandbox-demo"
}

variable "region" {
  description = "GCP Region for BigQuery datasets"
  type        = string
  default     = "EU"
}

variable "environment" {
  description = "Deployment environment label"
  type        = string
  default     = "dev"
}

variable "dataset_prefix" {
  description = "Prefix for BigQuery datasets"
  type        = string
  default     = "pulselake"
}
