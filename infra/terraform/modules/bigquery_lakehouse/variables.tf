variable "project_id" {
  description = "GCP Project ID"
  type        = string
}

variable "region" {
  description = "BigQuery dataset location (e.g. EU, US)"
  type        = string
}

variable "environment" {
  description = "Environment tag (dev, prod)"
  type        = string
}

variable "dataset_prefix" {
  description = "Prefix for Medallion datasets"
  type        = string
}
