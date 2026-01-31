# Terraform variables for GCP infrastructure

variable "project_id" {
  description = "GCP Project ID"
  type        = string
}

variable "project_name" {
  description = "Project name prefix"
  type        = string
  default     = "skin-lesion-ml"
}

variable "region" {
  description = "GCP region"
  type        = string
  default     = "europe-west1"
}

variable "zone" {
  description = "GCP zone"
  type        = string
  default     = "europe-west1-b"
}

variable "environment" {
  description = "Environment (dev, staging, prod)"
  type        = string
  default     = "prod"
}

# GKE variables
variable "gke_num_nodes" {
  description = "Number of GKE nodes"
  type        = number
  default     = 2
}

variable "gke_machine_type" {
  description = "GKE node machine type"
  type        = string
  default     = "n1-standard-2"
}

variable "gke_preemptible" {
  description = "Use preemptible nodes (cheaper but can be terminated)"
  type        = bool
  default     = false
}

# Networking
variable "network_cidr" {
  description = "CIDR for VPC network"
  type        = string
  default     = "10.0.0.0/20"
}

# Model configuration
variable "model_version" {
  description = "Model version to deploy"
  type        = string
  default     = "latest"
}

# Monitoring
variable "enable_monitoring" {
  description = "Enable Cloud Monitoring"
  type        = bool
  default     = true
}

variable "enable_logging" {
  description = "Enable Cloud Logging"
  type        = bool
  default     = true
}

# Security
variable "enable_binary_authorization" {
  description = "Enable binary authorization for GKE"
  type        = bool
  default     = true
}

variable "enable_network_policy" {
  description = "Enable network policy for GKE"
  type        = bool
  default     = true
}
