# Terraform outputs

output "project_id" {
  value       = var.project_id
  description = "GCP project ID"
}

output "region" {
  value       = var.region
  description = "GCP region"
}

output "vpc_network" {
  value       = google_compute_network.vpc.name
  description = "VPC network name"
}

output "gke_cluster_name" {
  value       = google_container_cluster.primary.name
  description = "GKE cluster name"
}

output "gke_cluster_endpoint" {
  value       = google_container_cluster.primary.endpoint
  description = "GKE cluster endpoint"
  sensitive   = true
}

output "gke_cluster_ca_certificate" {
  value       = base64decode(google_container_cluster.primary.master_auth[0].cluster_ca_certificate)
  description = "GKE cluster CA certificate"
  sensitive   = true
}

output "data_bucket_name" {
  value       = google_storage_bucket.data_bucket.name
  description = "Data storage bucket name"
}

output "data_bucket_url" {
  value       = google_storage_bucket.data_bucket.url
  description = "Data storage bucket URL"
}

output "model_bucket_name" {
  value       = google_storage_bucket.model_bucket.name
  description = "Model storage bucket name"
}

output "model_bucket_url" {
  value       = google_storage_bucket.model_bucket.url
  description = "Model storage bucket URL"
}

output "docker_repository" {
  value       = google_artifact_registry_repository.docker_repo.name
  description = "Docker repository name"
}

output "docker_repository_url" {
  value       = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.docker_repo.repository_id}"
  description = "Docker repository URL"
}

output "api_service_account" {
  value       = google_service_account.api_sa.email
  description = "API service account email"
}

output "gke_service_account" {
  value       = google_service_account.gke_sa.email
  description = "GKE service account email"
}

output "kms_keyring" {
  value       = google_kms_key_ring.keyring.id
  description = "KMS key ring ID"
}

output "kms_key" {
  value       = google_kms_crypto_key.app_key.id
  description = "KMS encryption key ID"
}

output "security_policy" {
  value       = google_compute_security_policy.policy.name
  description = "Cloud Armor security policy name"
}

# Configuration for kubectl
output "configure_kubectl" {
  value       = "gcloud container clusters get-credentials ${google_container_cluster.primary.name} --zone ${var.zone} --project ${var.project_id}"
  description = "Command to configure kubectl"
}

# Docker push command
output "docker_push_command" {
  value       = "docker tag IMAGE ${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.docker_repo.repository_id}/ml-api:TAG && docker push ${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.docker_repo.repository_id}/ml-api:TAG"
  description = "Example docker push command"
}
