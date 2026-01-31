# Security-focused Terraform configuration
# IAM, encryption, network security

# Service Account for API workload
resource "google_service_account" "api_sa" {
  account_id   = "${var.project_name}-api-sa"
  display_name = "API Service Account"
  description  = "Service account for ML API workload"
}

# IAM roles for API service account
resource "google_project_iam_member" "api_sa_storage_object_viewer" {
  project = var.project_id
  role    = "roles/storage.objectViewer"
  member  = "serviceAccount:${google_service_account.api_sa.email}"
}

resource "google_project_iam_member" "api_sa_firestore_user" {
  project = var.project_id
  role    = "roles/datastore.user"
  member  = "serviceAccount:${google_service_account.api_sa.email}"
}

resource "google_project_iam_member" "api_sa_logging_writer" {
  project = var.project_id
  role    = "roles/logging.logWriter"
  member  = "serviceAccount:${google_service_account.api_sa.email}"
}

resource "google_project_iam_member" "api_sa_monitoring_writer" {
  project = var.project_id
  role    = "roles/monitoring.metricWriter"
  member  = "serviceAccount:${google_service_account.api_sa.email}"
}

# Workload Identity binding
resource "google_service_account_iam_binding" "workload_identity_binding" {
  service_account_id = google_service_account.api_sa.name
  role               = "roles/iam.workloadIdentityUser"

  members = [
    "serviceAccount:${var.project_id}.svc.id.goog[default/ml-api]"
  ]
}

# Firewall rules
resource "google_compute_firewall" "allow_internal" {
  name    = "${var.project_name}-allow-internal"
  network = google_compute_network.vpc.name

  allow {
    protocol = "tcp"
    ports    = ["0-65535"]
  }

  allow {
    protocol = "udp"
    ports    = ["0-65535"]
  }

  allow {
    protocol = "icmp"
  }

  source_ranges = [
    google_compute_subnetwork.gke_subnet.ip_cidr_range,
    google_compute_subnetwork.gke_subnet.secondary_ip_range[0].ip_cidr_range,
    google_compute_subnetwork.gke_subnet.secondary_ip_range[1].ip_cidr_range
  ]
}

resource "google_compute_firewall" "allow_health_check" {
  name    = "${var.project_name}-allow-health-check"
  network = google_compute_network.vpc.name

  allow {
    protocol = "tcp"
    ports    = ["8080"]
  }

  source_ranges = [
    "35.191.0.0/16",
    "130.211.0.0/22"
  ]

  target_tags = ["gke-node"]
}

resource "google_compute_firewall" "deny_all_ingress" {
  name     = "${var.project_name}-deny-all-ingress"
  network  = google_compute_network.vpc.name
  priority = 65534

  deny {
    protocol = "all"
  }

  source_ranges = ["0.0.0.0/0"]
}

# Secret Manager for API keys and credentials
resource "google_secret_manager_secret" "api_key" {
  secret_id = "${var.project_name}-api-key"

  replication {
    auto {}
  }

  depends_on = [google_project_service.required_apis]
}

# KMS key for application-level encryption
resource "google_kms_crypto_key" "app_key" {
  name            = "application-encryption-key"
  key_ring        = google_kms_key_ring.keyring.id
  rotation_period = "7776000s" # 90 days

  lifecycle {
    prevent_destroy = true
  }
}

# VPC Service Controls (for enhanced security)
# Note: Requires organization-level permissions

# Cloud Armor backend security policy
resource "google_compute_backend_service" "api_backend" {
  name                  = "${var.project_name}-backend"
  port_name             = "http"
  protocol              = "HTTP"
  timeout_sec           = 30
  enable_cdn            = false
  security_policy       = google_compute_security_policy.policy.id

  health_checks = [google_compute_health_check.api_health_check.id]

  backend {
    group           = google_container_cluster.primary.instance_group_urls[0]
    balancing_mode  = "RATE"
    max_rate_per_instance = 100
  }
}

# Health check
resource "google_compute_health_check" "api_health_check" {
  name = "${var.project_name}-health-check"

  timeout_sec        = 5
  check_interval_sec = 10

  http_health_check {
    port         = 8080
    request_path = "/health"
  }
}

# SSL certificate for HTTPS
resource "google_compute_managed_ssl_certificate" "ssl_cert" {
  name = "${var.project_name}-ssl-cert"

  managed {
    domains = [var.domain_name]  # Add your domain
  }
}

# IAM audit config
resource "google_project_iam_audit_config" "audit_config" {
  project = var.project_id
  service = "allServices"

  audit_log_config {
    log_type = "ADMIN_READ"
  }

  audit_log_config {
    log_type = "DATA_READ"
  }

  audit_log_config {
    log_type = "DATA_WRITE"
  }
}

# Binary Authorization policy
resource "google_binary_authorization_policy" "policy" {
  admission_whitelist_patterns {
    name_pattern = "gcr.io/${var.project_id}/*"
  }

  default_admission_rule {
    evaluation_mode  = "REQUIRE_ATTESTATION"
    enforcement_mode = "ENFORCED_BLOCK_AND_AUDIT_LOG"
    require_attestations_by = []
  }

  global_policy_evaluation_mode = "ENABLE"
}

# Outputs
output "api_service_account" {
  value       = google_service_account.api_sa.email
  description = "API service account email"
}

output "kms_key_id" {
  value       = google_kms_crypto_key.app_key.id
  description = "KMS encryption key ID"
}
