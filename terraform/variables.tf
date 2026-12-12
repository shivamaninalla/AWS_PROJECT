variable "region" {
  type    = string
  default = "eu-west-1"
}

variable "name_prefix" {
  description = "Resource name prefix (project slug only; never a personal name or ID)."
  type        = string
  default     = "s3-pred-opt"
}

variable "alert_email" {
  description = "Email for Lambda-failure and budget alerts (confirm the SNS subscription email)."
  type        = string
}

variable "budget_limit_usd" {
  description = "Monthly cost budget for the account; alerts at 80% actual and 100% forecast."
  type        = string
  default     = "5"
}

variable "lifecycle_transition_days" {
  description = "Lifecycle arm: days before STANDARD -> STANDARD_IA (must match configs/study.yaml)."
  type        = number
  default     = 30
}

variable "daily_schedule" {
  description = "When the daily read job runs (UTC)."
  type        = string
  default     = "cron(0 6 * * ? *)"
}
