# Live evaluation run: three S3 arms (Lifecycle, Intelligent-Tiering, recommender),
# a results bucket for every record, two Lambda functions, a daily schedule,
# failure and budget alerts. Tags: project slug only - never a personal name or ID.

provider "aws" {
  region = var.region

  default_tags {
    tags = {
      project    = "s3-predictive-optimization"
      managed_by = "terraform"
      purpose    = "research-eval"
      data       = "synthetic"
    }
  }
}

data "aws_caller_identity" "current" {}

locals {
  arms = {
    lifecycle           = "lc"
    intelligent_tiering = "it"
    recommender         = "rec"
  }
  build_dir  = "${path.module}/.build"
  plan_files = fileset("${path.module}/.build/plan", "**")
}

# --- Buckets ------------------------------------------------------------------------------
# Versioning is deliberately not enabled: the recommender's in-place copy to STANDARD_IA
# would otherwise keep a billed noncurrent STANDARD version of every moved object.

resource "aws_s3_bucket" "arm" {
  for_each      = local.arms
  bucket_prefix = "${var.name_prefix}-${each.value}-"
  force_destroy = true
  tags          = { arm = each.key }
}

resource "aws_s3_bucket" "results" {
  bucket_prefix = "${var.name_prefix}-results-"
  force_destroy = true
}

resource "aws_s3_bucket_public_access_block" "all" {
  for_each                = merge({ for k, b in aws_s3_bucket.arm : k => b.id }, { results = aws_s3_bucket.results.id })
  bucket                  = each.value
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_server_side_encryption_configuration" "all" {
  for_each = merge({ for k, b in aws_s3_bucket.arm : k => b.id }, { results = aws_s3_bucket.results.id })
  bucket   = each.value
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

# Lifecycle arm: STANDARD -> STANDARD_IA at 30 days (the AWS minimum for this transition).
# Only the evaluation objects (objects/) are covered; smoke-check objects are not.
resource "aws_s3_bucket_lifecycle_configuration" "lifecycle_arm" {
  bucket = aws_s3_bucket.arm["lifecycle"].id
  rule {
    id     = "standard-to-ia-30d"
    status = "Enabled"
    filter {
      prefix = "objects/"
    }
    transition {
      days          = var.lifecycle_transition_days
      storage_class = "STANDARD_IA"
    }
  }
}

# --- Observed evidence: server access logs and daily S3 Inventory ----------------------------

resource "aws_s3_bucket_policy" "results" {
  bucket = aws_s3_bucket.results.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid       = "S3ServerAccessLogs"
        Effect    = "Allow"
        Principal = { Service = "logging.s3.amazonaws.com" }
        Action    = "s3:PutObject"
        Resource  = "${aws_s3_bucket.results.arn}/access-logs/*"
        Condition = { StringEquals = { "aws:SourceAccount" = data.aws_caller_identity.current.account_id } }
      },
      {
        Sid       = "S3Inventory"
        Effect    = "Allow"
        Principal = { Service = "s3.amazonaws.com" }
        Action    = "s3:PutObject"
        Resource  = "${aws_s3_bucket.results.arn}/inventory/*"
        Condition = {
          StringEquals = { "aws:SourceAccount" = data.aws_caller_identity.current.account_id }
          ArnLike      = { "aws:SourceArn" = [for b in aws_s3_bucket.arm : b.arn] }
        }
      },
    ]
  })
  depends_on = [aws_s3_bucket_public_access_block.all]
}

resource "aws_s3_bucket_logging" "arm" {
  for_each      = aws_s3_bucket.arm
  bucket        = each.value.id
  target_bucket = aws_s3_bucket.results.id
  target_prefix = "access-logs/${each.key}/"
  depends_on    = [aws_s3_bucket_policy.results]
}

resource "aws_s3_bucket_inventory" "arm" {
  for_each                 = aws_s3_bucket.arm
  bucket                   = each.value.id
  name                     = "daily-${each.key}"
  included_object_versions = "Current"
  optional_fields          = ["Size", "LastModifiedDate", "StorageClass", "ETag", "IntelligentTieringAccessTier"]
  schedule {
    frequency = "Daily"
  }
  destination {
    bucket {
      format     = "CSV"
      bucket_arn = aws_s3_bucket.results.arn
      prefix     = "inventory"
    }
  }
  depends_on = [aws_s3_bucket_policy.results]
}

# --- Frozen plan (schedule + trained model), uploaded once and never replaced -----------------

resource "aws_s3_object" "plan" {
  for_each = toset(local.plan_files)
  bucket   = aws_s3_bucket.results.id
  key      = "plan/${each.value}"
  source   = "${local.build_dir}/plan/${each.value}"
  lifecycle {
    ignore_changes = [source, etag]
  }
}

# --- Lambda --------------------------------------------------------------------------------

data "aws_iam_policy_document" "assume_lambda" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "lambda" {
  name               = "${var.name_prefix}-lambda"
  assume_role_policy = data.aws_iam_policy_document.assume_lambda.json
}

data "aws_iam_policy_document" "lambda" {
  statement {
    sid       = "ArmObjects"
    actions   = ["s3:GetObject", "s3:PutObject"]
    resources = [for b in aws_s3_bucket.arm : "${b.arn}/*"]
  }
  statement {
    sid       = "Results"
    actions   = ["s3:GetObject", "s3:PutObject"]
    resources = ["${aws_s3_bucket.results.arn}/*"]
  }
  statement {
    sid       = "List"
    actions   = ["s3:ListBucket"]
    resources = concat([for b in aws_s3_bucket.arm : b.arn], [aws_s3_bucket.results.arn])
  }
  statement {
    sid       = "Logs"
    actions   = ["logs:CreateLogStream", "logs:PutLogEvents"]
    resources = ["arn:aws:logs:${var.region}:${data.aws_caller_identity.current.account_id}:log-group:/aws/lambda/${var.name_prefix}-*:*"]
  }
}

resource "aws_iam_role_policy" "lambda" {
  name   = "live-run"
  role   = aws_iam_role.lambda.id
  policy = data.aws_iam_policy_document.lambda.json
}

# The layer zip is larger than the direct-upload limit, so it is published from S3.
resource "aws_s3_object" "layer" {
  bucket      = aws_s3_bucket.results.id
  key         = "deploy/layer.zip"
  source      = "${local.build_dir}/layer.zip"
  source_hash = filemd5("${local.build_dir}/layer.zip")
}

resource "aws_lambda_layer_version" "deps" {
  layer_name          = "${var.name_prefix}-deps"
  s3_bucket           = aws_s3_object.layer.bucket
  s3_key              = aws_s3_object.layer.key
  source_code_hash    = filebase64sha256("${local.build_dir}/layer.zip")
  compatible_runtimes = ["python3.12"]
}

locals {
  functions = {
    setup = "src.live.handlers.setup_handler"
    daily = "src.live.handlers.daily_handler"
  }
}

resource "aws_cloudwatch_log_group" "fn" {
  for_each          = local.functions
  name              = "/aws/lambda/${var.name_prefix}-${each.key}"
  retention_in_days = 180
}

resource "aws_lambda_function" "fn" {
  for_each         = local.functions
  function_name    = "${var.name_prefix}-${each.key}"
  role             = aws_iam_role.lambda.arn
  runtime          = "python3.12"
  handler          = each.value
  filename         = "${local.build_dir}/code.zip"
  source_code_hash = filebase64sha256("${local.build_dir}/code.zip")
  layers           = [aws_lambda_layer_version.deps.arn]
  timeout          = 900
  memory_size      = 2048
  ephemeral_storage {
    size = 1024
  }
  environment {
    variables = {
      BUCKET_LIFECYCLE           = aws_s3_bucket.arm["lifecycle"].id
      BUCKET_INTELLIGENT_TIERING = aws_s3_bucket.arm["intelligent_tiering"].id
      BUCKET_RECOMMENDER         = aws_s3_bucket.arm["recommender"].id
      RESULTS_BUCKET             = aws_s3_bucket.results.id
      READ_THREADS               = "32"
    }
  }
  depends_on = [aws_cloudwatch_log_group.fn, aws_iam_role_policy.lambda]
}

# No automatic retries: a retried day could repeat reads. Failures alert by email instead.
resource "aws_lambda_function_event_invoke_config" "fn" {
  for_each               = aws_lambda_function.fn
  function_name          = each.value.function_name
  maximum_retry_attempts = 0
}

# --- Daily schedule ------------------------------------------------------------------------

data "aws_iam_policy_document" "assume_scheduler" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["scheduler.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "scheduler" {
  name               = "${var.name_prefix}-scheduler"
  assume_role_policy = data.aws_iam_policy_document.assume_scheduler.json
}

resource "aws_iam_role_policy" "scheduler" {
  name = "invoke-daily"
  role = aws_iam_role.scheduler.id
  policy = jsonencode({
    Version   = "2012-10-17"
    Statement = [{ Effect = "Allow", Action = "lambda:InvokeFunction", Resource = aws_lambda_function.fn["daily"].arn }]
  })
}

resource "aws_scheduler_schedule" "daily" {
  name                         = "${var.name_prefix}-daily"
  schedule_expression          = var.daily_schedule
  schedule_expression_timezone = "UTC"
  flexible_time_window {
    mode = "OFF"
  }
  target {
    arn      = aws_lambda_function.fn["daily"].arn
    role_arn = aws_iam_role.scheduler.arn
    input    = jsonencode({})
    retry_policy {
      maximum_retry_attempts = 0
    }
  }
}

# --- Alerts --------------------------------------------------------------------------------

resource "aws_sns_topic" "alerts" {
  name = "${var.name_prefix}-alerts"
}

resource "aws_sns_topic_subscription" "email" {
  topic_arn = aws_sns_topic.alerts.arn
  protocol  = "email"
  endpoint  = var.alert_email
}

resource "aws_cloudwatch_metric_alarm" "errors" {
  for_each            = aws_lambda_function.fn
  alarm_name          = "${each.value.function_name}-errors"
  alarm_description   = "The ${each.key} Lambda failed; see its CloudWatch logs and the run records."
  namespace           = "AWS/Lambda"
  metric_name         = "Errors"
  dimensions          = { FunctionName = each.value.function_name }
  statistic           = "Sum"
  period              = 300
  evaluation_periods  = 1
  threshold           = 0
  comparison_operator = "GreaterThanThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = [aws_sns_topic.alerts.arn]
}

resource "aws_cloudwatch_metric_alarm" "daily_not_run" {
  alarm_name          = "${var.name_prefix}-daily-not-run"
  alarm_description   = "The daily Lambda was not invoked in the last 24 hours."
  namespace           = "AWS/Lambda"
  metric_name         = "Invocations"
  dimensions          = { FunctionName = aws_lambda_function.fn["daily"].function_name }
  statistic           = "Sum"
  period              = 86400
  evaluation_periods  = 1
  threshold           = 1
  comparison_operator = "LessThanThreshold"
  treat_missing_data  = "breaching"
  alarm_actions       = [aws_sns_topic.alerts.arn]
}

resource "aws_budgets_budget" "monthly" {
  name         = "${var.name_prefix}-monthly"
  budget_type  = "COST"
  limit_amount = var.budget_limit_usd
  limit_unit   = "USD"
  time_unit    = "MONTHLY"

  notification {
    comparison_operator        = "GREATER_THAN"
    threshold                  = 80
    threshold_type             = "PERCENTAGE"
    notification_type          = "ACTUAL"
    subscriber_email_addresses = [var.alert_email]
  }
  notification {
    comparison_operator        = "GREATER_THAN"
    threshold                  = 100
    threshold_type             = "PERCENTAGE"
    notification_type          = "FORECASTED"
    subscriber_email_addresses = [var.alert_email]
  }
}
