output "region" { value = var.region }
output "buckets" { value = { for k, b in aws_s3_bucket.arm : k => b.id } }
output "results_bucket" { value = aws_s3_bucket.results.id }
output "setup_function" { value = aws_lambda_function.fn["setup"].function_name }
output "daily_function" { value = aws_lambda_function.fn["daily"].function_name }
output "alert_topic" { value = aws_sns_topic.alerts.arn }
