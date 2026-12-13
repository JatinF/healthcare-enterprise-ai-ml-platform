variable "aws_region" {
  type        = string
  default     = "us-west-2"
  description = "Target AWS region for optional deployment"
}

variable "project_name" {
  type        = string
  default     = "healthcare-enterprise-ai"
  description = "Resource naming prefix"
}
