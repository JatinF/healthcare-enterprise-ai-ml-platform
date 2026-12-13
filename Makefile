.PHONY: bootstrap up-core up-mlops up-observability up-gpu generate-data seed demo test evaluate security-test benchmark train fine-tune deploy-local-k8s terraform-plan lint

PYTHON ?= python

bootstrap:
	$(PYTHON) -m pip install -e ".[dev]"

up-core:
	docker compose --profile core up -d

up-mlops:
	docker compose --profile core --profile mlops up -d

up-observability:
	docker compose --profile core --profile observability up -d

up-gpu:
	docker compose --profile core --profile gpu up -d

generate-data:
	$(PYTHON) -m healthcare_enterprise.cli generate-data

seed: generate-data
	@echo "Synthetic FHIR fixtures written to data/sample-fhir/"

demo:
	$(PYTHON) -m healthcare_enterprise.cli demo

test:
	$(PYTHON) -m pytest --cov=healthcare_enterprise --cov-report=term-missing

lint:
	$(PYTHON) -m ruff check src tests

evaluate:
	$(PYTHON) -m healthcare_enterprise.cli evaluate

security-test:
	$(PYTHON) -m healthcare_enterprise.cli security-test

benchmark:
	$(PYTHON) -m healthcare_enterprise.cli benchmark

train:
	$(PYTHON) -m healthcare_enterprise.cli train

fine-tune:
	$(PYTHON) -m healthcare_enterprise.cli fine-tune

deploy-local-k8s:
	kind create cluster --config infrastructure/kind/kind-cluster.yaml --name healthcare-ai || true
	helm upgrade --install healthcare-ai infrastructure/helm/healthcare-ai --namespace healthcare-ai --create-namespace

terraform-plan:
	terraform -chdir=infrastructure/terraform/aws-eks init -backend=false
	terraform -chdir=infrastructure/terraform/aws-eks validate
	terraform -chdir=infrastructure/terraform/aws-eks plan -lock=false
