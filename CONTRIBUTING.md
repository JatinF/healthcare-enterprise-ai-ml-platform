# Contributing

## Checks

CI runs these commands, among others. Run them before you open a pull request:

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cpu torch onnxruntime onnx
pip install -e ".[dev]" psycopg[binary] redis celery mlflow
ruff check src tests scripts
pytest --cov=healthcare_enterprise --cov-fail-under=80
pip install -e . pip-audit cyclonedx-bom
pip install httpx pydantic PyJWT[crypto]
```

## Changes

- Keep a pull request to one change, and add a test for new behavior.
- Report only results you ran. Say which command produced a number, and mark anything that was not run.
- Do not commit secrets, customer data or real personal data.
