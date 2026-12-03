# Contributing

Use Python 3.11 or later and an isolated development environment:

```bash
python -m venv .venv
python -m pip install -e '.[dev]'
python -m pytest
ruff check src tests scripts examples
ruff format --check src tests scripts examples
python -m build
python -m twine check dist/*
python scripts/check_public.py . dist/*
```

Activate the virtual environment using your platform's usual activation command
before installing dependencies. Keep the base import free of third-party
dependencies and external actions. Add backends through explicit optional
imports; model execution and publication must remain explicit.

Use synthetic records in tests. Never commit credentials, real private datasets,
generated run journals, model checkpoints, notebook outputs, or account-specific
destinations. Source fixtures must stay readable. Tests with fake model responses
establish orchestration behavior, not model or judge quality.

Optional real CPU training checks use a tiny locally initialized model and a
local tokenizer. They download no pretrained weights or datasets:

```bash
python -m pip install -e '.[dev,training,rl]'
TIMES_COLAB_RUN_CPU_INTEGRATION=1 python -m pytest -m optional_cpu
```

On PowerShell, set `$env:TIMES_COLAB_RUN_CPU_INTEGRATION = '1'` before running
pytest. GPU compatibility and real model evaluation require separate evidence.
