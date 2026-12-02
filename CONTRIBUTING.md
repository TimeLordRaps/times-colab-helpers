# Contributing

Install with `python -m pip install -e '.[dev]'`. Keep new public functions typed,
documented and explicit about side effects. Use standard-library-only imports in
the base package. Optional services and heavyweight model libraries belong at
the operation boundary or in an isolated profile environment.

Tests should verify meaningful behavior: installed package contents, actual
process cleanup, file integrity, interrupted checkpoint transactions, argument
compatibility with backend parsers and honest outcome reporting. Do not create
fake training or benchmark evidence.

Do not reformat files under `_profiles/` or the private `profiles/` snapshots.
Their bytes are part of reproducibility contracts. A backend edit requires a
separate amendment and updated inventories, with an explanation of effects on
campaign and experiment identities.

Run pytest, Ruff, both distribution builds and distribution inspection before
submitting a change. GPU tests are explicit opt-in experiments and are never
part of ordinary package CI. Avoid downloading models to test imports.

Repository visibility and PyPI publishing are owner decisions. Private replay
profiles and account settings must stay outside public distribution artifacts.
