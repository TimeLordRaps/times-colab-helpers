# Publish to PyPI

The repository is prepared for a first `times-colab-helpers` release. Building a
wheel does not publish it. The initial repository and model remain private;
PyPI publication is a separate explicit owner action.

**Current publication blocker:** the bundled owner profile contains private
Drive file and folder identifiers in `native_source_manifest.json`. The current
wheel is delivered privately on the owner's Drive. These destinations must be
moved into owner-supplied runtime configuration before a public PyPI release.
`check_distribution.py --public` enforces this boundary, and the publication
workflow runs that check whenever `publish=true`. A private GitHub repository
does not make a PyPI upload private.

## One-time trusted-publisher setup

1. In your PyPI account, add a **pending publisher** for a new project.
2. Use these exact values:

| PyPI field | Value |
| --- | --- |
| Project name | `times-colab-helpers` |
| GitHub owner | `TimeLordRaps` |
| GitHub repository | `times-colab-helpers` |
| Workflow filename | `publish.yml` |
| Environment | `pypi` |

3. Create the GitHub Actions environment named `pypi`. Add a required reviewer
   if you want each publication to wait for your approval.
4. Build and review the wheel/source distribution. Neither must contain the
   top-level private `profiles/` directory, checkpoints, credentials or logs.
5. Push a version tag matching the package version, for example `v0.1.0`.
6. Manually run **Publish to PyPI** from that tag in GitHub Actions. Enter the
   same version and select `publish=true`. The workflow builds and tests first,
   verifies the artifacts, then uses PyPI's trusted publishing identity.

The workflow uses a short-lived OIDC token. No long-lived PyPI token is stored
in the repository. Publishing a version makes its package contents public and
version numbers cannot simply be overwritten. Review the exact built artifacts.

There is no automatic publication on ordinary pushes, pull requests or imports.
The package name is requested metadata, not a reservation; PyPI decides name
availability when the project is created.

## Local release checks

```bash
python -m pip install -e '.[dev]'
python -m pytest
ruff check src tests scripts
ruff format --check src tests scripts
python -m build
python -m twine check dist/*
python scripts/check_distribution.py dist/*
```

Test the wheel in a new virtual environment before publishing. The general
helpers import without Torch, Colab, Playwright or Hugging Face installed.
Profile source files and pinned browser assets must still verify from an
installed wheel. Keep the original private replay profiles out of both the
wheel **and** sdist.

## Sources

- [PyPA: writing pyproject.toml](https://packaging.python.org/en/latest/guides/writing-pyproject-toml/)
- [PyPI: create a project with a trusted publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)
- [PyPA: publishing with GitHub Actions](https://packaging.python.org/en/latest/guides/publishing-package-distribution-releases-using-github-actions-ci-cd-workflows/)
