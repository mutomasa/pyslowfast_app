# Repository Guidelines

## Project Structure & Module Organization
This app wraps Meta's PySlowFast models for video analytics. Keep runtime code under `slowfast_app/` (create the package if missing). Use subfolders `models/`, `pipelines/`, `io/` for reusable logic, `api/` for entrypoints, and `ui/` for Streamlit or CLI surfaces. Place YAML configs in `configs/`, sample notebooks in `notebooks/`, and shared assets under `assets/`. Tests live in `tests/` mirroring the package structure. Helper scripts belong in `scripts/` and should be invoked, not imported, from modules.

## Build, Test, and Development Commands
Create a virtual env: `python -m venv .venv && source .venv/bin/activate`. Install deps with `pip install -r requirements.txt` (regenerate via `pip-compile` when pins change). Run the app locally with `python -m slowfast_app.api.launch --config configs/default.yaml`. Use `python scripts/download_models.py` for weight syncing. Lint and format with `make lint` (runs `ruff` + `black`) and `make format`. Execute the full check suite via `make test` or `pytest tests`.

## Coding Style & Naming Conventions
Follow 4-space indentation and prefer dataclasses for structured payloads. Modules use snake_case file names; classes in PascalCase; functions and variables in snake_case. Keep functions focused; move constants to `slowfast_app/constants.py`. Enforce type hints and run `mypy` before committing. Limit module length to ~400 lines; break pipelines into composable stages.

## Testing Guidelines
All new features need pytest coverage >=85% in `tests/`. Name files `test_<module>.py` and fixtures in `conftest.py`. When adding models, include smoke tests with mocked tensors and dataset loaders. For integration flows, mark long-running tests with `@pytest.mark.slow` and gate them behind `pytest -m "not slow"` in CI. Update `tests/data/` with minimal clips and document licenses.

## Commit & Pull Request Guidelines
Use Conventional Commit prefixes (`feat`, `fix`, `docs`, `refactor`, `test`, `chore`). Reference issue IDs in the subject when relevant. Each PR needs a short summary, testing checklist, and any evaluation metrics. Add screenshots or CLI logs for UX changes. Request review from at least one maintainer and wait for CI green before merging.

## Security & Configuration Tips
Never commit model weights or private datasets; add large artifacts to `.gitignore` or `dvc`. Store API keys in `.env` and document required variables in `configs/README.md`. Rotate tokens quarterly and audit dependencies with `pip list --outdated`.
