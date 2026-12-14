# Adaptive Generative Visual Memory

## Scope and map

Preserve the project purpose, existing source, configuration and unrelated edits. This repository contains Python.
Use `README.md` for actual install/start instructions and `docs/NEXT_STEPS.md` for the current blockers and work ownership.

- `pyproject.toml`

## Development

- Use the cheapest meaningful check for the affected component; do not run a full suite by default.
- Derive commands from the real manifests and scripts; no guessed setup commands or blanket dependency upgrades.
- Keep secrets, credentials, user data and local service responses out of source control.
- Keep startup observations distinct from user-flow and production validation.
- Use isolated fixtures for persistence, permissions and external services.
- Preserve existing data after startup or migration failure.
- Update README setup, actual screenshots in `docs/images/`, and continuation notes when behavior changes.
- Use a project-local virtual environment and the Python version declared in project configuration.
- Keep backend automation and hardware effects explicit; test against temporary inputs.
