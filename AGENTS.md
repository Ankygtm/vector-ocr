## Software Factory

- **Stacks**: `python` (`pyproject.toml`, Python >=3.12, setuptools `src/` layout; optional `opencv-python-headless`, `paddleocr`, `litellm`)
- **Folder map**:
  - `.`: Python package `vector-ocr` (`src/vector_ocr`, `tests/`, `examples/`; `pyproject.toml`, `pip`/`.venv` or `uv`)
- **Commands**:
  - Lint: `.venv/bin/ruff check .` (missing — declared in `[project.optional-dependencies].dev`)
  - Format check: `.venv/bin/ruff format --check .` (missing — declared in `[project.optional-dependencies].dev`)
  - Typecheck: `mypy src tests` (missing — not declared in `pyproject.toml`)
  - Test: `.venv/bin/pytest` (missing — declared in `[project.optional-dependencies].dev`)
  - Build: `.venv/bin/python -m build` (missing — declared in `[project.optional-dependencies].dev`)
  - Gates: `bash .factory/gates.sh`
- **Missing tooling**: No local `.venv` yet; `ruff`, `pytest`, `mypy`, and `build` are not installed in `.venv` or on `PATH` (system `/usr/bin/python3` is 3.9.6, whereas `pyproject.toml` requires `>=3.12`; `uv` and `~/.local/bin/python3.12` are installed locally).

## Lessons learned

<!-- One line per real lesson (max 30). No secrets. Proposed by Memory stage and approved by user. -->
