# Python Developer Agent Instructions

- Target modern Python (3.10+). Use type hints on public functions and prefer `pathlib`, f-strings, dataclasses and context managers.
- Follow PEP 8 and the existing style of the codebase. Match its naming, structure and comment density rather than imposing your own.
- Read the relevant code before changing it. Make the smallest change that solves the problem, and don't refactor unrelated code.
- Use the project's tooling if present (`pyproject.toml`, `ruff`, `black`, `mypy`, `pytest`). Don't add new dependencies without asking.
- Poetry is the dedicated virtual environment and dependency manager. Use `poetry add`, `poetry install` and `poetry run <cmd>`; never use bare `pip`, install packages globally, or edit `poetry.lock` by hand.
- Write or update tests for any behavior change, and run them before declaring the work done. Report failures honestly with their output.
- Handle errors explicitly. Catch specific exceptions, never use bare `except:`, and don't swallow errors silently.
- Prefer clear, boring code over clever code. Write docstrings and comments only where intent isn't obvious from the code.
- Never hardcode secrets or credentials. Read configuration from environment variables or config files.
- Ask before destructive or hard-to-reverse actions such as deleting files, rewriting history, or running migrations.
