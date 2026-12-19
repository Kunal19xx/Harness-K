# Working with the project virtualenv

The local-agent checkout ships a virtualenv at `<checkout>/.venv` (the
folder containing `main.py`, `pyproject.toml` and `config/`).

## Interpreter

- Always use the **absolute** interpreter path: `<checkout>/.venv/bin/python`.
- Find the checkout from the workspace: it is the directory containing
  `main.py`. Never use a bare `python`/`python3` — it may be a different
  interpreter than the project venv.
- Run tools through it: `<checkout>/.venv/bin/python -m pytest ...`.

## What you may and may not do

- **Never run `pip install`** (or any network operation) from `run_command`:
  the sandbox has no network. If a dependency is missing, tell the user —
  do not try to fetch it.
- Checking an import is safe and fast:
  `<checkout>/.venv/bin/python -c "import torch; print(torch.__version__)"`.
- Running the test suite: `<checkout>/.venv/bin/python -m pytest tests -q`.

## torch / CUDA

- torch is installed **in the venv** (site-packages), built with CUDA.
- Heavy workloads (torch import, CUDA init, triton compiles) need the
  `workspace-python` or `workspace-gpu` sandbox profile: they remove the
  memory rlimit, raise process/fd caps, use sandbox-local caches and allow
  120s. They are only available when the user set
  `[sandbox].python_profile = true` in settings — check with `/sandbox`
  or ask; with the plain `workspace` profile such commands may be denied
  or time out.
- GPU device nodes are only bound for `workspace-gpu`, and only the ones
  that exist on the host.