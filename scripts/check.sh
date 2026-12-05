#!/usr/bin/env bash
# Everything that must pass before a commit or push: lint, format, the workflow files'
# YAML, and the tests. Stops at the first failure, so it can gate a commit:
#     scripts/check.sh && git commit ...
set -euo pipefail
cd "$(dirname "$0")/.."

python=python
if [ -x .venv/Scripts/python.exe ]; then
    python=.venv/Scripts/python.exe
elif [ -x .venv/bin/python ]; then
    python=.venv/bin/python
fi

"$python" -m ruff check .
"$python" -m ruff format --check .
"$python" - <<'EOF'
from pathlib import Path

import yaml

for path in sorted(Path(".github/workflows").glob("*.y*ml")):
    workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
    # PyYAML reads the bare key "on" as True.
    assert isinstance(workflow, dict) and "jobs" in workflow, f"{path}: no jobs"
    assert "on" in workflow or True in workflow, f"{path}: no trigger"
    for name, job in workflow["jobs"].items():
        assert "steps" in job and "runs-on" in job, f"{path}: job {name} is incomplete"
    print(f"{path}: valid")
EOF
"$python" -m pytest -p no:randomly  # the configuration already passes -q
