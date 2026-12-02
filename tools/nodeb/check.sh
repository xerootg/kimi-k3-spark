#!/usr/bin/env bash
# Offline only. The supplied source is copied here; never modify that reference.
set -euo pipefail
cd -- "$(dirname -- "$0")/../.."
python3 tools/nodeb/prepare-check.py
python3 tools/nodeb/check.py
bash -n tools/nodeb/win-stride.sh
python3 - <<'PY'
import ast
from pathlib import Path
for p in Path('tools/nodeb').glob('*.py'):
    ast.parse(p.read_text(), filename=str(p))
for path, limit in [('RESULT-STRIDE.md',40), ('RESULT.md',60)]:
    assert len(Path(path).read_text().splitlines()) <= limit
print('PASS: shell/Python syntax and result line limits; no hardware or network tests')
PY
