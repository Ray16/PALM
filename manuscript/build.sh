#!/usr/bin/env bash
set -euo pipefail
manuscript_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python "$manuscript_root/tools/render_post_review.py" --paper "$manuscript_root/paper"
python "$manuscript_root/tools/render_figures.py" --paper "$manuscript_root/paper"
cd "$manuscript_root/paper"
mkdir -p logs
for document in manuscript supplement; do
  pdflatex -interaction=nonstopmode -halt-on-error "$document.tex" > "logs/${document}_pass1.log" 2>&1
  bibtex "$document" > "logs/${document}_bibtex.log" 2>&1
  pdflatex -interaction=nonstopmode -halt-on-error "$document.tex" > "logs/${document}_pass2.log" 2>&1
  pdflatex -interaction=nonstopmode -halt-on-error "$document.tex" > "logs/${document}_pass3.log" 2>&1
done
python - <<'PY_CHECK'
from pathlib import Path
for log in Path('logs').glob('*_pass3.log'):
    text = log.read_text(errors="replace")
    if any(token in text for token in ['Overfull', 'undefined references', 'undefined citations', '\n!']):
        raise SystemExit(f'Resolve build warnings in {log} before delivery')
print('Main and supplement built without overflow or unresolved-reference warnings.')
PY_CHECK
