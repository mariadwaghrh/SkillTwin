#!/usr/bin/env bash
# Start the SkillTwin engine (used by Replit's Run button and by deployments).
set -e
cd "$(dirname "$0")"

# CPU-only torch first: the default PyPI build pulls CUDA (~2 GB) that Replit cannot use.
if ! python -c "import torch" 2>/dev/null; then
  echo "Installing CPU-only torch..."
  pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu
fi
pip install --quiet -r requirements.txt

# With a Gemini key, embed with Gemini so the local embedding model is never loaded (saves RAM).
if [ -n "$GEMINI_API_KEY" ] && [ -z "$EMBED_BACKEND" ]; then
  export EMBED_BACKEND=gemini
  export EMBED_FALLBACK=${EMBED_FALLBACK:-lexical}
fi

exec python -m uvicorn skilltwin_rag.api:app --host 0.0.0.0 --port "${PORT:-8000}"
