#!/usr/bin/env bash
# Start the SkillTwin engine (Replit Run button, deployments, or any Linux box).
set -e
cd "$(dirname "$0")"

# Replit (Nix) images do not expose libstdc++ to pip wheels such as numpy and torch:
# point the loader at the newest gcc runtime in the Nix store when one exists.
if [ -d /nix/store ]; then
  GCC_LIB=$(ls -d /nix/store/*-gcc-*-lib/lib 2>/dev/null \
    | awk -F'-gcc-' '{split($2, v, "-"); print v[1] " " $0}' | sort -V | tail -1 | cut -d' ' -f2)
  if [ -n "$GCC_LIB" ]; then
    export LD_LIBRARY_PATH="$GCC_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
fi

# Own virtual environment, so the engine never touches the host project's packages.
if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv
fi
. .venv/bin/activate

# CPU-only torch first: the default PyPI build pulls CUDA (~2 GB) that cannot be used here.
if ! python -c "import torch" 2>/dev/null; then
  echo "Installing CPU-only torch..."
  pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu
fi
pip install --quiet -r requirements.txt

# With a Gemini key, embed with Gemini so the local embedding model is never loaded (saves RAM),
# and fall back to keyword search (no model) if the API fails.
if [ -n "$GEMINI_API_KEY" ] && [ -z "$EMBED_BACKEND" ]; then
  export EMBED_BACKEND=gemini
  export EMBED_FALLBACK=${EMBED_FALLBACK:-lexical}
fi

exec python -m uvicorn skilltwin_rag.api:app --host 0.0.0.0 --port "${ENGINE_PORT:-${PORT:-8000}}"
