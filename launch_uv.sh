#!/usr/bin/env bash
set -euo pipefail

# One-shot uv installer and launcher for MiniMax-H3 NVFP4 Studio (UI + /mcp + /v1/videos).
#
# Wrapper flags (all other flags are forwarded to colab_kaggle_launch.py):
#   --system        Install into the active/system Python (auto-default on Colab/Kaggle)
#   --venv          Install into a local .venv (auto-default on Linux VPS/servers)
#   --blackwell     Also install optional Blackwell native W4A4 deps (requirements-blackwell.txt)
#   --skip-install  Skip uv package installation on subsequent restarts
#   --no-auto-key   Do not auto-generate H3_API_KEY when sharing publicly

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

USE_SYSTEM=""
INSTALL_BLACKWELL=0
SKIP_INSTALL=0
AUTO_KEY=1
SHARING=0
EXPLICIT_NO_SHARE=0
FORWARD_ARGS=()

for arg in "$@"; do
  case "$arg" in
    --system) USE_SYSTEM=1 ;;
    --venv) USE_SYSTEM=0 ;;
    --blackwell) INSTALL_BLACKWELL=1 ;;
    --skip-install) SKIP_INSTALL=1 ;;
    --no-auto-key) AUTO_KEY=0 ;;
    --share)
      SHARING=1
      FORWARD_ARGS+=("$arg")
      ;;
    --no-share)
      EXPLICIT_NO_SHARE=1
      FORWARD_ARGS+=("$arg")
      ;;
    *) FORWARD_ARGS+=("$arg") ;;
  esac
done

IS_NOTEBOOK=0
if [[ -n "${COLAB_RELEASE_TAG:-}${COLAB_GPU:-}${KAGGLE_KERNEL_RUN_TYPE:-}" || -d "/kaggle/working" ]]; then
  IS_NOTEBOOK=1
fi

if [[ -z "$USE_SYSTEM" ]]; then
  USE_SYSTEM="$IS_NOTEBOOK"
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "[uv] Installing uv ..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi

if [[ "$USE_SYSTEM" == "1" ]]; then
  PYTHON_BIN="$(command -v python3 || command -v python)"
  UV_TARGET=(--system)
else
  if [[ ! -x ".venv/bin/python" ]]; then
    echo "[uv] Creating .venv ..."
    uv venv .venv
  fi
  PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
  UV_TARGET=(--python "$PYTHON_BIN")
fi

if [[ "$SKIP_INSTALL" == "0" ]]; then
  echo "[uv] Installing dependencies from requirements.txt ..."
  uv pip install "${UV_TARGET[@]}" -r requirements.txt
  if [[ "$INSTALL_BLACKWELL" == "1" ]]; then
    echo "[uv] Installing optional Blackwell W4A4 dependencies ..."
    uv pip install "${UV_TARGET[@]}" -r requirements-blackwell.txt
  fi
fi

# Auto-generate a Bearer key whenever sharing publicly and H3_API_KEY is unset.
WILL_SHARE="$SHARING"
if [[ "$EXPLICIT_NO_SHARE" == "0" && "$IS_NOTEBOOK" == "1" && "${H3_GRADIO_SHARE:-1}" != "0" ]]; then
  WILL_SHARE=1
fi
if [[ "$WILL_SHARE" == "1" && "$AUTO_KEY" == "1" && -z "${H3_API_KEY:-}" ]]; then
  H3_API_KEY="$("$PYTHON_BIN" -c 'import secrets; print(secrets.token_urlsafe(32))')"
  export H3_API_KEY
  echo "[auth] Generated H3_API_KEY for /mcp and /v1/*:"
  echo "[auth]   Authorization: Bearer ${H3_API_KEY}"
fi

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

exec "$PYTHON_BIN" colab_kaggle_launch.py "${FORWARD_ARGS[@]}"
