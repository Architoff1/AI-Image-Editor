#!/usr/bin/env bash
# AI image editor: one command. Checks what is there, fetches what is missing, then starts the web page.
#
#   ./run.sh           check -> fetch anything missing -> start the page at http://localhost:8501
#   ./run.sh --check   only report what is present and what is missing; changes nothing
#   ./run.sh --fetch   fetch everything into this folder (packages as files in wheels/, model, face detector)
#                      and stop. Run it on a machine with internet, then copy the whole folder to an
#                      offline GPU machine with the same Linux and Python version, and run ./run.sh there.
#   ./run.sh --test    run the built-in tests (stand-in model, no GPU needed)
#   ./run.sh --lan     let other computers on the network open the page too (set APP_CODE first)
#
# Settings (optional): APP_CODE=...  PORT=8501  PYTHON=python3.12  EDIT_LOAD=gpu_te4bit|gpu|offload
set -uo pipefail
cd "$(dirname "$0")"
ROOT="$PWD"
MODE="run"; ADDR="localhost"
for a in "$@"; do
  case "$a" in
    --check) MODE="check" ;;
    --fetch) MODE="fetch" ;;
    --test)  MODE="test" ;;
    --lan)   ADDR="0.0.0.0" ;;
    -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
    *) echo "Unknown option: $a (see ./run.sh --help)"; exit 2 ;;
  esac
done

PY="${PYTHON:-python3}"
VENV="$ROOT/.venv"
VPY="$VENV/bin/python"
WHEELS="$ROOT/wheels"
VERSION="$(sed -n 's/^VERSION = "\(.*\)"/\1/p' "$ROOT/editor/settings.py")"
ok()   { echo "  [ok]      $*"; }
miss() { echo "  [missing] $*"; }
fail() { echo; echo "STOPPED: $*"; exit 1; }

echo "AI image editor $VERSION  ($MODE)"
echo

# 1. GPU and driver (the edit itself needs an NVIDIA GPU with 12 GB or more)
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
  ok "GPU: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -1)"
else
  miss "NVIDIA GPU or driver (needed for editing; --fetch and --test work without it)"
  [ "$MODE" = "run" ] && fail "no NVIDIA GPU found. Install the NVIDIA driver, then run ./run.sh again."
fi

# 2. Python 3.10 - 3.13 with venv
if ! command -v "$PY" >/dev/null 2>&1; then
  fail "$PY not found. Install Python 3.10-3.13 (Ubuntu: sudo apt install python3 python3-venv)."
fi
PYV="$("$PY" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
case "$PYV" in 3.10|3.11|3.12|3.13) ok "Python $PYV" ;;
  *) fail "Python $PYV is not supported; use 3.10-3.13 (set PYTHON=python3.12 for example)." ;; esac

# 3. Private package folder .venv/ (nothing is installed system-wide)
if [ -x "$VPY" ]; then
  ok "package folder .venv/"
elif [ "$MODE" = "check" ]; then
  miss "package folder .venv/ (created on first run)"
else
  "$PY" -m venv "$VENV" || fail "could not create .venv (Ubuntu: sudo apt install python3-venv)."
  ok "package folder .venv/ created"
fi

# 4. Python packages: from wheels/ if present (offline), otherwise from the internet
packages_ok() {
  [ -x "$VPY" ] && "$VPY" - <<'EOF' >/dev/null 2>&1
import torch, diffusers, transformers, accelerate, bitsandbytes, huggingface_hub, streamlit, cv2, numpy, PIL
from diffusers import Flux2KleinPipeline
EOF
}
if [ "$MODE" = "fetch" ]; then
  echo "  downloading packages into wheels/ (about 4-6 GB) ..."
  "$VPY" -m pip download -q -r requirements.txt -d "$WHEELS" || fail "package download failed (internet?)."
  ok "packages saved in wheels/ ($(ls "$WHEELS" | wc -l) files)"
fi
if packages_ok; then
  ok "Python packages"
elif [ "$MODE" = "check" ]; then
  miss "Python packages ($([ -d "$WHEELS" ] && echo 'will install from wheels/' || echo 'will download, about 4-6 GB'))"
else
  if [ -d "$WHEELS" ] && [ -n "$(ls -A "$WHEELS" 2>/dev/null)" ]; then
    echo "  installing packages from wheels/ (offline) ..."
    "$VPY" -m pip install -q --no-index --find-links "$WHEELS" -r requirements.txt \
      || fail "installing from wheels/ failed. The wheels must come from the same Linux and Python version ($PYV)."
  else
    echo "  installing packages from the internet (about 4-6 GB, first time only) ..."
    "$VPY" -m pip install -q --upgrade pip >/dev/null 2>&1
    "$VPY" -m pip install -q -r requirements.txt \
      || fail "package install failed. No internet? Run ./run.sh --fetch on a machine with internet and copy the folder."
  fi
  packages_ok || fail "packages installed but the editor still cannot import them; see the messages above."
  ok "Python packages installed"
fi

# 5. Models: FLUX.2 klein 4B (~16 GB) and the face detector, kept in models/
if [ -x "$VPY" ] && "$VPY" -c "import huggingface_hub" >/dev/null 2>&1; then
  if [ "$MODE" = "check" ] || [ "$MODE" = "test" ]; then
    "$VPY" tools/fetch_models.py --check
  else
    "$VPY" tools/fetch_models.py || fail "models are missing and could not be downloaded (internet?)."
  fi
else
  miss "models (checked after the packages are installed)"
fi

echo
case "$MODE" in
  check) echo "Check finished. Nothing was changed."; exit 0 ;;
  fetch) echo "Everything is in this folder. Copy the whole folder to the GPU machine and run ./run.sh there."; exit 0 ;;
  test)
    packages_ok || fail "packages are missing; run ./run.sh once first."
    "$VPY" tests/test_v2.py && "$VPY" tests/test_app.py; exit $? ;;
esac

# 6. Start the page, fully offline from here on
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export EDIT_MODEL_ID="$ROOT/models/FLUX.2-klein-4B"
export YUNET_PATH="$ROOT/models/face_detection_yunet.onnx"
export OUTPUT_DIR="$ROOT/outputs"
export EDIT_BACKEND=local
if [ "$ADDR" = "0.0.0.0" ] && [ -z "${APP_CODE:-}" ]; then
  echo "  note: --lan without APP_CODE means anyone on the network can use the page."
fi
mkdir -p "$OUTPUT_DIR"
echo "Starting the page: http://localhost:${PORT:-8501}   (stop with Ctrl+C)"
[ "$ADDR" = "0.0.0.0" ] && echo "Other computers: http://$(hostname -I 2>/dev/null | awk '{print $1}'):${PORT:-8501}"
cd "$ROOT/editor"
exec "$VPY" -m streamlit run app.py --server.address "$ADDR" --server.port "${PORT:-8501}" \
  --server.headless true --browser.gatherUsageStats false
