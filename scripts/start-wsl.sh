#!/bin/bash
# Called by the Windows launcher from the project directory.
set -eu
cd -- "$(dirname -- "$0")/.."
printf 'ViolinTranscriber | WSL: %s | User: %s | Project: %s\n' "${WSL_DISTRO_NAME:-Linux}" "$(id -un)" "$PWD"
if [[ ! -f app/main.py ]]; then
    echo "Missing app/main.py. Check the ViolinTranscriber project folder." >&2
    exit 2
fi
if [[ ! -x .venv/bin/python ]]; then
    echo "Missing .venv/bin/python. Restore the project environment in Debian before starting." >&2
    exit 3
fi
export PATH="$PWD/.venv/bin:$HOME/.local/bin:$PATH"
exec "$PWD/.venv/bin/python" -u -X faulthandler -m app.main
