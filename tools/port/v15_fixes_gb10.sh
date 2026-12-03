#!/usr/bin/env bash
set -euo pipefail
exec python3 "$(dirname -- "$0")/v15_fixes_gb10.py" "$@"
