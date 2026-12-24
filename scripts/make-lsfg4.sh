#!/bin/bash
# Builds Rum's local LSFG 4 pack from your own Lossless.dll (Lossless Scaling 3.3.0.0). Needs Node.js.
# Usage: scripts/make-lsfg4.sh /path/to/Lossless.dll [output folder]
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
dll="${1:?usage: make-lsfg4.sh /path/to/Lossless.dll [output folder]}"
out="${2:-$HOME/Library/Containers/app.rum.macos/Data/Library/Application Support/Rum/LSFG4.rumlsfg}"
command -v node >/dev/null || { echo "Install Node.js first." >&2; exit 1; }
node "$root/Tools/LSFG4/convert.js" "$dll" "$out"
printf 'LSFG 4 pack ready: %s\nIt contains Lossless Scaling code. Keep it private.\n' "$out"
