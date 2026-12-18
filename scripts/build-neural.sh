#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
args=(--package-path Tools/RumNR --scratch-path "$PWD/.build/neural" -c release)
swift build "${args[@]}" --product RumNR --jobs 6
bin=$(swift build "${args[@]}" --show-bin-path)
dest="$PWD/.build/neural/worker"
mkdir -p "$dest"
cp "$bin/RumNR" "$dest/RumNR"
cp "$bin/mlx-swift_Cmlx.bundle/Contents/Resources/default.metallib" "$dest/mlx.metallib"
codesign --force --sign - --options runtime --entitlements config/RumNR.entitlements "$dest/RumNR"
