#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
app="$1"
[[ -f "$app/Contents/MacOS/Rum - MACOS" ]] || exit 1
cp -f .build/neural/worker/RumNR "$app/Contents/MacOS/"
cp -f .build/neural/worker/mlx.metallib "$app/Contents/Resources/"
notices="$app/Contents/Resources/ThirdParty"
mkdir -p "$notices"
cp -f src/RumBridge/NOTICE "$notices/Graphics-NOTICE"
cp -f LICENSE "$notices/GPL-3.0"
cp -f .build/neural/checkouts/mlx-swift/LICENSE "$notices/mlx-swift-LICENSE"
for file in LICENSE NOTICE UPSTREAM.txt README.md; do
    cp -f "Tools/RumNR/Vendor/$file" "$notices/MLX-DLSS-$file"
done
cp -f .build/neural/checkouts/swift-numerics/LICENSE.txt "$notices/swift-numerics-LICENSE"
cp -f .build/neural/checkouts/mlx-swift/ACKNOWLEDGMENTS.md "$notices/mlx-swift-acknowledgments.md"
cp -f .build/neural/checkouts/mlx-swift/Source/Cmlx/mlx/LICENSE "$notices/mlx-LICENSE"
# RUM_SIGN_IDENTITY: a "Developer ID Application" identity for a signed release; ad-hoc when unset.
identity="${RUM_SIGN_IDENTITY:--}"
sign=(codesign --force --sign "$identity" --options runtime)
[[ "$identity" == - ]] || sign+=(--timestamp)
"${sign[@]}" --entitlements config/RumNR.entitlements "$app/Contents/MacOS/RumNR"
"${sign[@]}" --entitlements config/Rum.entitlements "$app"
codesign --verify --deep --strict "$app"
