#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -z "${DEVELOPER_DIR:-}" && -d /Applications/Xcode.app/Contents/Developer ]]; then
    export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
fi
build_dir="$PWD/.build/xcode"
app="Rum - MACOS.app"
mkdir -p .build/qa dist
./scripts/build-neural.sh
xcodebuild -project 'Rum - MACOS.xcodeproj' -scheme Rum -configuration Release \
    -destination 'platform=macOS,arch=arm64' -derivedDataPath "$build_dir" \
    build > .build/qa/build.log 2>&1 || { tail -50 .build/qa/build.log; exit 1; }
product="$build_dir/Build/Products/Release/$app"
codesign --verify --strict --deep "$product"
stage="$(mktemp -d "$PWD/.build/package.XXXXXX")"
trap 'rm -rf "$stage"' EXIT
ditto "$product" "$stage/$app"
# A test build shows its full version, such as RUM_SEMANTIC_VERSION=1.2.0-beta.1. Tagged CI builds do the same.
if [[ -n "${RUM_SEMANTIC_VERSION:-}" ]]; then
    /usr/bin/plutil -replace RumSemanticVersion -string "$RUM_SEMANTIC_VERSION" "$stage/$app/Contents/Info.plist"
fi
./scripts/embed-neural.sh "$stage/$app"
ditto -c -k --sequesterRsrc --keepParent "$stage/$app" "$stage/Rum-macOS-arm64.zip"
if [[ -e "dist/$app" ]]; then
    if [[ "$(/usr/bin/plutil -extract CFBundleIdentifier raw "dist/$app/Contents/Info.plist")" != app.rum.macos ]]; then
        echo "Destination is not a Rum build" >&2
        exit 1
    fi
    mv "dist/$app" "$stage/previous.app"
fi
mv "$stage/$app" "dist/$app"
mv "$stage/Rum-macOS-arm64.zip" dist/
(cd dist && shasum -a 256 Rum-macOS-arm64.zip > SHA256SUMS.txt)
printf 'Release built at %s/dist/%s\n' "$PWD" "$app"
