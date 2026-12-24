#!/bin/bash
set -euo pipefail

# Sign and notarize an already-built Rum app. This is intentionally separate from the
# normal local build because Developer ID certificates and notary credentials are
# machine-owned secrets.
root="$(cd "$(dirname "$0")/.." && pwd)"
app="${1:-$root/dist/Rum - MACOS.app}"
identity="${DEVELOPER_ID_APPLICATION:-}"
profile="${NOTARY_PROFILE:-}"

if [[ -z "$identity" ]]; then
    echo "Set DEVELOPER_ID_APPLICATION to the exact Developer ID Application identity." >&2
    exit 2
fi
if [[ -z "$profile" ]]; then
    echo "Set NOTARY_PROFILE to a notarytool keychain profile." >&2
    exit 2
fi
if [[ ! -d "$app" ]]; then
    echo "App not found: $app" >&2
    exit 2
fi

version="$(/usr/bin/plutil -extract CFBundleShortVersionString raw "$app/Contents/Info.plist")"
codesign --force --options runtime --timestamp --sign "$identity" \
    --entitlements "$root/config/RumNR.entitlements" "$app/Contents/MacOS/RumNR"
codesign --force --options runtime --timestamp --sign "$identity" \
    --entitlements "$root/config/Rum.entitlements" "$app"
codesign --verify --deep --strict --verbose=2 "$app"

stage="$(mktemp -d "$root/.build/notary.XXXXXX")"
trap 'rm -rf "$stage"' EXIT
ditto "$app" "$stage/Rum - MACOS.app"
ditto -c -k --sequesterRsrc --keepParent "$stage/Rum - MACOS.app" "$stage/Rum-$version-macOS-arm64.zip"
xcrun notarytool submit "$stage/Rum-$version-macOS-arm64.zip" \
    --keychain-profile "$profile" --wait
xcrun stapler staple "$app"
xcrun stapler validate "$app"

image_root="$stage/dmg-root"
mkdir -p "$image_root"
ditto "$app" "$image_root/Rum - MACOS.app"
ln -s /Applications "$image_root/Applications"
hdiutil create -volname Rum -srcfolder "$image_root" -format UDZO "$stage/Rum-v$version-macOS-arm64.dmg"
xcrun notarytool submit "$stage/Rum-v$version-macOS-arm64.dmg" \
    --keychain-profile "$profile" --wait
xcrun stapler staple "$stage/Rum-v$version-macOS-arm64.dmg"
xcrun stapler validate "$stage/Rum-v$version-macOS-arm64.dmg"

mkdir -p "$root/dist/v$version"
ditto "$app" "$root/dist/v$version/Rum-v$version-macOS-arm64.app"
ditto -c -k --sequesterRsrc --keepParent "$app" "$root/dist/v$version/Rum-v$version-macOS-arm64.zip"
cp "$stage/Rum-v$version-macOS-arm64.dmg" "$root/dist/v$version/"
(cd "$root/dist/v$version" && shasum -a 256 Rum-v$version-macOS-arm64.dmg Rum-v$version-macOS-arm64.zip > SHA256SUMS.txt)
echo "Signed and notarized release written to $root/dist/v$version"
