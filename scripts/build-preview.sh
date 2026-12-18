#!/bin/bash
# Build a local GUI preview with the Swift toolchain, without loading Xcode IDE plugins.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
build_variant=preview
bundle_identifier=app.rum.macos
swift_options=(-module-name Rum -O -parse-as-library -swift-version 6 -strict-concurrency=complete)

if [[ $# -eq 1 && "${1:-}" == "--development" ]]; then
    build_variant=development
    bundle_identifier=app.rum.macos.development
    swift_options+=(-D RUM_DEVELOPMENT)
elif [[ $# -ne 0 ]]; then
    printf 'Usage: %s [--development]\n' "$0" >&2
    exit 2
fi

sdk_path="$(/usr/bin/xcrun --sdk macosx --show-sdk-path)"
swift_compiler="$(/usr/bin/xcrun --find swiftc)"
build_directory="$repo_root/.build/$build_variant"
preview_app="$build_directory/Rum - MACOS.app"
preview_info="$preview_app/Contents/Info.plist"

mkdir -p "$preview_app/Contents/MacOS" "$preview_app/Contents/Resources" "$build_directory/ModuleCache"

swift_sources=()
while IFS= read -r -d '' source_path; do
    swift_sources+=("$source_path")
done < <(/usr/bin/find "$repo_root/src/Rum" -type f -name '*.swift' -print0)

/usr/bin/xcrun --sdk macosx clang -target arm64-apple-macos26.0 -fno-objc-arc -O2 \
    -c "$repo_root/src/RumBridge/RumBridge.m" -o "$build_directory/RumBridge.o"
"$swift_compiler" \
    "${swift_options[@]}" \
    -import-objc-header "$repo_root/src/RumBridge/include/RumBridge.h" \
    "$build_directory/RumBridge.o" -framework MetalFX \
    -target arm64-apple-macos26.0 -sdk "$sdk_path" \
    -module-cache-path "$build_directory/ModuleCache" \
    -o "$preview_app/Contents/MacOS/Rum - MACOS" "${swift_sources[@]}"

cp "$repo_root/config/Info.plist" "$preview_info"
cp -R "$repo_root/src/Rum/Resources/." "$preview_app/Contents/Resources/"
rm -rf "$preview_app/Contents/Resources/Assets.xcassets"
# Make the same artwork available to the swiftc-only build without actool.
assets="$repo_root/src/Rum/Resources/Assets.xcassets"
cp "$assets/Twilight.imageset/Twilight.jpg" "$assets/RumMark.imageset/RumMark.png" \
    "$assets/PSVH.imageset/PSVH.png" "$preview_app/Contents/Resources/"

iconset_source="$repo_root/src/Rum/Resources/Assets.xcassets/AppIcon.appiconset"
if [[ -d "$iconset_source" ]]; then
    iconset_stage="$build_directory/AppIcon.iconset"
    rm -rf "$iconset_stage"
    mkdir -p "$iconset_stage"
    cp "$iconset_source"/*.png "$iconset_stage/"
    /usr/bin/iconutil -c icns "$iconset_stage" -o "$preview_app/Contents/Resources/AppIcon.icns"
    rm -rf "$iconset_stage"
    /usr/bin/plutil -replace CFBundleIconFile -string AppIcon "$preview_info"
fi

# Bundle runtime .metal shader sources so MetalLibraryLoader always has a single-source-of-truth fallback
# when Metal Toolchain is absent or RUM_PRECOMPILED_METALLIB=0 is set.
mkdir -p "$preview_app/Contents/Resources/Shaders"
cp "$repo_root/src/Rum/Shaders"/*.metal "$repo_root/src/Rum/Shaders"/*.h "$preview_app/Contents/Resources/Shaders/"

# Precompile Metal shaders into default.metallib when the Metal Toolchain component is installed.
if /usr/bin/xcrun --sdk macosx metal --version >/dev/null 2>&1; then
    metal_sources=()
    while IFS= read -r -d '' shader_path; do
        metal_sources+=("$shader_path")
    done < <(/usr/bin/find "$repo_root/src/Rum/Shaders" -type f -name '*.metal' -print0)
    if [[ ${#metal_sources[@]} -gt 0 ]]; then
        /usr/bin/xcrun --sdk macosx metal -std=metal3.1 -mmacosx-version-min=15.0 -O2 \
            -I "$repo_root/src/Rum/Shaders" \
            -o "$preview_app/Contents/Resources/default.metallib" "${metal_sources[@]}"
    fi
else
    rm -f "$preview_app/Contents/Resources/default.metallib"
fi
preview_version="$(awk '/^[[:space:]]*MARKETING_VERSION:/ {print $2; exit}' "$repo_root/project.yml")"
test -n "$preview_version"
/usr/bin/plutil -replace CFBundleExecutable -string "Rum - MACOS" "$preview_info"
/usr/bin/plutil -replace CFBundleIdentifier -string "$bundle_identifier" "$preview_info"
/usr/bin/plutil -replace CFBundleName -string "Rum - MACOS" "$preview_info"
/usr/bin/plutil -replace CFBundleDevelopmentRegion -string en "$preview_info"
/usr/bin/plutil -replace CFBundleShortVersionString -string "$preview_version" "$preview_info"
/usr/bin/plutil -replace CFBundleVersion -string 1 "$preview_info"
/usr/bin/plutil -replace LSMinimumSystemVersion -string 26.0 "$preview_info"

# Ad-hoc signing is for this local preview only, not Developer ID distribution.
/usr/bin/codesign --force --sign - --options runtime \
    --entitlements "$repo_root/config/Rum.entitlements" "$preview_app"
/usr/bin/codesign --verify --strict "$preview_app"
printf 'Built local preview: %s\n' "$preview_app"
