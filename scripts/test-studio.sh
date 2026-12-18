#!/bin/bash
# Run in a logged-in macOS desktop session. No capture card or camera permission required.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -z "${DEVELOPER_DIR:-}" && -d /Applications/Xcode.app/Contents/Developer ]]; then
    export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
fi
mkdir -p .build/qa
swift test
xcrun swift-format lint --strict --recursive src/Rum Tests Package.swift
xcodebuild -project 'Rum - MACOS.xcodeproj' -scheme Rum -configuration Release \
    -destination 'platform=macOS,arch=arm64' -derivedDataPath "$PWD/.build/qa-xcode" \
    SWIFT_ACTIVE_COMPILATION_CONDITIONS=RUM_QA PRODUCT_BUNDLE_IDENTIFIER=app.rum.macos.qa \
    build > .build/qa/qa-build.log 2>&1 || { tail -50 .build/qa/qa-build.log; exit 1; }
app='.build/qa-xcode/Build/Products/Release/Rum - MACOS.app'
"$app/Contents/MacOS/Rum - MACOS" --smoke-test 2>&1 | tee .build/qa/smoke.log
awk '
  /^QA done/ { done=1 }
  /^QA stopped/ && /state=idle/ { stopped=1 }
  /^QA .*state=running/ && /error=-/ {
    for (i=1;i<=NF;i++) if ($i ~ /^presented=/) {split($i, rate, "="); if (rate[2]+0 > 0) seen[$2]=1}
    if ($0 ~ /front=false|visible=false/) hidden=1
  }
  END {
    if (hidden) print "Window was in the background. Do not use these samples for benchmarking."
    if (!done || !stopped || !seen["1080p-2x"] || !seen["720p-2x-split"] || !seen["passthrough"] ||
      !seen["expanded-and-restored"] || !seen["restart-independent"]) exit 1
  }
' .build/qa/smoke.log
