#!/bin/sh
# Build a double-clickable Mars.app in target/.
set -e
cd "$(dirname "$0")/.."
cargo build --release
APP=target/Mars.app
mkdir -p "$APP/Contents/MacOS"
cp target/release/mars-walk "$APP/Contents/MacOS/mars-walk"
cat > "$APP/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleExecutable</key><string>mars-walk</string>
  <key>CFBundleIdentifier</key><string>local.marswalk</string>
  <key>CFBundleName</key><string>Mars</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>NSHighResolutionCapable</key><true/>
</dict></plist>
PLIST
echo "built $APP"
