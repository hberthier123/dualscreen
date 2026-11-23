#!/bin/sh
# stage-5k-host.sh VERSION BUILD [DEST] — local arm64 build of the menu-bar-only "DualScreen 5K Host" into DEST
# (default dist/next, where the installed host runs from: pass another directory while a host is running).
# Signed ad hoc with a fixed designated requirement, so Keychain "Always Allow" and Screen Recording survive rebuilds.
set -eu
cd "$(dirname "$0")/.."
version=${1:?version}; build=${2:?build}; dest=${3:-dist/next}
name="DualScreen 5K Host"; id=net.dualscreen.retina5k.host
xcodebuild -project DualScreen.xcodeproj -scheme DualScreen -configuration Release -derivedDataPath .build/ReleaseApp \
    -destination 'platform=macOS,arch=arm64' ARCHS=arm64 ONLY_ACTIVE_ARCH=YES CODE_SIGN_IDENTITY=- DEVELOPMENT_TEAM= \
    DS_HOST_ENTITLEMENTS=Apps/Signing/LocalHost.entitlements build > .build/stage-5k-host.log 2>&1 \
    || { grep -E 'error:' .build/stage-5k-host.log | head -20; exit 1; }
src=.build/ReleaseApp/Build/Products/Release/DualScreen.app
rm -rf $dest && mkdir -p "$dest/$name.app/Contents/MacOS"
contents="$dest/$name.app/Contents"
for item in Frameworks Resources Info.plist PkgInfo; do
    if [ -e "$src/Contents/$item" ]; then ditto "$src/Contents/$item" "$contents/$item"; fi
done
ditto "$src/Contents/MacOS/DualScreen" "$contents/MacOS/$name"
p="$contents/Info.plist"
plutil -replace CFBundleShortVersionString -string "$version" "$p"
plutil -replace CFBundleVersion -string "$build" "$p"
plutil -replace CFBundleName -string "$name" "$p"
plutil -replace CFBundleDisplayName -string "$name" "$p" 2>/dev/null || plutil -insert CFBundleDisplayName -string "$name" "$p"
plutil -replace CFBundleExecutable -string "$name" "$p"
plutil -replace CFBundleIdentifier -string "$id" "$p"
plutil -replace LSUIElement -bool YES "$p" 2>/dev/null || plutil -insert LSUIElement -bool YES "$p"
codesign --force --sign - --identifier "$id" --options runtime --entitlements Apps/Signing/LocalHost.entitlements \
    -r="designated => identifier \"$id\"" "$dest/$name.app"
codesign --verify --deep --strict "$dest/$name.app"
echo "staged $dest/$name.app $version ($build)"
