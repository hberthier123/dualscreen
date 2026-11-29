#!/bin/sh
# stage-5k-host.sh [VERSION BUILD] DEST — local arm64 build of the menu-bar-only "DualScreen 5K Host" into DEST
# DEST is a new directory. Existing bundles may be running.
# Signed ad hoc with a fixed designated requirement, so Keychain "Always Allow" and Screen Recording survive rebuilds.
set -eu
cd "$(dirname "$0")/.."
. ./Apps/Release.xcconfig
case $# in
    1) version=$DS_5K_VERSION; build=$DS_5K_BUILD; dest=$1 ;;
    3) version=$1; build=$2; dest=$3 ;;
    *) echo "Usage: $0 [VERSION BUILD] DEST" >&2; exit 2 ;;
esac
[ ! -e "$dest" ] || { echo "Staging directory already exists: $dest" >&2; exit 2; }
mkdir -p .build
name="DualScreen 5K Host"; id=net.dualscreen.retina5k.host
xcodebuild -project DualScreen.xcodeproj -scheme DualScreen -configuration Release -derivedDataPath .build/ReleaseApp \
    -destination 'platform=macOS,arch=arm64' ARCHS=arm64 ONLY_ACTIVE_ARCH=YES CODE_SIGN_IDENTITY=- DEVELOPMENT_TEAM= \
    DS_HOST_ENTITLEMENTS=Apps/Signing/LocalHost.entitlements build > .build/stage-5k-host.log 2>&1 \
    || { grep -E 'error:' .build/stage-5k-host.log | head -20; exit 1; }
src=.build/ReleaseApp/Build/Products/Release/DualScreen.app
mkdir -p "$(dirname "$dest")"
work=$(mktemp -d "$(dirname "$dest")/.stage-5k.XXXXXX")
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/$name.app/Contents/MacOS"
contents="$work/$name.app/Contents"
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
    -r="designated => identifier \"$id\"" "$work/$name.app"
codesign --verify --deep --strict "$work/$name.app"
mkdir "$dest"
mv "$work/$name.app" "$dest/"
echo "staged $dest/$name.app $version ($build)"
