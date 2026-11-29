#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
. ./Apps/Release.xcconfig
mkdir -p dist .build
stage=$(mktemp -d .build/delivery.XXXXXX)
trap 'rm -rf "$stage"' EXIT
identity=${SIGN_IDENTITY:--}
set -- -project DualScreen.xcodeproj -scheme DualScreen -configuration Release \
    -derivedDataPath .build/ReleaseApp -destination 'platform=macOS,arch=arm64' \
    "ARCHS=arm64 x86_64" ONLY_ACTIVE_ARCH=NO "CODE_SIGN_IDENTITY=$identity" "DEVELOPMENT_TEAM=${DEVELOPER_TEAM:-}" \
    "DUALSCREEN_FEED_URL=${UPDATE_FEED_URL:-}" "DUALSCREEN_UPDATE_KEY=${UPDATE_PUBLIC_KEY:-}"
if [ -n "${NOTARY_PROFILE:-}" ]; then
    : "${SIGN_IDENTITY:?Developer ID Application identity required for notarization}"
    : "${INSTALLER_IDENTITY:?Developer ID Installer identity required for the audio installer}"
    : "${DEVELOPER_TEAM:?}" "${UPDATE_FEED_URL:?}" "${UPDATE_PUBLIC_KEY:?}" "${RELEASE_BUILD:?Numeric build number required}"
    case "$UPDATE_FEED_URL" in https://*) ;; *) echo "The signed update feed requires HTTPS" >&2; exit 2;; esac
    [ "$identity" != "-" ] || exit 2
fi
if [ "$identity" = "-" ]; then
    set -- "$@" DS_HOST_ENTITLEMENTS=Apps/Signing/LocalHost.entitlements
else
    : "${DEVELOPER_TEAM:?}"
    set -- "$@" CODE_SIGN_STYLE=Manual "DS_HOST_PROFILE_NAME=${DS_HOST_PROFILE_NAME:-}" \
        "DS_CAMERA_PROFILE_NAME=${DS_CAMERA_PROFILE_NAME:-}" "DS_FILES_PROFILE_NAME=${DS_FILES_PROFILE_NAME:-}" \
        ENABLE_HARDENED_RUNTIME=YES OTHER_CODE_SIGN_FLAGS=--timestamp \
        "DUALSCREEN_GROUP=$DEVELOPER_TEAM.net.dualscreen.files" \
        DS_HOST_ENTITLEMENTS=Apps/Signing/Host.entitlements DS_FILES_ENTITLEMENTS=Apps/Signing/Files.entitlements \
        DS_CAMERA_ENTITLEMENTS=Apps/Signing/Camera.entitlements
fi
if [ -n "${RELEASE_BUILD:-}" ]; then
    case "$RELEASE_BUILD" in *[!0-9]*) exit 2;; esac
    set -- "$@" "CURRENT_PROJECT_VERSION=$RELEASE_BUILD"
fi
xcodebuild "$@" build
ditto .build/ReleaseApp/Build/Products/Release/DualScreen.app "$stage/DualScreen.app"
codesign --verify --deep --strict "$stage/DualScreen.app"
test -s "$stage/DualScreen.app/Contents/Resources/DualScreen.icns"
codesign -d --entitlements - --xml "$stage/DualScreen.app" > "$stage/host.entitlements" 2>/dev/null
[ "$(/usr/libexec/PlistBuddy -c 'Print :com.apple.security.device.audio-input' "$stage/host.entitlements")" = true ]
if [ "$identity" != "-" ]; then
    codesign -dv --verbose=4 "$stage/DualScreen.app" 2>&1 | grep -q '(runtime)'
fi
Tools/build-sound.sh
cp .build/drivers/DualScreenSound.pkg "$stage/"
ditto -c -k --keepParent "$stage/DualScreen.app" "$stage/DualScreen-macOS.zip"
if [ -n "${NOTARY_PROFILE:-}" ]; then
    [ -f "$stage/DualScreen.app/Contents/embedded.provisionprofile" ] || { echo "Host system-extension capability needs a Developer ID provisioning profile" >&2; exit 2; }
    sparkle=.build/ReleaseApp/SourcePackages/artifacts/sparkle/Sparkle/bin
    account=${SPARKLE_KEY_ACCOUNT:-ed25519}
    [ "$("$sparkle/generate_keys" --account "$account" -p)" = "$UPDATE_PUBLIC_KEY" ] || { echo "Sparkle public key mismatch" >&2; exit 2; }
    build=$(/usr/libexec/PlistBuddy -c 'Print :CFBundleVersion' "$stage/DualScreen.app/Contents/Info.plist")
    feed="$stage/updates"
    mkdir "$feed"
    history=${UPDATE_HISTORY_DIR:-dist/updates}
    if [ -d "$history" ]; then ditto "$history" "$feed"; fi
    feedname=${UPDATE_FEED_URL##*/}
    case "$feedname" in ''|*[!a-zA-Z0-9._-]*) echo "Expected a feed filename" >&2; exit 2;; esac
    if [ "${FIRST_RELEASE:-0}" != 1 ]; then
        curl --fail --silent --show-error --proto '=https' "$UPDATE_FEED_URL" -o "$stage/published.xml"
        if [ -f "$feed/$feedname" ]; then
            cmp -s "$feed/$feedname" "$stage/published.xml" || { echo "Published feed and local release history differ" >&2; exit 2; }
        fi
        cp "$stage/published.xml" "$feed/$feedname"
    fi
    if [ -f "$feed/$feedname" ]; then
        python3 - "$feed/$feedname" "$build" <<'PYFEED'
import sys
import xml.etree.ElementTree as ET
published = ET.parse(sys.argv[1])
attribute = "{http://www.andymatuschak.org/xml-namespaces/sparkle}version"
versions = [int(node.text) for node in published.iter(attribute)]
versions.extend(int(node.attrib[attribute]) for node in published.iter() if attribute in node.attrib)
if versions and int(sys.argv[2]) <= max(versions):
    raise SystemExit("Release build must exceed all published versions")
PYFEED
    fi
    archive="DualScreen-$build-macOS.zip"
    [ ! -e "$feed/$archive" ] || { echo "Release build already exists" >&2; exit 2; }
    xcrun notarytool submit "$stage/DualScreen-macOS.zip" --keychain-profile "$NOTARY_PROFILE" --wait
    xcrun stapler staple "$stage/DualScreen.app"
    xcrun stapler validate "$stage/DualScreen.app"
    xcrun notarytool submit "$stage/DualScreenSound.pkg" --keychain-profile "$NOTARY_PROFILE" --wait
    xcrun stapler staple "$stage/DualScreenSound.pkg"
    xcrun stapler validate "$stage/DualScreenSound.pkg"
    ditto -c -k --keepParent "$stage/DualScreen.app" "$stage/DualScreen-macOS.zip"
    cp "$stage/DualScreen-macOS.zip" "$feed/$archive"
    set -- --account "$account" --versions "$build" --maximum-versions 0 --download-url-prefix "${UPDATE_FEED_URL%/*}/"
    case "${UPDATE_CHANNEL:-stable}" in beta) set -- "$@" --channel beta;; stable) ;; *) exit 2;; esac
    "$sparkle/generate_appcast" "$@" -o "$feed/$feedname" "$feed"
    if [ -d dist/updates ]; then mv dist/updates "$stage/previous-updates"; fi
    mv "$feed" dist/updates
fi
set -- DualScreen.app DualScreen-macOS.zip DualScreenSound.pkg
if [ "$identity" = "-" ]; then
    # A separate app identity lets macOS distinguish the local 5K host from Xcode builds.
    retina_name="DualScreen 5K Host"
    retina_id="net.dualscreen.retina5k.host"
    retina_app="$stage/$retina_name.app"
    contents="$retina_app/Contents"
    mkdir -p "$contents/MacOS"
    for item in Frameworks Resources Info.plist PkgInfo; do
        ditto "$stage/DualScreen.app/Contents/$item" "$contents/$item"
    done
    # Team-provisioned Finder and camera extensions belong to the normal distribution.
    ditto "$stage/DualScreen.app/Contents/MacOS/DualScreen" "$contents/MacOS/$retina_name"
    plutil -replace CFBundleShortVersionString -string "${RETINA_VERSION:-$DS_5K_VERSION}" "$contents/Info.plist"
    plutil -replace CFBundleVersion -string "${RETINA_BUILD:-$DS_5K_BUILD}" "$contents/Info.plist"
    plutil -replace CFBundleName -string "$retina_name" "$contents/Info.plist"
    plutil -replace CFBundleDisplayName -string "$retina_name" "$contents/Info.plist"
    plutil -replace CFBundleExecutable -string "$retina_name" "$contents/Info.plist"
    plutil -replace CFBundleIdentifier -string "$retina_id" "$contents/Info.plist"
    plutil -replace LSUIElement -bool YES "$contents/Info.plist"
    codesign --force --sign - -r="designated => identifier \"$retina_id\"" --identifier "$retina_id" --options runtime \
        --entitlements Apps/Signing/LocalHost.entitlements "$retina_app"
    codesign --verify --deep --strict "$retina_app"
    ditto -c -k --keepParent "$retina_app" "$stage/DualScreen-5K-Host.zip"
    set -- "$@" DualScreen-5K-Host.zip
    if [ "${KEEP_INSTALLED_5K_HOST:-0}" != 1 ] || [ ! -d "dist/$retina_name.app" ]; then
        set -- "$@" "$retina_name.app"
    fi
fi
for item do
    if [ -e "dist/$item" ]; then mv "dist/$item" "$stage/previous-$item"; fi
    mv "$stage/$item" dist/
done
