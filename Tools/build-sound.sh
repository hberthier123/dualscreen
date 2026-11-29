#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
src=Apps/Extensions/DualScreenSound
out=.build/drivers/DualScreenSound.driver/Contents
mkdir -p "$out/MacOS" "$out/Resources"
cp "$src/Info.plist" "$out/Info.plist"
cp "$src/LICENSE" "$out/Resources/LICENSE"
xcrun clang -O2 -bundle -arch arm64 -arch x86_64 -mmacosx-version-min=14.0 -fblocks -Wno-format-extra-args \
    '-DkDriver_Name="DualScreenSound"' '-DkDevice_Name="DualScreen Microphone"' \
    '-DkPlugIn_BundleID="net.dualscreen.sound"' -DkHas_Driver_Name_Format=false \
    "$src/BlackHole.c" -framework CoreAudio -framework Accelerate -framework CoreFoundation \
    -o "$out/MacOS/DualScreenSound"
driver=.build/drivers/DualScreenSound.driver
if [ -n "${SIGN_IDENTITY:-}" ] && [ "$SIGN_IDENTITY" != "-" ]; then
    codesign --force --options runtime --timestamp --sign "$SIGN_IDENTITY" "$driver"
else
    codesign --force --sign - "$driver"
fi
stage=$(mktemp -d .build/drivers/package.XXXXXX)
trap 'rm -rf "$stage"' EXIT
root="$stage/root"
mkdir -p "$root/Library/Audio/Plug-Ins/HAL"
ditto "$driver" "$root/Library/Audio/Plug-Ins/HAL/DualScreenSound.driver"
python3 - "$stage/components.plist" <<'COMPONENTS'
import plistlib, sys
with open(sys.argv[1], "wb") as output:
    plistlib.dump([dict(RootRelativeBundlePath="Library/Audio/Plug-Ins/HAL/DualScreenSound.driver",
                        BundleIsRelocatable=False, BundleIsVersionChecked=True,
                        BundleHasStrictIdentifier=True, BundleOverwriteAction="upgrade")], output)
COMPONENTS
version=$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' "$driver/Contents/Info.plist")
mkdir "$stage/scripts"
cat > "$stage/scripts/postinstall" <<'POSTINSTALL'
#!/bin/sh
# An offline target volume will pick up the HAL driver on its next boot.
if [ "$3" = "/" ]; then exec /bin/launchctl kickstart -k system/com.apple.audio.coreaudiod; fi
exit 0
POSTINSTALL
chmod 755 "$stage/scripts/postinstall"
set -- --scripts "$stage/scripts" --root "$root" --component-plist "$stage/components.plist" --install-location / --identifier net.dualscreen.sound.pkg --version "$version"
if [ -n "${INSTALLER_IDENTITY:-}" ]; then set -- "$@" --sign "$INSTALLER_IDENTITY" --timestamp; fi
pkgbuild "$@" .build/drivers/DualScreenSound.pkg
