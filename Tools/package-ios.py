"""Build an unsigned device archive from the installed iOS SDK, including on a Mac without simulator runtimes."""
import os
import pathlib
import plistlib
import shutil
import subprocess
import tempfile
import zipfile

root = pathlib.Path(__file__).resolve().parents[1]
os.chdir(root)
sdk = subprocess.check_output(["xcrun", "--sdk", "iphoneos", "--show-sdk-path"], text=True).strip()
target = "arm64-apple-ios17.0"
scratch = root / ".build/mobile-kit"
common = ["swift", "build", "--configuration", "release", "--sdk", sdk, "--triple", target, "--scratch-path", str(scratch)]
for name in ["Transport", "Media", "SharedFiles"]:
    subprocess.run(common + ["--target", name], check=True)
binary_dir = pathlib.Path(subprocess.check_output(common + ["--show-bin-path"], text=True).strip())
with tempfile.TemporaryDirectory() as work:
    app = pathlib.Path(work) / "Payload/DualScreen Display.app"
    app.mkdir(parents=True)
    objects = [str(p) for name in ["Wire", "Transport", "CKCP", "Media", "SharedFiles"] for p in (binary_dir / (name + ".build")).rglob("*.o")]
    args = ["xcrun", "--sdk", "iphoneos", "swiftc", "-O", "-swift-version", "5", "-parse-as-library",
            "-target", target, "-sdk", sdk, "-I", str(binary_dir / "Modules"), "-I", str(binary_dir / "CKCP.build"),
            "-Xcc", "-I" + str(root / "Sources/CKCP/include"), "-lsqlite3", "-framework", "Network",
            "-framework", "Security", "-framework", "AVFoundation", "-framework", "MetalKit", "-framework", "UIKit",
            "-module-name", "DualScreenDisplay", "-o", str(app / "DualScreenDisplay")]
    subprocess.run(args + [str(p) for p in sorted((root / "Apps/DualScreen").glob("*.swift"))] + objects, check=True)
    info = plistlib.loads((root / "Apps/Mobile-Info.plist").read_bytes())
    info.update(CFBundleIdentifier="net.dualscreen.studio", CFBundleExecutable="DualScreenDisplay", CFBundleName="DualScreen Display",
                CFBundleShortVersionString="0.1.0", CFBundleVersion="1", MinimumOSVersion="17.0",
                CFBundleSupportedPlatforms=["iPhoneOS"], UIDeviceFamily=[1,2], LSRequiresIPhoneOS=True)
    info.pop("DualScreenAppGroup",None)
    (app / "Info.plist").write_bytes(plistlib.dumps(info))
    for path in (root / "Apps/DualScreen").glob("*.lproj"):
        shutil.copytree(path, app / path.name)
    dist=root / "dist"
    dist.mkdir(exist_ok=True)
    temp=dist / "DualScreen-Display-unsigned.ipa.tmp"
    with zipfile.ZipFile(temp,"w",compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(app.rglob("*")):
            if path.is_file(): archive.write(path,path.relative_to(work))
    temp.replace(dist / "DualScreen-Display-unsigned.ipa")
