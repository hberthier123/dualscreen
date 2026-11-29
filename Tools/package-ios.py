"""Package the unsigned iOS device app built by the project's Xcode scheme."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
build = root / ".build" / "iOSDelivery"
subprocess.run([
    "xcodebuild", "-project", str(root / "DualScreen.xcodeproj"),
    "-scheme", "DualScreen Display", "-configuration", "Release",
    "-destination", "generic/platform=iOS", "-derivedDataPath", str(build),
    "CODE_SIGNING_ALLOWED=NO", "build",
], check=True)
app = build / "Build/Products/Release-iphoneos/DualScreen Display.app"
dist = root / "dist"
dist.mkdir(exist_ok=True)
with tempfile.TemporaryDirectory(dir=dist) as directory:
    stage = Path(directory)
    payload = stage / "Payload"
    payload.mkdir()
    shutil.copytree(app, payload / app.name, symlinks=True)
    archive = stage / "DualScreen-Display-unsigned.ipa"
    subprocess.run(["ditto", "-c", "-k", "--keepParent", str(payload), str(archive)], check=True)
    os.replace(archive, dist / archive.name)
