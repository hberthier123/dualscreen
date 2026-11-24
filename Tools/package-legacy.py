"""Build the universal, display-only AppKit client using the installed macOS SDK."""
from pathlib import Path
import os
import plistlib
import shutil
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
os.chdir(root)
def run(*args):
    subprocess.run([str(x) for x in args],check=True)

dist = root / "dist"
dist.mkdir(exist_ok=True)
(root / ".build").mkdir(exist_ok=True)
with tempfile.TemporaryDirectory(dir=root/".build") as work:
    stage=Path(work)
    app=stage/"DualScreen Legacy Display.app"
    exe=app/"Contents/MacOS/DualScreenDisplay"
    exe.parent.mkdir(parents=True)
    resources=app/"Contents/Resources"
    resources.mkdir()
    shutil.copy2("Apps/DualScreen/DualScreen.icns", resources/"DualScreen.icns")
    for language in Path("Apps/DualScreen").glob("*.lproj"):
        shutil.copytree(language,resources/language.name)
    info=dict(CFBundleName="DualScreen Display",CFBundleDisplayName="DualScreen Legacy Display",
              CFBundleIdentifier="net.dualscreen.legacydisplay",CFBundleExecutable=exe.name,
              CFBundlePackageType="APPL",CFBundleIconFile="DualScreen.icns",CFBundleVersion="46",CFBundleShortVersionString="0.11.7",
              CFBundleDevelopmentRegion="en",LSMinimumSystemVersion="10.15.7",NSHighResolutionCapable=True,
              NSBonjourServices=["_dualscreen._udp"],NSLocalNetworkUsageDescription="Find and connect to the computer sharing its display.")
    (app/"Contents/Info.plist").write_bytes(plistlib.dumps(info))
    binaries=[]
    for arch,minimum in [("x86_64","10.15.7"),("arm64","11.0")]:
        d=stage/arch;d.mkdir()
        triple=f"{arch}-apple-macosx{minimum}"
        (d/"module.modulemap").write_text('module CKCP { header "'+str(root/"Sources/CKCP/include/ikcp.h")+'" export * }\n'
            'module CRetinaPhoto { header "'+str(root/"Sources/CRetinaPhoto/include/retina_photo.h")+'" export * }\n')
        obj=d/"kcp.o"
        run("xcrun","clang","-O2","-target",triple,"-I","Sources/CKCP/include","-c","Sources/CKCP/ikcp.c","-o",obj)
        # Photo codec: AVX2 on Intel halves the viewer's inverse bit transpose (25 -> 12 ms per 5K frame on an
        # i5-7500) and BMI2 (pdep) expands the sparse planes; RetinaVideoViewer.announcesPhoto only offers the codec
        # on CPUs that have both.
        photo=[]
        for source in ["retina_photo","retina_interval","bitshuffle_core","iochain"]:
            photo.append(d/(source+".o"))
            run("xcrun","clang","-O2","-w","-target",triple,*(["-mavx2","-mbmi2"] if arch=="x86_64" else []),"-I","Sources/CRetinaPhoto/include",
                "-I","Sources/CRetinaPhoto","-c","Sources/CRetinaPhoto/"+source+".c","-o",photo[-1])
        swift=["xcrun","swiftc","-O","-swift-version","5","-target",triple,"-I",d,"-L",d]
        for module in ["Wire","Media","Transport"]:
            run(*swift,"-parse-as-library","-emit-library","-static","-emit-module","-emit-module-path",d/(module+".swiftmodule"),
                "-module-name",module,*sorted(Path("Sources",module).glob("*.swift")),"-o",d/("lib"+module+".a"))
        binary=d/"display"
        run(*swift,"-parse-as-library","Apps/LegacyDisplay/main.swift","Apps/DualScreen/DisplayReceiver.swift","Apps/DualScreen/Surface.swift",
            "-lMedia","-lTransport","-lWire","-framework","AudioToolbox",obj,*photo,"-o",binary)
        binaries.append(binary)
    run("xcrun","lipo","-create",*binaries,"-output",exe)
    # Old macOS installations may lack newer Swift compatibility libraries.
    run("xcrun","swift-stdlib-tool","--copy","--scan-executable",exe,"--platform","macosx","--destination",app/"Contents/Frameworks")
    run("install_name_tool","-add_rpath","@executable_path/../Frameworks",exe)
    run("codesign","--force","--deep","--sign","-",app)
    # A fixed designated requirement keeps Keychain access across local rebuilds (ad hoc cdhash changes every build).
    run("codesign","--force","--sign","-","-r=designated => identifier \"net.dualscreen.legacydisplay\"",app)
    run("codesign","--verify","--deep","--strict",app)
    archive=stage/"DualScreen-Legacy-Display.zip"
    run("ditto","-c","-k","--keepParent",app,archive)
    os.replace(archive,dist/archive.name)
