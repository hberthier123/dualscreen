// swift-tools-version: 5.10
import PackageDescription

let package = Package(
    name: "DualScreen",
    defaultLocalization: "en",
    platforms: [.macOS(.v14), .iOS(.v17)],
    products: [
        .library(name: "DualScreenKit", targets: ["Wire", "Ports", "Transport", "Media", "DesktopCapture", "SharedFiles"]),
        .executable(name: "wire-check", targets: ["WireCheck"]),
        .executable(name: "link-check", targets: ["Bench"]),
        .executable(name: "video-check", targets: ["VideoCheck"])
    ],
    targets: [
        .target(name: "Wire"),
        .executableTarget(name: "VideoCheck", dependencies: ["Media", "DesktopCapture", "Transport", "Wire"]),
        .executableTarget(name: "RetinaLoop", dependencies: ["Media", "Wire"]),
        .target(name: "SharedFiles", dependencies: ["Wire"], linkerSettings: [.linkedLibrary("sqlite3")]),
        .testTarget(name: "FileTests", dependencies: ["SharedFiles", "Wire"]),
        .target(name: "CRetinaPhoto", exclude: ["LICENSE"], linkerSettings: [.linkedFramework("AudioToolbox")]),
        .target(name: "Media", dependencies: ["Wire", "CRetinaPhoto"]),
        .target(name: "VirtualDisplay", linkerSettings: [.linkedFramework("CoreGraphics", .when(platforms: [.macOS]))]),
        .target(name: "DesktopCapture", dependencies: ["Media", "Wire", .target(name: "VirtualDisplay", condition: .when(platforms: [.macOS]))]),
        .testTarget(name: "MediaTests", dependencies: ["Media", "Wire", "DesktopCapture", "CRetinaPhoto"]),
        .target(name: "CKCP", exclude: ["LICENSE"]),
        .target(name: "Transport", dependencies: ["CKCP", "Wire"]),
        .executableTarget(name: "Bench", dependencies: ["Transport", "Wire"]),
        .testTarget(name: "TransportTests", dependencies: ["Transport", "Wire"]),
        .target(name: "Ports", dependencies: ["Wire"]),
        .executableTarget(name: "WireCheck", dependencies: ["Wire"]),
        .testTarget(name: "WireTests", dependencies: ["Wire"], resources: [.copy("Fixtures")])
    ]
)
