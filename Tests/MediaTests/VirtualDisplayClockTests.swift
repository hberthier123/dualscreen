#if os(macOS)
    import AppKit
    @testable import DesktopCapture
    import XCTest

    final class VirtualDisplayClockTests: XCTestCase {
        @MainActor
        func testClockFollowsItsDisplayAcrossLayoutChanges() async throws {
            _ = NSApplication.shared
            guard let rightEdge = NSScreen.screens.map({ $0.frame.maxX }).max() else {
                throw XCTSkip("Window placement requires a WindowServer session")
            }
            // Keep every test position outside the visible desktop.
            let first = NSRect(x: rightEdge + 4096, y: -832, width: 2560, height: 1440)
            let second = first.offsetBy(dx: 1120, dy: 832)
            var target: NSRect?
            var lookups = 0
            let clock = VirtualDisplayClock {
                lookups += 1
                return target
            }
            XCTAssertFalse(clock.isVisible)

            func publish(_ frame: NSRect?) {
                target = frame
                NotificationCenter.default.post(name: NSApplication.didChangeScreenParametersNotification, object: NSApp)
            }
            func clockFrame(in screen: NSRect) -> NSRect {
                NSRect(x: screen.minX + 2, y: screen.maxY - 12, width: 1, height: 1)
            }

            publish(first)
            try await expectPlacement { clock.isVisible && clock.frame == clockFrame(in: first) }
            let number = clock.windowNumber
            publish(second)
            try await expectPlacement { clock.frame == clockFrame(in: second) }
            XCTAssertEqual(clock.windowNumber, number)
            XCTAssertFalse(clock.isOpaque)
            XCTAssertTrue(clock.ignoresMouseEvents)

            clock.setFrameOrigin(first.origin)
            NotificationCenter.default.post(name: NSWindow.didMoveNotification, object: clock)
            try await expectPlacement { clock.frame == clockFrame(in: second) }

            publish(nil)
            try await expectPlacement { !clock.isVisible }
            publish(first)
            try await expectPlacement { clock.isVisible && clock.frame == clockFrame(in: first) }

            publish(second)
            clock.close()
            let lookupsAtClose = lookups
            publish(first)
            try await Task.sleep(for: .milliseconds(50))
            XCTAssertFalse(clock.isVisible)
            XCTAssertEqual(lookups, lookupsAtClose)
        }

        @MainActor
        private func expectPlacement(_ condition: () -> Bool, file: StaticString = #filePath, line: UInt = #line) async throws {
            let deadline = ContinuousClock.now + .seconds(1)
            while !condition() && ContinuousClock.now < deadline {
                try await Task.sleep(for: .milliseconds(5))
            }
            XCTAssertTrue(condition(), file: file, line: line)
        }
    }
#endif
