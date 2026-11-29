#if os(macOS)
    import AppKit
    @testable import DesktopCapture
    @testable import Media
    import QuartzCore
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
            let clockLayer = try XCTUnwrap(clock.contentView?.layer?.sublayers?.first)
            let refresh = try XCTUnwrap(clockLayer.animation(forKey: "refresh") as? CABasicAnimation)
            XCTAssertFalse(refresh.isRemovedOnCompletion)
            if #available(macOS 12.0, *) {
                XCTAssertEqual(refresh.preferredFrameRateRange, CAFrameRateRange(minimum: 60, maximum: 60, preferred: 60))
            }

            // The damage tick runs only for a while after a changed frame, and never changes its alpha.
            XCTAssertFalse(clock.isDamaging)
            clock.noteActivity()
            XCTAssertTrue(clock.isDamaging)
            let damageLayer = try XCTUnwrap(clock.contentView?.layer?.sublayers?.last)
            var colours = Set<[CGFloat]>()
            let sampling = ContinuousClock.now + .milliseconds(300)
            while ContinuousClock.now < sampling {
                if let c = damageLayer.backgroundColor?.components { colours.insert(c) }
                try await Task.sleep(for: .milliseconds(4))
            }
            XCTAssertEqual(colours.count, 2)
            XCTAssertEqual(Set(colours.compactMap(\.last)).count, 1)
            // A changed frame on its own (a caret, a clock) buys the probe time only: it is over by now.
            XCTAssertFalse(clock.isDamaging)
            // Two changed frames close together are something moving: the tick stays for `activeSeconds`.
            let moving = CACurrentMediaTime()
            clock.noteActivity(at: moving)
            clock.noteActivity(at: moving + 0.05)
            XCTAssertTrue(clock.isDamaging)
            try await Task.sleep(for: .milliseconds(Int(VirtualDisplayClock.probeSeconds * 1000) + 150))
            XCTAssertTrue(clock.isDamaging)
            try await expectPlacement(within: VirtualDisplayClock.activeSeconds + 1) { !clock.isDamaging }
            // Far apart, they are two lone changes again.
            clock.noteActivity(at: CACurrentMediaTime())
            XCTAssertTrue(clock.isDamaging)
            try await expectPlacement(within: VirtualDisplayClock.probeSeconds + 0.1) { !clock.isDamaging }

            clock.setFrameOrigin(first.origin)
            NotificationCenter.default.post(name: NSWindow.didMoveNotification, object: clock)
            try await expectPlacement { clock.frame == clockFrame(in: second) }

            publish(nil)
            try await expectPlacement { !clock.isVisible }
            publish(first)
            try await expectPlacement { clock.isVisible && clock.frame == clockFrame(in: first) }

            publish(second)
            clock.noteActivity()
            clock.close()
            XCTAssertFalse(clock.isDamaging)
            let lookupsAtClose = lookups
            publish(first)
            try await Task.sleep(for: .milliseconds(50))
            XCTAssertFalse(clock.isVisible)
            XCTAssertEqual(lookups, lookupsAtClose)
        }

        /// With the virtual display the Mac's only display (lid closed) WindowServer composites it at its own rate:
        /// no damage tick, unless `display.damageClock YES` asks for one. In company the tick is back.
        @MainActor
        func testTheDamageTickStaysOffWhileTheDisplayIsTheOnlyOne() async throws {
            _ = NSApplication.shared
            guard let rightEdge = NSScreen.screens.map({ $0.frame.maxX }).max() else {
                throw XCTSkip("Window placement requires a WindowServer session")
            }
            let screen = NSRect(x: rightEdge + 4096, y: -832, width: 2560, height: 1440)
            var alone = true
            let clock = VirtualDisplayClock(targetDisplayFrame: { screen }, onlyDisplay: { alone })
            defer { clock.close() }
            func layoutChanged() {
                NotificationCenter.default.post(name: NSApplication.didChangeScreenParametersNotification, object: NSApp)
            }
            XCTAssertTrue(clock.isVisible)
            XCTAssertTrue(clock.isAlone)
            clock.noteActivity()
            XCTAssertFalse(clock.isDamaging)
            let moving = CACurrentMediaTime()
            clock.noteActivity(at: moving)
            clock.noteActivity(at: moving + 0.05)
            XCTAssertFalse(clock.isDamaging)

            // `display.damageClock YES`: the tick of 0.7.25 and before. It ends with the first changed frame that
            // comes without the setting.
            clock.noteActivity(at: CACurrentMediaTime(), evenAlone: true)
            XCTAssertTrue(clock.isDamaging)
            clock.noteActivity(at: CACurrentMediaTime())
            try await expectPlacement(within: 0.2) { !clock.isDamaging }

            // The lid opens: the next layout change is read, and a changed frame starts the tick as before.
            alone = false
            layoutChanged()
            try await expectPlacement { !clock.isAlone }
            let together = CACurrentMediaTime()
            clock.noteActivity(at: together)
            clock.noteActivity(at: together + 0.05)
            XCTAssertTrue(clock.isDamaging)
            // And closes again while it runs.
            alone = true
            layoutChanged()
            try await expectPlacement(within: 0.3) { clock.isAlone && !clock.isDamaging }
        }

        /// A captured frame whose dirty rectangles all lie in the clock's point is a damage tick: the picture
        /// already sent. Anything else in the list makes it a frame to compare.
        func testADamageTickIsKnownByItsRectangles() {
            let tick = VirtualDisplayClock.pixelRect
            XCTAssertEqual(tick, CGRect(x: 4, y: 22, width: 2, height: 2))
            XCTAssertTrue(DesktopStream.isClockTick([tick]))
            XCTAssertTrue(DesktopStream.isClockTick([.null, tick, CGRect(x: 5, y: 22, width: 1, height: 2), .zero]))
            XCTAssertFalse(DesktopStream.isClockTick([]))
            XCTAssertFalse(DesktopStream.isClockTick([.null, .zero]))
            XCTAssertFalse(DesktopStream.isClockTick([tick, CGRect(x: 0, y: 0, width: 5120, height: 48)]))
            XCTAssertFalse(DesktopStream.isClockTick([tick.insetBy(dx: -1, dy: 0)]))
            XCTAssertFalse(DesktopStream.isClockTick([tick.offsetBy(dx: 0, dy: 2)]))
            XCTAssertFalse(DesktopStream.isClockTick([CGRect(x: 2600, y: 1400, width: 2, height: 2)]))

            // The strips of the rectangles, four pixels more above and below.
            XCTAssertEqual(DesktopStream.dirtyStripMask(of: [tick]), 1)
            XCTAssertEqual(DesktopStream.dirtyStripMask(of: [CGRect(x: 100, y: 62, width: 10, height: 4)]), 0b11)
            XCTAssertEqual(DesktopStream.dirtyStripMask(of: [CGRect(x: 0, y: 68, width: 10, height: 50)]), 0b10)
            XCTAssertEqual(DesktopStream.dirtyStripMask(of: [tick, CGRect(x: 0, y: 2870, width: 10, height: 10)]), 1 | 1 << 44)
            XCTAssertNil(DesktopStream.dirtyStripMask(of: [.null, .zero]))
            XCTAssertEqual(DesktopStream.dirtyStripMask(of: [CGRect(x: 0, y: 0, width: 5120, height: 2880)]), RetinaFrame.fullMask)
        }

        @MainActor
        private func expectPlacement(
            within seconds: Double = 1, _ condition: () -> Bool, file: StaticString = #filePath, line: UInt = #line
        ) async throws {
            let deadline = ContinuousClock.now + .seconds(seconds)
            while !condition() && ContinuousClock.now < deadline {
                try await Task.sleep(for: .milliseconds(5))
            }
            XCTAssertTrue(condition(), file: file, line: line)
        }
    }
#endif
