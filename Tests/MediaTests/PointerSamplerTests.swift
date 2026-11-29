#if os(macOS)
    import CoreGraphics
    @testable import DesktopCapture
    import XCTest

    final class PointerSamplerTests: XCTestCase {
        /// A display of 2560 x 1440 points at (3000, 0) on the desktop, shown on a canvas of the same shape.
        private func sampler() -> PointerSampler {
            let s = PointerSampler(displayID: CGMainDisplayID(), canvas: CGSize(width: 5120, height: 2880))
            s.setBounds(CGRect(x: 3000, y: 0, width: 2560, height: 1440))
            return s
        }

        func testAPointerThatMovesIsSentAndOneThatRestsOnlyAsAKeepalive() throws {
            let s = sampler()
            let first = try XCTUnwrap(s.sample(desktop: CGPoint(x: 3000, y: 0), now: 10))
            XCTAssertEqual(first.x, 0, accuracy: 1e-9)
            XCTAssertEqual(first.y, 0, accuracy: 1e-9)
            XCTAssertTrue(first.visible)
            XCTAssertTrue(first.moved)
            // At rest: nothing until the keepalive is due, and the keepalive is not a movement.
            XCTAssertNil(s.sample(desktop: CGPoint(x: 3000, y: 0), now: 10.004))
            XCTAssertNil(s.sample(desktop: CGPoint(x: 3000, y: 0), now: 10 + PointerSampler.keepalive - 0.001))
            let kept = try XCTUnwrap(s.sample(desktop: CGPoint(x: 3000, y: 0), now: 10 + PointerSampler.keepalive))
            XCTAssertFalse(kept.moved)
            XCTAssertTrue(kept.visible)
            // A movement of a fraction of a point is a movement; the far corner is (1, 1).
            let moved = try XCTUnwrap(s.sample(desktop: CGPoint(x: 3000.25, y: 0), now: 10.3))
            XCTAssertTrue(moved.moved)
            XCTAssertGreaterThan(moved.x, 0)
            let corner = try XCTUnwrap(s.sample(desktop: CGPoint(x: 3000 + 2559, y: 1439), now: 10.31))
            XCTAssertEqual(corner.x, 1, accuracy: 1e-9)
            XCTAssertEqual(corner.y, 1, accuracy: 1e-9)
        }

        func testOffTheDisplayOnlyLeavingAndTheKeepaliveAreSent() throws {
            let s = sampler()
            _ = s.sample(desktop: CGPoint(x: 3100, y: 100), now: 20)
            // Leaving is sent once, as a movement, and hidden.
            let left = try XCTUnwrap(s.sample(desktop: CGPoint(x: 2990, y: 100), now: 20.01))
            XCTAssertFalse(left.visible)
            XCTAssertTrue(left.moved)
            // Moving about on another display: nothing for the viewer to draw, so nothing is sent and the link's
            // timer may slow down.
            XCTAssertNil(s.sample(desktop: CGPoint(x: 1500, y: 300), now: 20.02))
            XCTAssertNil(s.sample(desktop: CGPoint(x: 800, y: 700), now: 20.1))
            let kept = try XCTUnwrap(s.sample(desktop: CGPoint(x: 700, y: 700), now: 20.01 + PointerSampler.keepalive))
            XCTAssertFalse(kept.visible)
            XCTAssertFalse(kept.moved)
            // Coming back is a movement.
            let back = try XCTUnwrap(s.sample(desktop: CGPoint(x: 3200, y: 700), now: 20.5))
            XCTAssertTrue(back.visible)
            XCTAssertTrue(back.moved)
        }

        func testADisplayThatMovesOnTheDesktopMovesThePointerOnIt() throws {
            let s = sampler()
            _ = s.sample(desktop: CGPoint(x: 3100, y: 100), now: 30)
            XCTAssertNil(s.sample(desktop: CGPoint(x: 3100, y: 100), now: 30.01))
            s.setBounds(CGRect(x: 2000, y: 0, width: 2560, height: 1440))
            let moved = try XCTUnwrap(s.sample(desktop: CGPoint(x: 3100, y: 100), now: 30.02))
            XCTAssertTrue(moved.moved)
            XCTAssertEqual(moved.x, 1100.0 / 2559, accuracy: 1e-9)
        }

        func testTheLivePointerCanBeRead() {
            // The real reading, from a queue with no run loop as the link does it: a position, then silence while
            // nothing moves (or a movement, if somebody is using the mouse during the test).
            let s = PointerSampler(displayID: CGMainDisplayID(), canvas: CGSize(width: 5120, height: 2880))
            let done = expectation(description: "sampled")
            DispatchQueue(label: "pointer.test", qos: .userInteractive).async {
                XCTAssertNotNil(s.sample())
                for _ in 0..<100 { _ = s.sample() }
                done.fulfill()
            }
            wait(for: [done], timeout: 5)
        }
    }
#endif

#if os(macOS)
    import AppKit

    final class CursorShapeWatcherTests: XCTestCase {
        @MainActor
        private func polls(slowsAtRest: Bool, seconds: Double, wakeAt: Double? = nil) -> Int {
            _ = NSApplication.shared
            let watcher = CursorShapeWatcher { _, _, _ in }
            watcher.slowsAtRest = slowsAtRest
            watcher.readPointer = { CGPoint(x: 100, y: 100) }   // a pointer at rest, whatever the real one does
            watcher.readSeed = { 7 }
            watcher.start()
            if let wakeAt {
                RunLoop.main.run(until: Date(timeIntervalSinceNow: wakeAt))
                let before = watcher.polls
                watcher.wake()
                RunLoop.main.run(until: Date(timeIntervalSinceNow: seconds - wakeAt))
                watcher.stop()
                return watcher.polls - before
            }
            RunLoop.main.run(until: Date(timeIntervalSinceNow: seconds))
            watcher.stop()
            return watcher.polls
        }

        @MainActor
        func testTheShapeIsWatchedAtTenHertzOnceThePointerRests() {
            // 60 Hz for the first second (a start counts as activity), then 10 Hz: about 60 + 15 in 2.5 s.
            let resting = polls(slowsAtRest: true, seconds: 2.5)
            XCTAssertGreaterThan(resting, 55)
            XCTAssertLessThan(resting, 95)
            // Without the option (the event tap path): 60 Hz throughout, about 150.
            let always = polls(slowsAtRest: false, seconds: 2.5)
            XCTAssertGreaterThan(always, 125)
        }

        @MainActor
        func testAMovementAfterARestBringsSixtyHertzBack() {
            // At rest from 1 s; woken at 2 s: the poll of the wake itself and about 60 Hz for the half second after.
            let afterWake = polls(slowsAtRest: true, seconds: 2.5, wakeAt: 2)
            XCTAssertGreaterThan(afterWake, 22)
            XCTAssertLessThan(afterWake, 40)
        }
    }
#endif
