#if os(macOS)
    import CRetinaPhoto
    import Foundation
    @testable import Media
    import XCTest

    /// The parts of the encoder that were made cheaper without changing a byte of what it produces: the tile
    /// comparison, the motion search with guesses, and the thread pacing of a pass.
    final class RetinaEncoderWorkTests: XCTestCase {
        private struct Random {
            var state: UInt64
            mutating func next() -> UInt64 {
                state ^= state << 13
                state ^= state >> 7
                state ^= state << 17
                return state
            }
            mutating func below(_ n: Int) -> Int { Int(next() % UInt64(n)) }
        }

        /// `retina_tiles_equal` against the obvious comparison, for every way a caller uses it: all or some
        /// candidates, the other picture shifted left or right, its rows not contiguous, tiles that differ in their
        /// first, a middle or their last byte, and a tile size the vector path does not take.
        func testTilesEqualMatchesAPlainComparison() {
            var random = Random(state: 0x9E37_79B9_7F4A_7C15)
            for (tile, columns, rows) in [(512, 40, 64), (512, 40, 7), (96, 12, 16), (64, 64, 3)] {
                let pitch = tile * columns
                for round in 0..<60 {
                    var a = [UInt8](repeating: 0, count: pitch * rows)
                    for i in a.indices { a[i] = UInt8(truncatingIfNeeded: random.next()) }
                    // The other picture: a's rows shifted by `shift` bytes, each row in its own allocation with a margin.
                    let shift = [0, 0, tile, -tile, 4 * 3, -4 * 5, 2 * tile + 8][round % 7]
                    let margin = 4 * tile
                    var other = [[UInt8]]()
                    for y in 0..<rows {
                        var row = [UInt8](repeating: 0xA5, count: pitch + 2 * margin)
                        for x in 0..<pitch { row[margin + x + shift] = a[y * pitch + x] }
                        other.append(row)
                    }
                    // Columns whose shifted tile lies inside the row.
                    var valid: UInt64 = 0
                    for c in 0..<columns where c * tile + shift >= 0 && c * tile + shift + tile <= pitch { valid |= 1 << UInt64(c) }
                    // Damage some tiles of `a`.
                    var expected = valid
                    for _ in 0..<(round % 5 == 0 ? 0 : 1 + random.below(columns)) {
                        let c = random.below(columns), y = [0, rows / 2, rows - 1][random.below(3)]
                        let x = [0, tile / 2, tile - 1][random.below(3)]
                        a[y * pitch + c * tile + x] ^= UInt8(1 << random.below(8))
                    }
                    for c in 0..<columns where valid & (1 << UInt64(c)) != 0 {
                        var same = true
                        for y in 0..<rows where same {
                            for x in 0..<tile where a[y * pitch + c * tile + x] != other[y][margin + shift + c * tile + x] { same = false; break }
                        }
                        if !same { expected &= ~(UInt64(1) << UInt64(c)) }
                    }
                    let candidates = round % 3 == 0 ? valid : valid & random.next()
                    let result: UInt64 = a.withUnsafeBytes { ap in
                        var pointers = [UnsafeRawPointer?]()
                        func pin(_ y: Int) -> UInt64 {
                            if y == rows {
                                return pointers.withUnsafeBufferPointer {
                                    retina_tiles_equal(ap.baseAddress, pitch, $0.baseAddress, margin + shift, rows, tile, candidates)
                                }
                            }
                            return other[y].withUnsafeBytes { row in
                                pointers.append(row.baseAddress)
                                return pin(y + 1)
                            }
                        }
                        return pin(0)
                    }
                    XCTAssertEqual(result, expected & candidates, "tile \(tile) columns \(columns) rows \(rows) round \(round) shift \(shift)")
                }
            }
            XCTAssertEqual(retina_tiles_equal(nil, 0, nil, 0, 64, 512, 0), 0)
        }

        /// The motion search returns the same offset with any guesses as with none: guesses only bound its work.
        func testMotionSearchIsTheSameWithGuesses() {
            typealias F = RetinaFrame
            var random = Random(state: 0xD1B5_4A32_D192_ED03)
            let total = F.pitch * F.height
            let old = UnsafeMutableRawPointer.allocate(byteCount: total, alignment: 16384)
            let strip = UnsafeMutableRawPointer.allocate(byteCount: F.stripBytes, alignment: 16384)
            defer { old.deallocate(); strip.deallocate() }
            // A page of blocks of colour 24 x 12 pixels, with a little noise: scrolling it is found, and offsets that
            // repeat the pattern tie, which is where the search order matters.
            let words = old.bindMemory(to: UInt32.self, capacity: total / 4)
            for y in 0..<F.height {
                for x in 0..<F.width {
                    let block = UInt32(truncatingIfNeeded: (x / 24) &* 2_654_435_761 ^ (y / 12) &* 40_503) & 0x3FF
                    words[y * F.width + x] = 0xC000_0000 | block << 20 | (block ^ 0x155) << 10 | UInt32(random.below(3))
                }
            }
            let rows = (0..<F.height).map { UnsafeRawPointer(old + $0 * F.pitch) }
            var moved = 0
            for round in 0..<48 {
                let index = 2 + random.below(F.count - 4), top = index * F.rows
                let truth: (x: Int, y: Int) = [(0, 0), (0, 48), (0, -37), (0, 3), (5, 0), (-64, 0), (0, 128), (0, -128)][round % 8]
                // The strip: the old picture `truth` away, with some pixels changed.
                for y in 0..<F.rows {
                    for x in 0..<F.width {
                        let sx = min(F.width - 1, max(0, x + truth.x))
                        strip.storeBytes(of: words[(top + y + truth.y) * F.width + sx], toByteOffset: (y * F.width + x) * 4, as: UInt32.self)
                    }
                }
                for _ in 0..<(round % 3) * 400 {
                    strip.storeBytes(of: UInt32(truncatingIfNeeded: random.next()) | 0xC000_0000,
                                     toByteOffset: random.below(F.stripBytes / 4) * 4, as: UInt32.self)
                }
                let plain = RetinaMotion.estimateOffset(strip, index: index, rows: rows)
                if plain.x != 0 || plain.y != 0 { moved += 1 }
                let guessSets: [[(x: Int, y: Int)]] = [
                    [truth], [(0, 1)], [(0, -1), (1, 0)], [(truth.x, truth.y + 1)], [(0, 128), (0, -128), (128, 0)],
                    [(3, 3)], [(0, 0)], [(0, 500)], [(random.below(257) - 128, 0), (0, random.below(257) - 128), truth],
                ]
                for guesses in guessSets {
                    let guessed = RetinaMotion.estimateOffset(strip, index: index, rows: rows, guesses: guesses)
                    XCTAssertTrue(guessed == plain, "round \(round) truth \(truth) guesses \(guesses): \(guessed) instead of \(plain)")
                }
            }
            XCTAssertGreaterThan(moved, 24)   // the search did find the scrolls it was given
        }

        /// A pass does every item exactly once, whatever the thread plan, and a pass that outlasts its patience is
        /// finished by every thread.
        func testPaceDoesEveryItemOnceAndGetsHelpWhenLate() {
            func spin(_ ms: Double) {
                let end = DispatchTime.now().uptimeNanoseconds + UInt64(ms * 1e6)
                while DispatchTime.now().uptimeNanoseconds < end {}
            }
            for (target, items, limit) in [(2.0, 45, 12), (2.0, 1, 12), (0.0, 45, 12), (0.8, 90, 4), (2.0, 7, 1), (2.0, 300, 16)] {
                let pace = RetinaPace(target: target, patience: target + 1.5)
                // The plan starts at every thread and halves its estimate with each pass that turns out light.
                for _ in 0..<20 {
                    var seen = [Int32](repeating: 0, count: items), workers = Set<Int>()
                    let lock = NSLock()
                    pace.run(items: items, limit: limit) { worker, item in
                        lock.lock()
                        seen[item] += 1
                        workers.insert(worker)
                        lock.unlock()
                    }
                    XCTAssertTrue(seen.allSatisfy { $0 == 1 }, "target \(target) items \(items) limit \(limit)")
                    XCTAssertLessThanOrEqual(workers.count, min(limit, items))
                    XCTAssertLessThanOrEqual(pace.last.planned, pace.last.used)
                    XCTAssertLessThanOrEqual(pace.last.used, min(limit, items))
                    if target == 0 { XCTAssertEqual(pace.last.planned, min(limit, items)) }
                }
                // Items that cost nothing: after those passes one thread is planned.
                if target > 0 { XCTAssertEqual(pace.last.planned, 1) }
            }
            // Work that suddenly takes long: the pass is started on the few threads the light passes called for,
            // and finished on all of them.
            let pace = RetinaPace(target: 2.0, patience: 3.5)
            for _ in 0..<8 { pace.run(items: 20, limit: 8) { _, _ in } }
            XCTAssertEqual(pace.last.planned, 1)
            var done = [Int32](repeating: 0, count: 20)
            let lock = NSLock()
            pace.run(items: 20, limit: 8) { _, item in
                spin(1.0)
                lock.lock()
                done[item] += 1
                lock.unlock()
            }
            XCTAssertTrue(done.allSatisfy { $0 == 1 })
            XCTAssertEqual(pace.last.planned, 1)
            XCTAssertEqual(pace.last.used, 8)
            // The next pass of the same work is planned for it from the start.
            pace.run(items: 20, limit: 8) { _, _ in spin(1.0) }
            XCTAssertEqual(pace.last.planned, 8)
            XCTAssertEqual(pace.last.used, 8)
            pace.run(items: 0, limit: 8) { _, _ in XCTFail("No items, no work") }
        }
    }
#endif
