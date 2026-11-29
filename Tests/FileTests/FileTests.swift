import SharedFiles
import Wire
import XCTest

final class FileTests: XCTestCase {
    func testAbandonedUploadCleanupPreservesLiveAndUnmarkedFiles() throws {
        let fm = FileManager.default
        let dir = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: dir) }
        let active = ".dualscreen-incoming-" + UUID().uuidString
        let local = ".dualscreen-incoming-local"
        try Data([7]).write(to: dir.appendingPathComponent(local))
        func operation(_ op: FileOperation, _ path: String) -> Message {
            .filesRequest(
                request: 1, operation: op.rawValue, path: path, destination: "", offset: 0, length: 0, content: Data())
        }
        let inspector = try FileRoot(url: dir, writable: true)
        do {
            let owner = try FileRoot(url: dir, writable: true)
            _ = try owner.perform(operation(.create, active))
            try withExtendedLifetime(owner) { _ = try inspector.perform(operation(.list, "")) }
            XCTAssertTrue(fm.fileExists(atPath: dir.appendingPathComponent(active).path))
        }
        _ = try inspector.perform(operation(.list, ""))
        XCTAssertFalse(fm.fileExists(atPath: dir.appendingPathComponent(active).path))
        XCTAssertEqual(try Data(contentsOf: dir.appendingPathComponent(local)), Data([7]))
    }
    func testTicketRejectsNonBooleanPermission() {
        let ticket = FileTicket(writable: true)
        XCTAssertNil(
            FileTicket(
                offer: .filesHandshake(
                    version: 1, challenge: Data(ticket.service.utf8), proof: Data([2]) + ticket.secret)))
    }
    func testSelectedRootAndReadOnly() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try Data([1, 2, 3]).write(to: dir.appendingPathComponent("a"))
        try FileManager.default.createSymbolicLink(
            at: dir.appendingPathComponent("link"), withDestinationURL: dir.deletingLastPathComponent())
        let root = try FileRoot(url: dir, writable: false)
        func run(_ op: FileOperation, _ path: String) throws -> Data {
            try root.perform(
                .filesRequest(
                    request: 0, operation: op.rawValue, path: path, destination: "", offset: 1, length: 2,
                    content: Data()))
        }
        XCTAssertEqual(try run(.read, "a"), Data([2, 3]))
        XCTAssertThrowsError(try run(.read, "../a"))
        XCTAssertThrowsError(try run(.list, "link"))
        XCTAssertThrowsError(try run(.remove, "a"))
        XCTAssertEqual(try JSONDecoder().decode([SharedItem].self, from: run(.list, "")).map(\.name), ["a"])
    }
    func testLargeLoopbackTransferWhenRequested() async throws {
        guard ProcessInfo.processInfo.environment["DUALSCREEN_GIGABYTE"] == "1" else {
            throw XCTSkip("Set DUALSCREEN_GIGABYTE=1 to run the 1 GB benchmark")
        }
        let fm = FileManager.default
        let dir = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: dir) }
        let src = dir.appendingPathComponent("source")
        let dst = dir.appendingPathComponent("copy")
        XCTAssertTrue(fm.createFile(atPath: src.path, contents: nil))
        let file = try FileHandle(forWritingTo: src)
        let block = Data((0..<1_000_000).map { UInt8(truncatingIfNeeded: $0) })
        for _ in 0..<1000 { try file.write(contentsOf: block) }
        try file.close()
        let up = expectation(description: "server")
        let server = try FileServer(root: dir, writable: true) { _ in up.fulfill() }
        defer { server.stop() }
        await fulfillment(of: [up], timeout: 5)
        let start = ProcessInfo.processInfo.systemUptime
        try await FileClient(server.ticket).fetch("source", to: dst)
        let elapsed = ProcessInfo.processInfo.systemUptime - start
        XCTAssertTrue(fm.contentsEqual(atPath: src.path, andPath: dst.path))
        print(
            String(
                format: "1,000,000,000 verified TCP/TLS bytes, %.2f MB/s, %.3f seconds (loopback)", 1000 / elapsed,
                elapsed))
        let uploadStart = ProcessInfo.processInfo.systemUptime
        let result = try await FileClient(server.ticket).upload(dst, to: "uploaded")
        let uploadTime = ProcessInfo.processInfo.systemUptime - uploadStart
        XCTAssertEqual(result.size, 1_000_000_000)
        XCTAssertTrue(fm.contentsEqual(atPath: src.path, andPath: dir.appendingPathComponent("uploaded").path))
        print(
            String(
                format: "1,000,000,000 verified upload bytes, %.2f MB/s, %.3f seconds (loopback)", 1000 / uploadTime,
                uploadTime))
    }
    func testAtomicReplacementKeepsFinderIdentityAndRejectsStaleVersion() async throws {
        let fm = FileManager.default
        let dir = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: dir) }
        let input = dir.appendingPathComponent("input")
        let bytes = Data([1, 2, 3])
        try bytes.write(to: input)
        let ready = expectation(description: "ready")
        let server = try FileServer(root: dir, writable: true) { _ in ready.fulfill() }
        defer { server.stop() }
        await fulfillment(of: [ready], timeout: 5)
        let client = FileClient(server.ticket)
        let original = try await client.upload(nil, to: "document")
        let updated = try await client.upload(input, to: "document", replacing: original)
        XCTAssertEqual(updated.stableID, original.stableID)
        try fm.copyItem(at: dir.appendingPathComponent("document"), to: dir.appendingPathComponent("duplicate"))
        let duplicate = try await client.info("duplicate")
        XCTAssertNotEqual(updated.stableID, duplicate.stableID)
        do {
            _ = try await client.upload(nil, to: "document", replacing: original)
            XCTFail("stale update accepted")
        } catch FileFailure.duplicate {}
        XCTAssertEqual(try Data(contentsOf: dir.appendingPathComponent("document")), bytes)
        XCTAssertFalse(try fm.contentsOfDirectory(atPath: dir.path).contains { $0.hasPrefix(".dualscreen-incoming-") })
    }
    func testEncryptedTCPFileTransfer() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let original = Data(repeating: 91, count: 1024 * 1024 + 7)
        try original.write(to: dir.appendingPathComponent("original"))
        let ready = expectation(description: "listener ready")
        let server = try FileServer(root: dir, writable: false) { _ in ready.fulfill() }
        defer { server.stop() }
        await fulfillment(of: [ready], timeout: 5)
        let client = FileClient(server.ticket)
        let target = dir.appendingPathComponent("copy")
        try await client.fetch("original", to: target)
        XCTAssertEqual(try Data(contentsOf: target), original)
    }
}
