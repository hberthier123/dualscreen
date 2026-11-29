import CryptoKit
import Foundation
import Security
import Wire

/// Bind a commitment to an unpredictable per-link challenge before disclosing
/// either ephemeral key. Once accepted, the commitment is immutable.
struct CommitmentGate {
    let challenge = SymmetricKey(size: .bits256).withUnsafeBytes { Data($0) }
    private(set) var commitment: Data?
    mutating func accept(_ message: Message) -> Bool {
        guard commitment == nil, case .joinHandshake(let echo, let proof, let value) = message,
            echo == challenge, proof.isEmpty, value.count == 32
        else { return false }
        commitment = value
        return true
    }
}

/// Per-connection proof of the UDP return address, before a peer receives a pairing slot.
struct ReturnAddressChallenge {
    enum Decision: Equatable { case reject, reply(Data), admit }
    private let token = SymmetricKey(size: .bits256).withUnsafeBytes { Data($0) }
    let deadline: DispatchTime
    private var replies = 0
    init(now: DispatchTime = .now()) { deadline = now + 2 }
    mutating func evaluate(_ packet: Data, now: DispatchTime = .now()) -> Decision {
        guard now < deadline, packet.count <= 128 else { return .reject }
        if replies > 0, packet == Data([6]) + token { return .admit }
        guard replies < 4, packet.first == 4,
              case .joinNonce(let challenge)? = (try? MessageEnvelope(decoding: Data(packet.dropFirst())))?.message,
              challenge.count == 32 else { return .reject }
        replies += 1
        return .reply(Data([5]) + token)
    }
}

final class AdmissionGate {
    private let lock = NSLock()
    private var active: UUID?
    func acquire() -> (() -> Void)? {
        lock.lock()
        defer { lock.unlock() }
        guard active == nil else { return nil }
        let id = UUID()
        active = id
        return { [weak self] in
            guard let self else { return }
            self.lock.lock()
            defer { self.lock.unlock() }
            if self.active == id { self.active = nil }
        }
    }
}

public struct TrustedDevices {
    private static let query: [String: Any] = [
        kSecClass as String: kSecClassGenericPassword,
        kSecAttrService as String: "net.dualscreen.identity.v1", kSecAttrAccount as String: "trusted-peers",
    ]
    public static func load() throws -> Set<String> {
        if let dir = MachineIdentity.developmentFile {
            let url = dir.appendingPathComponent("trusted.json")
            if let data = try? Data(contentsOf: url) { return try JSONDecoder().decode(Set<String>.self, from: data) }
            let values = try loadKeychain()
            try MachineIdentity.writePrivate(try JSONEncoder().encode(values), to: url)
            return values
        }
        return try loadKeychain()
    }
    private static func loadKeychain() throws -> Set<String> {
        var q = query
        q[kSecReturnData as String] = true
        var result: CFTypeRef?
        let status = SecItemCopyMatching(q as CFDictionary, &result)
        if status == errSecItemNotFound { return [] }
        guard status == errSecSuccess, let data = result as? Data else { throw LinkError.identity }
        return try JSONDecoder().decode(Set<String>.self, from: data)
    }
    public static func save(_ values: Set<String>) throws {
        let data = try JSONEncoder().encode(values)
        if let dir = MachineIdentity.developmentFile {
            try MachineIdentity.writePrivate(data, to: dir.appendingPathComponent("trusted.json"))
            return
        }
        let update = [kSecValueData as String: data]
        let status = SecItemUpdate(query as CFDictionary, update as CFDictionary)
        if status == errSecSuccess { return }
        guard status == errSecItemNotFound else { throw LinkError.identity }
        var q = query
        q[kSecValueData as String] = data
        q[kSecAttrAccessible as String] = kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly
        let added = SecItemAdd(q as CFDictionary, nil)
        if added == errSecDuplicateItem, SecItemUpdate(query as CFDictionary, update as CFDictionary) == errSecSuccess {
            return
        }
        guard added == errSecSuccess else { throw LinkError.identity }
    }
}
