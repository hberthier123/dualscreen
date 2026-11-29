import CryptoKit
import Foundation
import Security

public enum LinkError: Error {
    case identity, invalidGreeting, invalidSignature, invalidPacket, replay, capacity, closed
}
public enum Role: UInt8 {
    case computer = 1
    case display = 2
}

public struct MachineIdentity {
    let key: Curve25519.Signing.PrivateKey
    public var publicKey: Data { key.publicKey.rawRepresentation }
    public init() { key = Curve25519.Signing.PrivateKey() }
    public init(seed: Data) throws { key = try .init(rawRepresentation: seed) }

    /// Local development builds are ad hoc signed, and every rebuild asks for Keychain access again.
    /// With `defaults write <bundle> identity.file -bool YES` the identity is copied once from the Keychain into a
    /// 0600 file in Application Support and read from there afterwards.
    public static var developmentFile: URL? {
        guard UserDefaults.standard.bool(forKey: "identity.file") else { return nil }
        guard let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first else { return nil }
        let dir = support.appendingPathComponent("DualScreen", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true,
                                                 attributes: [.posixPermissions: 0o700])
        return dir
    }
    static func writePrivate(_ data: Data, to url: URL) throws {
        try data.write(to: url, options: .atomic)
        try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: url.path)
    }
    public static func loadPreferringFile() throws -> MachineIdentity {
        guard let dir = developmentFile else { return try load() }
        let url = dir.appendingPathComponent("identity.key")
        if let seed = try? Data(contentsOf: url), seed.count == 32 { return try .init(seed: seed) }
        let identity = try load()
        try writePrivate(identity.key.rawRepresentation, to: url)
        return identity
    }

    public static func load() throws -> MachineIdentity {
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: "net.dualscreen.identity.v1",
            kSecAttrAccount as String: "signing",
        ]
        var read = query
        read[kSecReturnData as String] = true
        var result: CFTypeRef?
        let status = SecItemCopyMatching(read as CFDictionary, &result)
        if status == errSecSuccess, let data = result as? Data { return try .init(seed: data) }
        guard status == errSecItemNotFound else { throw LinkError.identity }
        let identity = MachineIdentity()
        var item = query
        item[kSecValueData as String] = identity.key.rawRepresentation
        item[kSecAttrAccessible as String] = kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly
        let added = SecItemAdd(item as CFDictionary, nil)
        if added == errSecDuplicateItem { return try load() }
        guard added == errSecSuccess else { throw LinkError.identity }
        return identity
    }
}

/// Both commitments are fixed before either side discloses its ephemeral public key.
/// Compare the resulting short authentication string on the two physical endpoints.
struct Handshake {
    let role: Role
    let identity: MachineIdentity
    let ephemeral = Curve25519.KeyAgreement.PrivateKey()
    private let challenge = Data((0..<32).map { _ in UInt8.random(in: 0...255) })
    private var domain: Data { Data("DualScreen/1/pair".utf8) }
    var hello: Data { Data([role.rawValue]) + identity.publicKey + ephemeral.publicKey.rawRepresentation + challenge }
    var commitment: Data { Data(SHA256.hash(data: domain + hello)) }

    func accept(_ peer: Data, commitment: Data) throws -> (PacketProtection, String, Data, Data) {
        let expectedRole: Role = role == .computer ? .display : .computer
        guard peer.count == 97, peer.first == expectedRole.rawValue,
            Data(SHA256.hash(data: domain + peer)) == commitment
        else { throw LinkError.invalidGreeting }
        let remoteID = peer.subdata(in: 1..<33)
        let remoteEphemeral = try Curve25519.KeyAgreement.PublicKey(rawRepresentation: peer.subdata(in: 33..<65))
        let transcript = domain + (role == .computer ? hello + peer : peer + hello)
        let hash = Data(SHA256.hash(data: transcript))
        let secret = try ephemeral.sharedSecretFromKeyAgreement(with: remoteEphemeral)
        func key(_ purpose: String) -> SymmetricKey {
            secret.hkdfDerivedSymmetricKey(
                using: SHA256.self, salt: hash, sharedInfo: Data(purpose.utf8), outputByteCount: 32)
        }
        let sas = key("compare").withUnsafeBytes { UInt32(bigEndian: $0.loadUnaligned(as: UInt32.self)) } % 100_000_000
        let c = key("computer-send")
        let d = key("display-send")
        return (
            PacketProtection(send: role == .computer ? c : d, receive: role == .computer ? d : c),
            String(format: "%08u", sas), remoteID, hash
        )
    }

    func sign(_ transcript: Data) throws -> Data { try identity.key.signature(for: transcript) }
    func verify(_ signature: Data, peer: Data, transcript: Data) throws {
        let key = try Curve25519.Signing.PublicKey(rawRepresentation: peer)
        guard key.isValidSignature(signature, for: transcript) else { throw LinkError.invalidSignature }
    }
}

/// Operations are confined to the connection's serial queue. Sequence numbers also
/// derive an epoch key every 2^16 packets. Authentication precedes replay-window changes.
final class PacketProtection {
    let sendRoot: SymmetricKey
    let receiveRoot: SymmetricKey
    private var sendCache: (UInt64, SymmetricKey)?
    private var receiveCache: (UInt64, SymmetricKey)?
    private var counter: UInt64 = 0
    private var highest: UInt64?
    private var seen = [UInt64?](repeating: nil, count: 1024)

    init(send: SymmetricKey, receive: SymmetricKey) {
        sendRoot = send
        receiveRoot = receive
    }
    private static func key(_ root: SymmetricKey, counter: UInt64, cache: inout (UInt64, SymmetricKey)?) -> SymmetricKey
    {
        let epoch = counter >> 16
        if let (cached, key) = cache, cached == epoch { return key }
        let info = withUnsafeBytes(of: epoch.bigEndian) { Data($0) }
        let value: SymmetricKey
        if #available(macOS 11.0, *) {
            value = HKDF<SHA256>.deriveKey(inputKeyMaterial: root, info: info, outputByteCount: 32)
        } else {
            value = catalinaEpochKey(root, info: info)
        }
        cache = (epoch, value)
        return value
    }

    /// RFC 5869 with empty salt, SHA-256 and exactly one 32-byte output block.
    static func catalinaEpochKey(_ key: SymmetricKey, info: Data) -> SymmetricKey {
        let prk = key.withUnsafeBytes {
            HMAC<SHA256>.authenticationCode(for: Data($0), using: SymmetricKey(data: Data(count: 32)))
        }
        let block = HMAC<SHA256>.authenticationCode(for: info + Data([1]), using: SymmetricKey(data: Data(prk)))
        return SymmetricKey(data: Data(block))
    }

    func seal(_ data: Data) throws -> Data {
        try seal(outerPrefix: nil, innerType: nil, body: data)
    }

    func sealPacket(outerType: UInt8, innerType: UInt8, body: Data) throws -> Data {
        try seal(outerPrefix: outerType, innerType: innerType, body: body)
    }

    private func seal(outerPrefix: UInt8?, innerType: UInt8?, body: Data) throws -> Data {
        guard counter < UInt64.max else { throw LinkError.closed }
        let seq = counter
        counter += 1
        var seqBE = seq.bigEndian
        var nonceBytes = [UInt8](repeating: 0, count: 12)
        withUnsafeBytes(of: &seqBE) { src in
            for i in 0..<8 { nonceBytes[4 + i] = src[i] }
        }
        let nonce = try ChaChaPoly.Nonce(data: nonceBytes)
        let key = Self.key(sendRoot, counter: seq, cache: &sendCache)
        let box: ChaChaPoly.SealedBox
        if let innerType {
            var plain = Data(capacity: 1 + body.count)
            plain.append(innerType)
            plain.append(body)
            box = try withUnsafeBytes(of: &seqBE) { hdr in
                try ChaChaPoly.seal(plain, using: key, nonce: nonce, authenticating: hdr)
            }
        } else {
            box = try withUnsafeBytes(of: &seqBE) { hdr in
                try ChaChaPoly.seal(body, using: key, nonce: nonce, authenticating: hdr)
            }
        }
        var out = Data(capacity: (outerPrefix == nil ? 0 : 1) + 8 + box.ciphertext.count + 16)
        if let outerPrefix { out.append(outerPrefix) }
        withUnsafeBytes(of: &seqBE) { out.append(contentsOf: $0) }
        out.append(box.ciphertext)
        out.append(box.tag)
        return out
    }

    func open(_ packet: Data) throws -> Data {
        guard packet.count >= 24, packet.count <= 1500 else { throw LinkError.invalidPacket }
        let header = packet.prefix(8)
        let seq = header.withUnsafeBytes { UInt64(bigEndian: $0.loadUnaligned(as: UInt64.self)) }
        if let highest, highest >= seq, highest - seq >= 1024 || highest >> 16 > seq >> 16 { throw LinkError.replay }
        let slot = Int(seq % 1024)
        guard seen[slot] != seq else { throw LinkError.replay }
        let box = try ChaChaPoly.SealedBox(
            nonce: .init(data: Data(count: 4) + header),
            ciphertext: packet.dropFirst(8).dropLast(16), tag: packet.suffix(16))
        let clear = try ChaChaPoly.open(
            box, using: Self.key(receiveRoot, counter: seq, cache: &receiveCache), authenticating: header)
        highest = max(highest ?? 0, seq)
        seen[slot] = seq
        return clear
    }
}
