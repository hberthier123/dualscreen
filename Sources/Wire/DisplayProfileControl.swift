import Foundation

/// Display-profile messages travel as ordinary control actions, so older peers can ignore them.
public enum DisplayProfileControl {
    private static let prefix = "display.profile.v1."
    public static let request = prefix + "request"

    public struct Profile: Codable, Equatable, Sendable, Identifiable {
        public let id: String
        public let name: String

        public init(id: String, name: String) {
            self.id = id
            self.name = name
        }
    }

    /// Tokens refer only to the list advertised by this viewer for this display.
    public struct Selection: Codable, Equatable, Sendable {
        public let displayID: String
        public let profileID: String?
        public let requestID: UUID

        public init(displayID: String, profileID: String?, requestID: UUID) {
            self.displayID = displayID
            self.profileID = profileID
            self.requestID = requestID
        }

        private var valid: Bool {
            validID(displayID) && (profileID.map(validID) ?? true)
        }

        public var action: String? {
            guard valid else { return nil }
            return DisplayProfileControl.encode(self, key: profileID == nil ? "reset" : "select")
        }

        public init?(action: String) {
            // A missing ID in a malformed selection must never restore the default.
            if let value: Self = decode(action, key: "select"), value.valid, value.profileID != nil {
                self = value
            } else if let value: Self = decode(action, key: "reset"), value.valid, value.profileID == nil {
                self = value
            } else {
                return nil
            }
        }
    }

    public struct State: Codable, Equatable, Sendable {
        public let displayID: String
        public let profiles: [Profile]
        public let currentID: String?
        public let isDefault: Bool
        /// The viewer includes the request ID only in a reply to a selection.
        public let requestID: UUID?
        public let error: String?

        public init(displayID: String, profiles: [Profile], currentID: String?, isDefault: Bool,
                    requestID: UUID? = nil, error: String? = nil) {
            self.displayID = displayID
            self.profiles = profiles
            self.currentID = currentID
            self.isDefault = isDefault
            self.requestID = requestID
            self.error = error
        }

        private var valid: Bool {
            guard validID(displayID) || (displayID.isEmpty && profiles.isEmpty && currentID == nil && error != nil),
                  currentID.map(validID) ?? true,
                  error.map({ !$0.isEmpty && $0.utf8.count <= 2048 }) ?? true else { return false }
            var ids = Set<String>()
            return profiles.allSatisfy { validID($0.id) && !$0.name.isEmpty && ids.insert($0.id).inserted }
        }

        public var action: String? {
            guard valid else { return nil }
            return DisplayProfileControl.encode(self, key: "state")
        }

        public init?(action: String) {
            guard let value: Self = decode(action, key: "state"), value.valid else { return nil }
            self = value
        }
    }

    private static func validID(_ id: String) -> Bool {
        !id.isEmpty && id.utf8.count <= 256
    }

    private static func encode<T: Encodable>(_ value: T, key: String) -> String? {
        let header = prefix + key + " "
        guard let data = try? JSONEncoder().encode(value), header.utf8.count + data.count <= 65_536 else { return nil }
        return header + String(decoding: data, as: UTF8.self)
    }

    private static func decode<T: Decodable>(_ action: String, key: String) -> T? {
        let header = prefix + key + " "
        guard action.hasPrefix(header), action.utf8.count <= 65_536 else { return nil }
        return try? JSONDecoder().decode(T.self, from: Data(action.dropFirst(header.count).utf8))
    }
}
