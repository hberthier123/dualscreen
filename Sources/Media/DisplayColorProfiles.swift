#if os(macOS)
    import ColorSync
    import CoreGraphics
    import Foundation

    /// Per-user ColorSync assignments for the built-in panel. Call on a serial worker queue:
    /// ColorSync may read profile files or wait for its repository after a display change.
    public enum DisplayColorProfiles {
        public static let factoryID = "default"

        public struct Profile: Equatable, Sendable {
            public let id: String
            public let name: String
        }

        public struct Snapshot: Equatable, Sendable {
            public let displayID: String
            public let displayName: String
            public let profiles: [Profile]
            public let selectedID: String?
        }

        public enum Failure: LocalizedError {
            case display, profile, read, apply

            public var errorDescription: String? {
                switch self {
                case .display: return NSLocalizedString("colorProfile.error.display", value: "The built-in display is unavailable.", comment: "")
                case .profile: return NSLocalizedString("colorProfile.error.profile", value: "This color profile is no longer available.", comment: "")
                case .read: return NSLocalizedString("colorProfile.error.read", value: "Couldn’t read the display’s color profiles.", comment: "")
                case .apply: return NSLocalizedString("colorProfile.error.apply", value: "ColorSync couldn’t apply the selected profile.", comment: "")
                }
            }
        }

        private static func key(_ constant: Unmanaged<CFString>) -> String {
            constant.takeUnretainedValue() as String
        }

        private static func hex(_ bytes: Data) -> String {
            bytes.map { String(format: "%02x", $0) }.joined()
        }

        private static func digest(_ profile: ColorSyncProfile) -> String {
            withUnsafeBytes(of: ColorSyncProfileGetMD5(profile)) { hex(Data($0)) }
        }

        private struct Entry {
            let id: String
            let name: String
            let url: URL

            init?(info: [String: Any]) {
                guard info[key(kColorSyncProfileClass)] as? String == key(kColorSyncSigDisplayClass),
                      info[key(kColorSyncProfileColorSpace)] as? String == key(kColorSyncSigRgbData),
                      let url = info[key(kColorSyncProfileURL)] as? URL, url.isFileURL,
                      let id = info[key(kColorSyncProfileMD5Digest)] as? Data, id.count == 16 else { return nil }
                self.id = hex(id)
                self.url = url
                self.name = info[key(kColorSyncProfileDescription)] as? String ?? url.deletingPathExtension().lastPathComponent
            }

            /// A factory or active profile can live outside the installed profile cache.
            init?(file url: URL) {
                guard url.isFileURL, let profile = ColorSyncProfileCreateWithURL(url as CFURL, nil)?.takeRetainedValue(),
                      ColorSyncProfileVerify(profile, nil, nil),
                      let header = ColorSyncProfileCopyHeader(profile)?.takeRetainedValue() as Data?, header.count >= 20
                else { return nil }
                // ColorSync returns the ICC header in host byte order (unlike the file on disk).
                let displayRGB: [UInt32] = [0x6d6e7472, 0x52474220] // 'mntr', 'RGB '
                guard displayRGB.withUnsafeBytes({ header[12..<20].elementsEqual($0) }) else { return nil }
                self.id = digest(profile)
                self.url = url
                self.name = ColorSyncProfileCopyDescriptionString(profile)?.takeRetainedValue() as String? ?? url.deletingPathExtension().lastPathComponent
            }
        }

        private struct Device {
            let uuid: CFUUID
            let id: String
            let name: String
            let factoryURL: URL?
            let customURL: URL?
            let activeID: String?

            init(display: CGDirectDisplayID) throws {
                guard display != kCGNullDirectDisplay, CGDisplayIsOnline(display) != 0, CGDisplayIsBuiltin(display) != 0,
                      let uuid = CGDisplayCreateUUIDFromDisplayID(display)?.takeRetainedValue()
                else { throw Failure.display }
                guard let info = ColorSyncDeviceCopyDeviceInfo(kColorSyncDisplayDeviceClass.takeUnretainedValue(), uuid)?.takeRetainedValue() as? [String: Any],
                      let factory = info[key(kColorSyncFactoryProfiles)] as? [String: Any] else { throw Failure.read }
                // The default-mode key is optional on a device registered with just one mode.
                let modes = factory.filter { $0.value is [String: Any] }
                guard let mode = factory[key(kColorSyncDeviceDefaultProfileID)] as? String ?? (modes.count == 1 ? modes.first?.key : nil),
                      let details = factory[mode] as? [String: Any] else { throw Failure.read }
                self.uuid = uuid
                id = (CFUUIDCreateString(nil, uuid) as String).lowercased()
                name = info[key(kColorSyncDeviceDescription)] as? String ?? "iMac"
                factoryURL = details[key(kColorSyncDeviceProfileURL)] as? URL
                let custom = info[key(kColorSyncCustomProfiles)] as? [String: Any]
                customURL = custom?[mode] as? URL
                activeID = ColorSyncProfileCreateWithDisplayID(display).map { digest($0.takeRetainedValue()) }
            }
        }

        private final class Catalog {
            var entries = [String: Entry]()

            init(device: Device) throws {
                let collect: ColorSyncProfileIterateCallback = { dictionary, context in
                    guard let context, let info = dictionary as? [String: Any], let entry = Entry(info: info) else { return true }
                    let catalog = Unmanaged<Catalog>.fromOpaque(context).takeUnretainedValue()
                    if catalog.entries[entry.id] == nil { catalog.entries[entry.id] = entry }
                    return true
                }
                var error: Unmanaged<CFError>?
                let context = Unmanaged.passUnretained(self).toOpaque()
                if #available(macOS 11, *) {
                    let options = [key(kColorSyncWaitForCacheReply): true] as CFDictionary
                    ColorSyncIterateInstalledProfilesWithOptions(collect, nil, context, options, &error)
                } else {
                    ColorSyncIterateInstalledProfiles(collect, nil, context, &error)
                }
                if let error {
                    _ = error.takeRetainedValue()
                    throw Failure.read
                }
                for url in [device.factoryURL, device.customURL].compactMap({ $0 }) {
                    if let entry = Entry(file: url) { entries[entry.id] = entry }
                }
            }

            func state(_ device: Device) -> Snapshot {
                let names = Dictionary(grouping: entries.values, by: \.name)
                let profiles = entries.values.map { entry in
                    var name = entry.name
                    if let peers = names[name], peers.count > 1 {
                        let file = entry.url.lastPathComponent
                        let unique = peers.allSatisfy { $0.id == entry.id || $0.url.lastPathComponent != file }
                        name += " (" + (unique ? file : String(entry.id.prefix(8))) + ")"
                    }
                    return Profile(id: entry.id, name: name)
                }.sorted { $0.name.localizedStandardCompare($1.name) == .orderedAscending }
                let selected = device.customURL == nil ? factoryID : device.activeID
                return Snapshot(displayID: device.id, displayName: device.name, profiles: profiles, selectedID: selected)
            }
        }

        public static func snapshot(display: CGDirectDisplayID) throws -> Snapshot {
            let device = try Device(display: display)
            return try Catalog(device: device).state(device)
        }

        @discardableResult
        public static func apply(_ profileID: String, display: CGDirectDisplayID, expectedDisplayID: String) throws -> Snapshot {
            let device = try Device(display: display)
            guard device.id == expectedDisplayID else { throw Failure.display }
            let catalog = try Catalog(device: device)
            let value: Any
            if profileID == factoryID {
                value = NSNull()
            } else {
                guard let entry = catalog.entries[profileID], Entry(file: entry.url)?.id == profileID else { throw Failure.profile }
                value = entry.url
            }
            let assignment: [String: Any] = [
                key(kColorSyncDeviceDefaultProfileID): value,
                key(kColorSyncProfileUserScope): kCFPreferencesCurrentUser as String,
                key(kColorSyncProfileHostScope): kCFPreferencesCurrentHost as String
            ]
            guard ColorSyncDeviceSetCustomProfiles(kColorSyncDisplayDeviceClass.takeUnretainedValue(), device.uuid, assignment as CFDictionary) else { throw Failure.apply }

            // ColorSync preferences and the active WindowServer profile may update at different times.
            let factoryDigest = device.factoryURL.flatMap { Entry(file: $0)?.id }
            for attempt in 0..<12 {
                if attempt > 0 { Thread.sleep(forTimeInterval: 0.05) }
                let updated = try Device(display: display)
                guard updated.id == expectedDisplayID else { throw Failure.display }
                let state = catalog.state(updated)
                if state.selectedID == profileID,
                   profileID != factoryID || factoryDigest == nil || updated.activeID == factoryDigest { return state }
            }
            throw Failure.apply
        }
    }
#endif
