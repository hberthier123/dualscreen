#if os(macOS)
    import Foundation
    import Sparkle
    import SwiftUI

    @MainActor final class Updates: NSObject, SPUUpdaterDelegate {
        static let shared = Updates()
        private(set) var controller: SPUStandardUpdaterController?
        override init() {
            super.init()
            guard let text = Bundle.main.object(forInfoDictionaryKey: "SUFeedURL") as? String,
                URL(string: text)?.scheme == "https",
                let key = Bundle.main.object(forInfoDictionaryKey: "SUPublicEDKey") as? String,
                Data(base64Encoded: key)?.count == 32
            else { return }
            controller = SPUStandardUpdaterController(
                startingUpdater: true, updaterDelegate: self, userDriverDelegate: nil)
        }
        nonisolated func allowedChannels(for updater: SPUUpdater) -> Set<String> {
            UserDefaults.standard.bool(forKey: "betaUpdates") ? ["beta"] : []
        }
        func check() { controller?.checkForUpdates(nil) }
    }
#endif
