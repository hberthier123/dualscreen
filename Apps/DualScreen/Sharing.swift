import CryptoKit
import Foundation
import SharedFiles
import SwiftUI
import UniformTypeIdentifiers
import Wire

#if os(macOS)
    import AppKit
    @preconcurrency import FileProvider
#else
    import UIKit
#endif

@MainActor
final class Sharing: ObservableObject {
    @Published var folder: URL?
    @Published var ticket: FileTicket?
    @Published var items = [SharedItem]()
    @Published var directory = ""
    @Published var notice = ""
    var server: FileServer?
    private var pinned = ""
    private var scope = false
    private var listing = UUID()
    func select(_ url: URL, model: SessionModel) {
        if let folder, scope { folder.stopAccessingSecurityScopedResource() }
        folder = url
        scope = url.startAccessingSecurityScopedResource()
        if model.isConnected { offer(model) }
    }
    func offer(_ model: SessionModel) {
        server?.stop()
        server = nil
        guard let folder, let link = model.link else { return }
        do {
            let generation = model.peerGeneration
            server = try FileServer(root: folder, writable: UserDefaults.standard.bool(forKey: "files.write"), failure: { [weak self, weak model] error in
                Task { @MainActor in
                    if model?.peerGeneration == generation { self?.notice = error.localizedDescription }
                }
            }) {
                ticket in link.send(ticket.offer)
            }
        } catch { notice = error.localizedDescription }
    }
    func receive(_ value: Message, model: SessionModel) {
        if let offered = FileTicket(offer: value) {
            ticket = offered
            pinned = SHA256.hash(data: model.activePeer).map { String(format: "%02x", $0) }.joined()
            #if os(macOS)
                do {
                    try ProviderBridge.publish(offered, peer: pinned)
                    let domain = NSFileProviderDomain(
                        identifier: .init(pinned), displayName: model.name.isEmpty ? "DualScreen" : model.name)
                    NSFileProviderManager.add(domain) { [weak self] error in
                        if let error {
                            Task { @MainActor in self?.notice = error.localizedDescription }
                            return
                        }
                        NSFileProviderManager(for: domain)?.signalEnumerator(for: .rootContainer) { error in
                            if let error { Task { @MainActor in self?.notice = error.localizedDescription } }
                        }
                    }
                } catch { notice = error.localizedDescription }
            #endif
            refresh("")
        }
        if case .clipboardData("public.utf8-plain-text", let data) = value, data.count <= 65536,
            UserDefaults.standard.bool(forKey: "clipboard"), let text = String(data: data, encoding: .utf8)
        {
            #if os(macOS)
                NSPasteboard.general.clearContents()
                NSPasteboard.general.setString(text, forType: .string)
            #else
                UIPasteboard.general.string = text
            #endif
        }
    }
    func sendClipboard(_ model: SessionModel) {
        #if os(macOS)
            let text = NSPasteboard.general.string(forType: .string)
        #else
            let text = UIPasteboard.general.string
        #endif
        guard let text else { return }
        guard text.utf8.count <= 65536 else { notice = NSLocalizedString("clipboard.tooLarge", comment: ""); return }
        model.link?.send(.clipboardData(type: "public.utf8-plain-text", content: Data(text.utf8)))
    }
    func refresh(_ path: String) {
        guard let ticket else { return }
        let token = UUID()
        listing = token
        Task {
            do {
                let result = try await FileClient(ticket).list(path)
                guard listing == token else { return }
                items = result
                directory = path
            } catch { if listing == token { notice = error.localizedDescription } }
        }
    }
    func download(_ item: SharedItem) {
        guard let ticket else { return }
        #if os(macOS)
            let panel = NSSavePanel()
            panel.nameFieldStringValue = item.name
            guard panel.runModal() == .OK, let url = panel.url else { return }
        #else
            let url = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent(
                item.name)
        #endif
        Task {
            do {
                try await FileClient(ticket).fetch(item.path, to: url)
                notice = url.lastPathComponent
            } catch { notice = error.localizedDescription }
        }
    }
    func forgetDomains() {
        #if os(macOS)
            NSFileProviderManager.getDomainsWithCompletionHandler { domains, _ in
                for d in domains
                where d.identifier.rawValue.range(of: "^[a-f0-9]{64}$", options: .regularExpression) != nil {
                    try? ProviderBridge.publish(nil, peer: d.identifier.rawValue)
                    NSFileProviderManager.remove(d, mode: .preserveDownloadedUserData) { _, _ in }
                }
            }
        #endif
    }
    func reset() {
        server?.stop()
        server = nil
        ticket = nil
        items = []
        directory = ""
        listing = UUID()
        notice = ""
        if !pinned.isEmpty {
            try? ProviderBridge.publish(nil, peer: pinned)
            pinned = ""
        }
    }
}

struct SharingTools: View {
    @ObservedObject var model: SessionModel
    @ObservedObject var sharing: Sharing
    @AppStorage("files.write") var writable = false
    @AppStorage("clipboard") var clipboard = false
    @State private var choose = false
    var body: some View {
        Form {
            Section("files") {
                Toggle("allow.writes", isOn: $writable).onChange(of: writable) { _, _ in
                    if model.isConnected { sharing.offer(model) }
                }
                Button("choose.folder") { choose = true }
                if let folder = sharing.folder { Text(verbatim: folder.lastPathComponent) }
                if sharing.ticket != nil {
                    Button("refresh") { sharing.refresh(sharing.directory) }
                    if !sharing.directory.isEmpty {
                        Button("parent") { sharing.refresh((sharing.directory as NSString).deletingLastPathComponent) }
                    }
                    ForEach(sharing.items, id: \.path) { item in
                        Button {
                            if item.directory { sharing.refresh(item.path) } else { sharing.download(item) }
                        } label: {
                            Label(item.name, systemImage: item.directory ? "folder" : "arrow.down.doc")
                        }
                    }
                }
            }
            Section("clipboard.title") {
                Toggle("receive.clipboard", isOn: $clipboard)
                Button("send.clipboard") { sharing.sendClipboard(model) }.disabled(!model.isConnected)
            }
            if !sharing.notice.isEmpty { Text(verbatim: sharing.notice) }
        }.formStyle(.grouped).fileImporter(isPresented: $choose, allowedContentTypes: [.folder]) { result in
            if case .success(let url) = result { sharing.select(url, model: model) }
        }
    }
}
