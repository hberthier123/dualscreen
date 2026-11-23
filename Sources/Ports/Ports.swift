import Foundation
import Wire

public protocol ScreenSource {
    associatedtype Frame
    func start(receive: @escaping (Frame) -> Void) async throws
    func stop() async
}

public protocol DisplaySink {
    func present(_ frame: MessageEnvelope) throws
}

public protocol SessionClock {
    var microseconds: UInt64 { get }
}

public struct MonotonicClock: SessionClock {
    public init() {}
    public var microseconds: UInt64 { DispatchTime.now().uptimeNanoseconds / 1000 }
}

public protocol SessionLogger {
    func record(_ event: String)
}

public protocol SettingsStore {
    func value(for key: String) -> Data?
    func set(_ value: Data?, for key: String)
}
