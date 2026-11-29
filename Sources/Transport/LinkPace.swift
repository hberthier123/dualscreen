import Foundation

/// The pointer as the link's timer reads it: `moved` is false for the repeat of a position that has not changed.
public typealias PointerSample = (x: Double, y: Double, visible: Bool, moved: Bool)

/// How often the link's timer fires: 240 times a second while the pointer moves, while reliable data waits for its
/// acknowledgement and until the link is established; 60 times a second otherwise.
///
/// Every wake-up of an idle thread costs about 50 µs of CPU on this hardware, so the old fixed 200 Hz was 0.8% of a
/// core spent on a resting link. The pointer is read on this timer (`PeerLink.trackPointer`) instead of by an event
/// tap, which cost 100 µs for every mouse event on a thread of its own: up to 1000 a second from a fast mouse, for a
/// display that shows 60. Both rates are multiples of the display's 60 Hz, so the pointer drawn at each refresh is
/// always the same age (0 to 4.2 ms, drifting only with the two clocks) instead of an age that cycles.
struct LinkPace {
    static let busy = 1.0 / 240, idle = 1.0 / 60
    /// How long after the pointer last moved the timer stays fast.
    static let hold = 0.25
    /// `defaults write <bundle id> link.fastTimer -bool YES`: never slow down (to measure what the slow rate saves).
    static let alwaysBusy = UserDefaults.standard.bool(forKey: "link.fastTimer")
    private(set) var interval = LinkPace.busy
    private var lastMotion = -Double.infinity

    mutating func moved(at now: Double) { lastMotion = now }

    /// The interval the timer must change to, nil while it already has the right one.
    mutating func next(now: Double, established: Bool, waiting: Int) -> Double? {
        let wanted = Self.alwaysBusy || !established || waiting > 0 || now - lastMotion < Self.hold ? Self.busy : Self.idle
        guard wanted != interval else { return nil }
        interval = wanted
        return wanted
    }
}
