import Foundation
import SwiftUI

struct SessionMeasurements: Codable, Equatable {
    var fps = 0.0, megabits = 0.0, p50 = 0.0, p95 = 0.0, worst = 0.0
    var samples = 0, drops = 0, totalFrames = 0, totalBytes = 0
    var elapsed = 0.0
}

/// The display cadence and RTT use a single machine's monotonic clock.
final class MeasurementWindow {
    private var roundTrips = [Double]()
    private var histogram = [Int](repeating: 0, count: 10001), rttCount = 0, totalCount = 0, totalBytes = 0
    private var maximum = 0.0
    private var began: Double?, activeDuration = 0.0
    func resume() {
        began = ProcessInfo.processInfo.systemUptime
        previous = began!
        bytes = 0
        count = 0
    }
    func pause() {
        if let began { activeDuration += ProcessInfo.processInfo.systemUptime - began }
        began = nil
    }
    private var bytes = 0, count = 0, drops = 0
    private var previous = ProcessInfo.processInfo.systemUptime
    func frame() {
        count += 1
        totalCount += 1
    }
    func add(bytes: Int) {
        self.bytes += bytes
        totalBytes += bytes
    }
    func drop(_ value: Int) { drops += value }
    func rtt(_ milliseconds: Double) {
        guard milliseconds >= 0, milliseconds <= 10_000 else { return }
        rttCount += 1
        histogram[Int(milliseconds.rounded())] += 1
        maximum = max(maximum, milliseconds)
        roundTrips.append(milliseconds)
        if roundTrips.count > 60 { roundTrips.removeFirst() }
    }
    func sessionSummary() -> SessionMeasurements {
        let duration = max(0.001, activeDuration + (began.map { ProcessInfo.processInfo.systemUptime - $0 } ?? 0))
        func percentile(_ fraction: Double) -> Double {
            guard rttCount > 0 else { return 0 }
            var seen = 0
            let target = Int(ceil(Double(rttCount) * fraction))
            for (ms, n) in histogram.enumerated() {
                seen += n
                if seen >= target { return Double(ms) }
            }
            return maximum
        }
        return SessionMeasurements(
            fps: Double(totalCount) / duration, megabits: Double(totalBytes) * 8 / duration / 1e6, p50: percentile(0.5),
            p95: percentile(0.95), worst: maximum, samples: rttCount, drops: drops, totalFrames: totalCount,
            totalBytes: totalBytes, elapsed: duration)
    }
    func snapshot() -> SessionMeasurements {
        let now = ProcessInfo.processInfo.systemUptime
        let delta = max(0.001, now - previous)
        let sorted = roundTrips.sorted()
        func percentile(_ p: Double) -> Double {
            sorted.isEmpty ? 0 : sorted[max(0, Int(ceil(Double(sorted.count) * p)) - 1)]
        }
        let value = SessionMeasurements(
            fps: Double(count) / delta, megabits: Double(bytes) * 8 / delta / 1e6, p50: percentile(0.5),
            p95: percentile(0.95), worst: sorted.last ?? 0, samples: sorted.count, drops: drops)
        bytes = 0
        count = 0
        previous = now
        return value
    }
}

struct StatisticsPanel: View {
    @ObservedObject var model: SessionModel
    @State private var result: SessionMeasurements?
    @State private var running = false
    @State private var sampleTask: Task<Void, Never>?
    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("statistics").font(.title2.bold())
            LabeledContent("codec", value: model.format.isEmpty ? "—" : model.format)
            if !model.hosting {
                LabeledContent(
                    "frame.rate",
                    value: String(
                        format: NSLocalizedString("unit.fps", comment: ""),
                        model.measurements.fps.formatted(.number.precision(.fractionLength(1)))))
            }
            LabeledContent(
                "received.traffic",
                value: String(
                    format: NSLocalizedString("unit.mbps", comment: ""),
                    model.measurements.megabits.formatted(.number.precision(.fractionLength(2)))))
            LabeledContent(
                "round.trip",
                value: model.measurements.samples > 0
                    ? String(
                        format: NSLocalizedString("unit.ms", comment: ""),
                        model.measurements.p95.formatted(.number.precision(.fractionLength(1)))) : "—")
            LabeledContent("dropped", value: String(model.measurements.drops))
            Button(running ? "sampling" : "smoothness") {
                running = true
                result = nil
                sampleTask = Task {
                    let token = model.peerGeneration
                    let before = model.frameCount
                    let start = ProcessInfo.processInfo.systemUptime
                    try? await Task.sleep(nanoseconds: 10_000_000_000)
                    if !Task.isCancelled && model.isConnected && token == model.peerGeneration {
                        var value = model.measurements
                        value.fps =
                            Double(max(0, model.frameCount - before)) / (ProcessInfo.processInfo.systemUptime - start)
                        result = value
                        let number = value.fps.formatted(.number.precision(.fractionLength(1)))
                        AccessibilityNotification.Announcement(
                            String(format: NSLocalizedString("smoothness.result %@", comment: ""), number)
                        ).post()
                    }
                    running = false
                }
            }.disabled(running || !model.isConnected || model.hosting)
            if let result { Text("smoothness.result \(result.fps.formatted(.number.precision(.fractionLength(1))))") }
        }.font(.body.monospacedDigit()).frame(minWidth: 270).onChange(of: model.peerGeneration) { _, _ in
            if running { AccessibilityNotification.Announcement(String(localized: "sample.interrupted")).post() }
            sampleTask?.cancel()
            result = nil
            running = false
        }.onAppear {
            model.beginObservingMeasurements()
        }.onDisappear {
            sampleTask?.cancel()
            model.endObservingMeasurements()
        }
    }
}
