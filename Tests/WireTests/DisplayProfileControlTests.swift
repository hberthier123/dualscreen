import Foundation
import Wire
import XCTest

final class DisplayProfileControlTests: XCTestCase {
    typealias Control = DisplayProfileControl

    func testSelectionAndResetAreDistinctAndTiedToTheDisplay() throws {
        let request = UUID()
        for profile in ["calibrated", nil] {
            let selection = Control.Selection(displayID: "built-in", profileID: profile, requestID: request)
            let action = try XCTUnwrap(selection.action)
            let frame = MessageEnvelope(sequence: 1, timestamp: 0, message: .controlMessage(action: action))
            guard case let .controlMessage(received) = try MessageEnvelope(decoding: frame.encoded()).message else {
                return XCTFail("Expected a control message")
            }
            XCTAssertEqual(Control.Selection(action: received), selection)
            XCTAssertNil(Control.State(action: received))
        }
        let missingID = #"{"displayID":"built-in","requestID":"\#(request.uuidString)"}"#
        XCTAssertNil(Control.Selection(action: "display.profile.v1.select " + missingID))
        XCTAssertNil(Control.Selection(displayID: "", profileID: nil, requestID: request).action)
        XCTAssertNil(Control.Selection(action: Control.request))
    }

    func testCatalogPreservesUnicodeNamesAndCorrelatedReadback() throws {
        let profiles = ["P3 — Calibração", "P3 — Calibração"].enumerated().map {
            Control.Profile(id: "id-\($0.offset)", name: $0.element)
        }
        let state = Control.State(displayID: "built-in", profiles: profiles, currentID: "id-1",
                                  isDefault: false, requestID: UUID(), error: "ColorSync indisponível")
        let encoded = try XCTUnwrap(state.action)
        XCTAssertEqual(Control.State(action: encoded), state)
        XCTAssertNil(Control.Selection(action: encoded))
        let unavailable = Control.State(displayID: "", profiles: [], currentID: nil, isDefault: false, error: "Unavailable")
        XCTAssertEqual(Control.State(action: try XCTUnwrap(unavailable.action)), unavailable)
        XCTAssertNil(Control.State(action: "retina.hud.1"))
    }

    func testRejectsAmbiguousTokensAndCatalogOverflow() {
        let repeated = Control.Profile(id: "same", name: "Two profiles")
        let duplicate = Control.State(displayID: "panel", profiles: [repeated, repeated], currentID: nil, isDefault: true)
        XCTAssertNil(duplicate.action)
        let oversized = Control.Profile(id: "one", name: String(repeating: "á", count: 33_000))
        XCTAssertNil(Control.State(displayID: "panel", profiles: [oversized], currentID: "one", isDefault: false).action)
        XCTAssertNil(Control.State(action: "display.profile.v1.state {broken-json}"))
    }
}
