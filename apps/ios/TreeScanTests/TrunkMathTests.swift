import Foundation
import XCTest
@testable import TreeScan

// The Android tests (apps/android/.../TrunkMathTest.kt, rei504m main, TreeDBH 2.0: 22 tests in 9 classes) with the
// same inputs and the same expected numbers. If these pass, the Swift maths is the same as the Kotlin maths.
// The random numbers are java.util.Random's too (JavaRandom), so even the noisy tests use the same noise.

private func radians(_ degrees: Double) -> Double { degrees * Double.pi / 180 }

final class TrunkMathTest: XCTestCase {
    private let lens = TrunkMath.Lens(fx: 500, fy: 500, cx: 320, cy: 240)

    func testATrunkSeenFromAKnownDistanceGivesItsDbh() {
        // a 20 cm trunk whose centre is 1.0 m straight ahead: its edges are seen at +- asin(0.1)
        let half = asin(0.1)
        let v1 = 240 - Float(500 * tan(half))
        let v2 = 240 + Float(500 * tan(half))
        let angle = TrunkMath.angleBetween(lens, 320, v1, 320, v2)
        XCTAssertEqual(2 * half, angle, accuracy: 1e-4)
        let (dbh, centre) = TrunkMath.dbhFromAngle(angle, frontRange: 1.0 - 0.1)  // front of the trunk at 0.9 m
        XCTAssertEqual(0.20, dbh, accuracy: 1e-3)
        XCTAssertEqual(1.0, centre, accuracy: 1e-3)
    }

    func testTrunkRunFindsTheStretchAtBreastHeightAndRejectsCutTrunks() {
        let h = 10, w = 3
        var mask = [Bool](repeating: false, count: h * w)
        for r in 2...4 { mask[r * w + 1] = true }     // a branch
        for r in 6...8 { mask[r * w + 1] = true }     // the trunk, nearest row 7
        let run = TrunkMath.trunkRun(mask: mask, height: h, width: w, column: 1, nearRow: 7)
        XCTAssertEqual(6, run?.0)
        XCTAssertEqual(9, run?.1)
        for r in 0...9 { mask[r * w + 2] = true }     // fills the whole column: edges not visible
        XCTAssertTrue(TrunkMath.trunkRun(mask: mask, height: h, width: w, column: 2, nearRow: 5) == nil)
    }

    func testRayLengthAndSpread() {
        XCTAssertEqual(1.0, TrunkMath.rayLength(lens, 320, 240), accuracy: 1e-9)
        XCTAssertEqual((1.0 + 0.04).squareRoot(), TrunkMath.rayLength(lens, 420, 240), accuracy: 1e-6)
        XCTAssertEqual(20.0, TrunkMath.median([19.0, 20.0, 25.0]), accuracy: 1e-9)
        XCTAssertEqual(1.0, TrunkMath.halfIqr([18.0, 19.0, 20.0, 21.0, 22.0]), accuracy: 1e-9)
    }
}

/// Exact edge directions from a camera at (px, pz) to a circle (cx, cz, r), seen from above.
private func view(_ px: Double, _ pz: Double, _ cx: Double, _ cz: Double, _ r: Double,
                  turnDeg: Double = 0.0) -> TrunkMath.View2D {
    let dx = cx - px, dz = cz - pz
    let d = hypot(dx, dz)
    let base = atan2(dz, dx) + radians(turnDeg)
    let half = asin(r / d)
    func dir(_ a: Double) -> [Double] { [cos(a), sin(a)] }
    return TrunkMath.View2D(px: px, pz: pz, d1: dir(base - half), d2: dir(base + half))
}

final class WalkAroundTest: XCTestCase {
    private func around(_ cx: Double, _ cz: Double, _ r: Double, _ dist: Double, _ fromDeg: Double, _ toDeg: Double,
                        _ n: Int) -> [TrunkMath.View2D] {
        (0..<n).map { i in
            let a = radians(fromDeg + (toDeg - fromDeg) * Double(i) / Double(n - 1))
            return view(cx + dist * cos(a), cz + dist * sin(a), cx, cz, r)
        }
    }

    func testAQuarterCircleAroundA20cmTrunkGives20cm() throws {
        let fit = try XCTUnwrap(TrunkMath.fitCircle(around(0.3, -1.0, 0.10, 0.8, 0.0, 90.0, 12)))
        XCTAssertEqual(0.10, fit.r, accuracy: 1e-6)
        XCTAssertEqual(0.3, fit.cx, accuracy: 1e-6)
        XCTAssertEqual(-1.0, fit.cz, accuracy: 1e-6)
        XCTAssertEqual(90.0, fit.spanDeg, accuracy: 1e-6)
    }

    func testABadPhotoIsDropped() throws {
        let views = around(0.0, 0.0, 0.15, 1.0, 10.0, 50.0, 10) + [view(1.0, 0.2, 0.0, 0.0, 0.40)]  // one far too wide
        let fit = try XCTUnwrap(TrunkMath.fitCircle(views))
        XCTAssertEqual(0.15, fit.r, accuracy: 1e-3)
        XCTAssertEqual(10, fit.used)
    }

    func testSmallPoseErrorsGiveASmallDbhError() throws {
        var rnd = JavaRandom(seed: 1)  // java.util.Random(1), as in the Kotlin test
        let views = around(0.0, 0.0, 0.12, 0.7, 0.0, 40.0, 20).map {
            view($0.px, $0.pz, 0.0, 0.0, 0.12, turnDeg: rnd.nextGaussian() * 0.5)  // half a degree of heading noise
        }
        let fit = try XCTUnwrap(TrunkMath.fitCircle(views, maxMissM: 0.05))
        XCTAssertEqual(24.0, 200 * fit.r, accuracy: 1.0)  // DBH within 1 cm
    }

    func testCameraRaysAndCoverage() {
        let lens = TrunkMath.Lens(fx: 500, fy: 500, cx: 320, cy: 240)
        let ahead = TrunkMath.worldRay(lens, [0, 0, 0, 1], 320, 240)
        XCTAssertEqual(0.0, ahead[0], accuracy: 1e-9)
        XCTAssertEqual(0.0, ahead[1], accuracy: 1e-9)
        XCTAssertEqual(-1.0, ahead[2], accuracy: 1e-9)
        // turned 90 degrees about the vertical (y) axis: forward (-z) becomes -x
        let q: [Float] = [0, Float(sin(Double.pi / 4)), 0, Float(cos(Double.pi / 4))]
        let turned = TrunkMath.worldRay(lens, q, 320, 240)
        XCTAssertEqual(-1.0, turned[0], accuracy: 1e-6)
        XCTAssertEqual(0.0, turned[2], accuracy: 1e-6)
        XCTAssertEqual(40.0, TrunkMath.angularSpan([350.0, 10.0, 30.0]), accuracy: 1e-9)
    }
}

final class BreastHeightTest: XCTestCase {
    private let lens = TrunkMath.Lens(fx: 500, fy: 500, cx: 320, cy: 240)
    // a phone held upright, looking along world -z: the sideways image's +x is world up, so the camera is
    // rolled 90 degrees about its viewing axis (camera +x = world +y)
    private let q: [Float] = [0, 0, Float(sin(Double.pi / 4)), Float(cos(Double.pi / 4))]

    func testPhoneHeldAtBreastHeightLooksAtTheCentreColumn() throws {
        let u = try XCTUnwrap(TrunkMath.breastColumn(lens, q, camPos: [0, 1.3, 0], groundY: 0.0, distance: 1.0))
        XCTAssertEqual(320, u, accuracy: 1e-3)
    }

    func testPhoneHeldHigherLooksBelowTheCentre() throws {
        // phone at 1.5 m, trunk 1 m away: breast height is 0.2 m lower, 0.2 * 500 = 100 px to camera -x (world down)
        let u = try XCTUnwrap(TrunkMath.breastColumn(lens, q, camPos: [0, 1.5, 0], groundY: 0.0, distance: 1.0))
        XCTAssertEqual(220, u, accuracy: 1e-2)
    }
}

final class FullChainTest: XCTestCase {
    private let lens = TrunkMath.Lens(fx: 490, fy: 490, cx: 320, cy: 240)

    func testOffCentreRaysPointTheRightWay() {
        let id: [Float] = [0, 0, 0, 1]
        let right = TrunkMath.worldRay(lens, id, 420, 240)   // image right is camera +x
        let down = TrunkMath.worldRay(lens, id, 320, 340)    // image down is camera -y
        XCTAssertTrue(right[0] > 0)
        XCTAssertEqual(0.0, right[1], accuracy: 1e-9)
        XCTAssertTrue(down[1] < 0)
        XCTAssertEqual(0.0, down[0], accuracy: 1e-9)
    }

    /// Quaternion (x, y, z, w) of a phone held upright, looking horizontally towards `yaw` (radians, from -z).
    private func uprightPhone(_ yaw: Double) -> [Float] {
        // roll 90 degrees about the viewing axis (sideways sensor: image x = world up), then turn about world y
        let roll = [0.0, 0.0, sin(Double.pi / 4), cos(Double.pi / 4)]
        let turn = [0.0, sin(yaw / 2), 0.0, cos(yaw / 2)]
        // q = turn * roll (apply roll first)
        let ax = turn[0], ay = turn[1], az = turn[2], aw = turn[3]
        let bx = roll[0], by = roll[1], bz = roll[2], bw = roll[3]
        return [Float(aw * bx + ax * bw + ay * bz - az * by), Float(aw * by - ax * bz + ay * bw + az * bx),
                Float(aw * bz + ax * by - ay * bx + az * bw), Float(aw * bw - ax * bx - ay * by - az * bz)]
    }

    /// Projects a world point into the sideways camera image of a camera (pose = q, position cam).
    private func project(_ q: [Float], _ cam: [Double], _ p: [Double]) -> (Float, Float) {
        let c = TrunkMath.rotate([-q[0], -q[1], -q[2], q[3]], [p[0] - cam[0], p[1] - cam[1], p[2] - cam[2]])
        return (Float(Double(lens.cx) + Double(lens.fx) * c[0] / -c[2]), Float(Double(lens.cy) - Double(lens.fy) * c[1] / -c[2]))
    }

    func testPixelsToRaysToCircleGivesTheTrunk() throws {
        let cx = 0.4, cz = -1.2, r = 0.12       // a 24 cm trunk
        let views: [TrunkMath.View2D] = (0..<12).map { i in
            let a = radians(60.0 + 4.0 * Double(i))       // places on a 44 degree arc, 0.9 m from the centre
            let cam = [cx + 0.9 * cos(a), 1.3, cz + 0.9 * sin(a)]
            let yaw = atan2(-(cx - cam[0]), -(cz - cam[2]))  // look at the trunk
            let q = uprightPhone(yaw)
            // the two tangent points of the trunk seen from this place, at breast height
            let d = hypot(cx - cam[0], cz - cam[2])
            let half = asin(r / d)
            let base = atan2(cz - cam[2], cx - cam[0])
            let pix: [(Float, Float)] = [base - half, base + half].map { b in
                let t = (d * d - r * r).squareRoot()
                return project(q, cam, [cam[0] + t * cos(b), 1.3, cam[2] + t * sin(b)])
            }
            let r1 = TrunkMath.worldRay(lens, q, pix[0].0, pix[0].1)
            let r2 = TrunkMath.worldRay(lens, q, pix[1].0, pix[1].1)
            return TrunkMath.View2D(px: cam[0], pz: cam[2], d1: [r1[0], r1[2]], d2: [r2[0], r2[2]])
        }
        let fit = try XCTUnwrap(TrunkMath.fitCircle(views))
        XCTAssertEqual(24.0, 200 * fit.r, accuracy: 0.05)
        XCTAssertEqual(cx, fit.cx, accuracy: 1e-3)
        XCTAssertEqual(cz, fit.cz, accuracy: 1e-3)
        XCTAssertEqual(44.0, fit.spanDeg, accuracy: 0.5)
    }

    func testBadInputGivesNoCircle() {
        let same = [TrunkMath.View2D](repeating: TrunkMath.View2D(px: 0.0, pz: 0.0, d1: [Double.nan, 0.0], d2: [1.0, -0.1]),
                                      count: 6)
        XCTAssertTrue(TrunkMath.fitCircle(same) == nil)
    }
}

final class SubPixelTest: XCTestCase {
    func testEdgesFallBetweenPixelsWhereTheScoreCrossesZero() {
        // one column, rows 0..5: scores -3, -1, +1, +3, +1, -1 -> trunk rows 2..4 (run 2 until 5)
        let logits: [Float] = [-3, -1, 1, 3, 1, -1]
        let (top, bottom) = TrunkMath.subPixelRun(logits: logits, width: 1, column: 0, run: (2, 5))
        XCTAssertEqual(2.0, top, accuracy: 1e-9)     // halfway between row centres 1.5 and 2.5
        XCTAssertEqual(5.0, bottom, accuracy: 1e-9)  // halfway between row centres 4.5 and 5.5
        let runs = [(2.0, 5.0), (2.1, 5.1), (1.9, 4.9), (12.0, 16.0)]  // the last is a branch
        XCTAssertEqual(3, TrunkMath.consistentRuns(runs, maxOff: 4.0).count)
    }
}

final class CapturePhotosTest: XCTestCase {
    func testSevenPhotosSpreadEvenlyOverTheWalk() {
        // 31 photos every 3 degrees from 170 to 260 degrees (across the 180 line): pick 7, 15 degrees apart
        let bearings = (0...30).map { 170.0 + 3 * Double($0) }
        XCTAssertEqual([0, 5, 10, 15, 20, 25, 30], TrunkMath.spreadPicks(bearings, 7))
    }

    func testWalkAcrossZeroDegreesStaysInWalkingOrder() {
        let bearings = [350.0, 355.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0]
        XCTAssertEqual([0, 4, 8], TrunkMath.spreadPicks(bearings, 3))  // 350, 10, 30
    }

    func testFewerPhotosThanWantedKeepsThemAll() {
        XCTAssertEqual([0, 1], TrunkMath.spreadPicks([40.0, 10.0], 7))  // in the order taken
        XCTAssertEqual([], TrunkMath.spreadPicks([], 7))
    }

    func testTapeValueAndOrbPositionFormat() throws {
        XCTAssertEqual(23.5, try XCTUnwrap(TreeStore.tapeCm("Birch, tape 23,5 cm")), accuracy: 1e-9)
        XCTAssertNil(TreeStore.tapeCm("no tape here"))
        XCTAssertEqual("X=1.00000 Y=-0.50000 Z=2.25000", TreeStore.xyz(1.0, -0.5, 2.25))
    }
}

final class CapturePhotosClockwiseTest: XCTestCase {
    func testClockwiseWalkKeepsTimeOrder() {
        // walking the other way: bearings fall over time, the photos still come back in the order they were taken
        let bearings = (0...30).map { 260.0 - 3 * Double($0) }
        XCTAssertEqual([0, 5, 10, 15, 20, 25, 30], TrunkMath.spreadPicks(bearings, 7))
    }
}

final class RobustFitTest: XCTestCase {
    private func arc(_ cx: Double, _ cz: Double, _ r: Double, _ from: Double, _ to: Double, _ n: Int,
                     shiftX: Double = 0.0) -> [TrunkMath.View2D] {
        (0..<n).map { i in
            let a = radians(from + (to - from) * Double(i) / Double(n - 1))
            // shiftX: tracking came back with the world moved: the photo still shows the trunk from the true place,
            // but the camera place it reports is off by that much
            var v = view(cx + 0.9 * cos(a), cz + 0.9 * sin(a), cx, cz, r)
            v.px += shiftX
            return v
        }
    }

    func testPlacesAfterAJumpAreOutvoted() throws {
        // a 30 cm trunk: 30 good places over 70 degrees, then 12 places after a 25 cm world jump
        let good = arc(0.0, 0.0, 0.15, 0.0, 70.0, 30)
        let shifted = arc(0.0, 0.0, 0.15, 70.0, 100.0, 12, shiftX: 0.25)
        let fit = try XCTUnwrap(TrunkMath.fitCircleRobust(good + shifted))
        XCTAssertEqual(30.0, 200 * fit.r, accuracy: 0.1)
        XCTAssertEqual(0.0, fit.cx, accuracy: 1e-3)
        XCTAssertTrue(fit.inliers.allSatisfy { $0 < 30 })
        XCTAssertEqual(70.0, fit.spanDeg, accuracy: 0.5)
    }

    func testCleanWalkGivesTheSameAsThePlainFit() throws {
        let views = arc(0.4, -1.2, 0.12, 60.0, 120.0, 20)
        let robust = try XCTUnwrap(TrunkMath.fitCircleRobust(views))
        XCTAssertEqual(24.0, 200 * robust.r, accuracy: 0.05)
        XCTAssertEqual(20, robust.used)
    }
}

final class TreeQualityTest: XCTestCase {
    func testQualityFollowsTheWalkTheFitAndTheGround() {
        XCTAssertEqual("Good", TreeRecord.qualityOf(70.0, 0.6, true))
        XCTAssertEqual("OK", TreeRecord.qualityOf(70.0, 0.6, false))   // breast height not from the ground
        XCTAssertEqual("OK", TreeRecord.qualityOf(40.0, 0.4, true))
        XCTAssertEqual("OK", TreeRecord.qualityOf(80.0, 2.0, true))     // loose fit
        XCTAssertEqual("Check", TreeRecord.qualityOf(20.0, 0.3, true))
        XCTAssertEqual("Check", TreeRecord.qualityOf(Double.nan, 0.3, true))
    }

    func testTypedNumbersAndSafeText() {
        XCTAssertEqual(23.5, TreeStore.parseNumber(" 23,5 "), accuracy: 1e-9)
        XCTAssertTrue(TreeStore.parseNumber("").isNaN)
        XCTAssertEqual("Birch; tall", TreeStore.safe("Birch, tall"))
        XCTAssertEqual("'=1+1", TreeStore.safe("=1+1"))
    }
}

// MARK: - iPhone only (not in the Android tests)

final class JavaRandomTest: XCTestCase {
    /// The numbers java.util.Random(1) gives (printed by Java 23): the RANSAC fit draws the same groups of places as
    /// the Android app.
    func testSameNumbersAsJava() {
        var r = JavaRandom(seed: 1)
        XCTAssertEqual([39, 4, 1, 21, 20, 34, 14, 22, 10, 34, 19, 19], (0..<12).map { _ in r.nextInt(42) })
        r = JavaRandom(seed: 1)
        XCTAssertEqual([11, 1, 6, 6, 3, 0], (0..<6).map { _ in r.nextInt(16) })  // a power of 2 takes another path
        r = JavaRandom(seed: 1)
        let g = (0..<4).map { _ in r.nextGaussian() }
        for (a, b) in zip(g, [1.561581040188955, -0.6081826070068602, -1.0912278829447088, -0.6245401364066232]) {
            XCTAssertEqual(a, b, accuracy: 1e-12)
        }
    }
}

final class TreeStoreTest: XCTestCase {
    /// trees.csv has the Android app's header and columns; a saved tree reads back, can be edited and deleted.
    func testSaveEditDeleteKeepTheAndroidColumns() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("treestore_\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = TreeStore(dir: dir)
        let rec = TreeRecord(time: "", dbhCm: 23.456, fitRmsCm: 0.6, distanceM: 0.9876, places: 31, spanDeg: 64.4,
                             quickDbhCm: Double.nan, lat: 64.1, lon: -21.9, note: "by the, path", photo: "", log: "",
                             capture: "", species: "Birch", tapeCm: 23.5, breastHeightM: 1.3, groundFound: true)
        let photo = KeyFrame(jpeg: Data([0xFF, 0xD8, 0xFF, 0xD9]), width: 1920, height: 1440,
                             lens: TrunkMath.Lens(fx: 1400, fy: 1400, cx: 960, cy: 720), position: [1, 1.2, -0.5],
                             rotation: [0, 0, 0, 1], timestamp: 12.5)
        let saved = try store.save(rec, photo: nil, log: ["{}"], photos: [photo, photo], centre: [0.4, -1.2],
                                   radiusM: 0.117, groundY: -0.1)
        let text = try String(contentsOf: store.csv, encoding: .utf8)
        let lines = text.split(separator: "\n").map(String.init)
        XCTAssertEqual("time,dbh_cm,fit_rms_cm,distance_m,places,span_deg,quick_dbh_cm,lat,lon,species,tape_cm,"
                       + "breast_height_m,ground_found,quality,note,photo,log,capture", lines[0])
        let p = lines[1].components(separatedBy: ",")
        XCTAssertEqual(18, p.count)
        XCTAssertEqual(["23.46", "0.60", "0.988", "31", "64", ""], Array(p[1...6]))
        XCTAssertEqual(["Birch", "23.50", "1.30", "1", "Good", "by the; path"], Array(p[9...14]))
        // Trees.json in Orb's layout, with the 2 photos and the circle
        let json = try JSONSerialization.jsonObject(
            with: Data(contentsOf: dir.appendingPathComponent(saved.capture).appendingPathComponent("Trees.json"))) as? [String: Any]
        let element = try XCTUnwrap((json?["Elements"] as? [[String: Any]])?.first)
        XCTAssertEqual(2, (element["Views"] as? [Any])?.count)
        XCTAssertEqual("X=0.40000 Y=1.20000 Z=-1.20000", (element["AppCircle"] as? [String: Any])?["Centre"] as? String)
        XCTAssertEqual(2, store.capturePhotos(saved).count)

        try store.update(saved.log, note: "new", species: "Pine", tapeCm: Double.nan)
        let edited = try XCTUnwrap(store.all().first)
        XCTAssertEqual("Pine", edited.species)
        XCTAssertTrue(edited.tapeCm.isNaN)
        try store.delete(saved.log)
        XCTAssertTrue(store.all().isEmpty)
        XCTAssertFalse(FileManager.default.fileExists(atPath: dir.appendingPathComponent(saved.capture).path))
    }
}

/// The whole chain on real photos: the app's model (the same .onnx file as Android), strip at breast height, edges,
/// rays and circle fit, through OrbReplay. Runs when ORB_REPLAY_DIR points at an orb_replay folder (made by
/// tools/orb_to_replay.py, or Soukaina's Haukadalur folder), e.g.
///   TEST_RUNNER_ORB_REPLAY_DIR=/path/to/orb_replay xcodebuild test ...
final class OrbReplayTest: XCTestCase {
    func testReplayOnOrbsTrees() throws {
        guard let path = ProcessInfo.processInfo.environment["ORB_REPLAY_DIR"] else {
            throw XCTSkip("ORB_REPLAY_DIR not set")
        }
        let analyzer = TrunkAnalyzer(model: try OnnxTrunkModel())
        let replay = OrbReplay(root: URL(fileURLWithPath: path), analyzer: analyzer)
        var lines: [String] = []
        let results = try replay.run(breastHeight: 1.3) { i, n, r in
            lines.append(String(format: "%@,%@,%.2f,%@,%d,%@", r.name, r.species, r.orbCm,
                                r.appCm.isNaN ? "" : String(format: "%.2f", r.appCm), r.views, r.why))
        }
        let s = OrbReplay.summary(results)
        let report = "tree,species,orb_dbh_cm,app_dbh_cm,photos,why\n" + lines.joined(separator: "\n") + "\n"
            + String(format: "# %d of %d trees measured, median error %.2f cm, %.0f%% within 3 cm\n",
                     s.n, results.count, s.median, s.within3)
        print(report)
        if let out = ProcessInfo.processInfo.environment["ORB_REPLAY_OUT"] {
            try report.write(toFile: out, atomically: true, encoding: .utf8)
        }
        XCTAssertGreaterThan(s.n, 0)
    }
}
