import CoreGraphics
import Foundation
import UIKit

/// The user's settings, kept between runs (the same choices as the Android app's Settings).
final class AppSettings: ObservableObject {
    private let defaults = UserDefaults.standard

    @Published var breastHeight: Double    // metres above the ground: 1.30 (Europe) or 1.37 (USA)
    @Published var targetSpan: Double      // degrees around the trunk before the walk counts as done: 45, 60 or 90
    @Published var autoSave: Bool          // save by itself when the walk is done and the fit is good
    @Published var vibrate: Bool           // a short buzz for every photo caught

    init() {
        let d = UserDefaults.standard
        breastHeight = (d.object(forKey: "breast_height") as? Double).map { ($0 * 100).rounded() / 100 } ?? 1.3
        targetSpan = (d.object(forKey: "target_span") as? Double)?.rounded() ?? 60
        autoSave = d.object(forKey: "auto_save") as? Bool ?? false
        vibrate = d.object(forKey: "vibrate") as? Bool ?? true
    }

    func store() {
        defaults.set(breastHeight, forKey: "breast_height")
        defaults.set(targetSpan, forKey: "target_span")
        defaults.set(autoSave, forKey: "auto_save")
        defaults.set(vibrate, forKey: "vibrate")
    }

    /// A copy for the analysis queue.
    var track: TrackSettings {
        TrackSettings(breastHeight: breastHeight, targetSpan: targetSpan, autoSave: autoSave)
    }
}

struct TrackSettings {
    var breastHeight = 1.3
    var targetSpan = 60.0
    var autoSave = false
}

/// One photo kept while walking, for the 7 saved with the tree: the photo as the camera gives it (sideways for an
/// upright phone, like Orb's portrait photos) with the lens and the camera position that belong to it.
struct KeyFrame {
    let jpeg: Data
    let width: Int
    let height: Int
    let lens: TrunkMath.Lens
    let position: [Float]
    let rotation: [Float]          // quaternion x, y, z, w, camera to world
    let timestamp: Double          // seconds
}

/// Makes the kept photo (and a small upright thumbnail) from the camera image of a frame.
protocol KeyFrameMaking {
    func keyFrame(_ s: FrameSnapshot) -> (frame: KeyFrame, thumbnail: UIImage?)?
}

/// What the measuring screen shows.
struct MeasureState {
    var status = "Starting the camera ..."
    var reading: Reading?
    var dbhCm = Double.nan
    var spreadCm = Double.nan          // how far the edge lines miss the fitted circle (cm)
    var distanceM = Double.nan
    var frames = 0                     // places used in the fit
    var locked = false                 // 30 degrees or more around the trunk and at least 8 places
    var walkViews = 0
    var walkSpanDeg = 0.0
    var walkRmsCm = Double.nan
    var modelMs = 0
    var walkMap: [CGPoint]?            // camera places relative to the trunk centre (x, z in metres)
    var walkRadius = Double.nan        // fitted trunk radius (m)
    var keyframes = 0                  // photos kept for the capture
    var groundFound = false            // ARKit has found the ground: breast height is placed from it
    var lastGoodFit: TrunkMath.Circle? // the last believable fit (a bad frame does not drop it)
}

/// What happened in this frame, besides the new screen state.
struct TrackResult {
    var state: MeasureState
    var caughtThumbnail: UIImage?      // a photo was kept: show it and buzz
    var targetReached = false          // the walk reached the target: a longer buzz
    var autoSave = false               // auto-save should start now
}

/// What is saved with a tree: every number comes from one fit.
struct SaveBundle {
    let fit: TrunkMath.Circle
    let distanceM: Double
    let groundY: Double
    let photos: [KeyFrame]             // up to 7, spread over the walk, in the order they were taken
    let log: [String]                  // every analysed frame, then the walk-around edge lines (JSON lines)
}

/// Walk around: the trunk circle fitted to the edge lines seen from many places (ARKit camera positions, no depth),
/// the project's two-step method. Photos at least 5 cm apart are kept, so 7 spread around the trunk can be saved with
/// their cameras, like Orb's trees. A port of track() in apps/android/.../MainActivity.kt (TreeDBH 2.0), with the
/// same thresholds. Not thread safe: use it from one queue.
final class MeasureTracker {
    static let minSpanDeg = 30.0       // least walked around the trunk for a DBH (Haukadalur: 6 degrees is too little)
    static let keyStepM = 0.05         // kept photos at least 5 cm apart
    static let maxKeyframes = 60
    static let capturePhotos = 7       // like Orb's 7 photos per tree

    private let maker: KeyFrameMaking?
    private var walkViews: [TrunkMath.View2D] = []   // edge lines from many places
    private var keyframes: [KeyFrame] = []           // photos kept for the capture
    private var lastKeyPos: [Double]?
    private var keyStep = keyStepM                   // doubles each time the kept photos are thinned
    private var lastWalkPos: [Double]?
    private var lastPose: (position: [Float], rotation: [Float])?
    private var lastPoseTime = 0.0
    private var frameLog: [String] = []              // every analysed frame since the last reset (JSON lines)
    private var targetReached = false                // buzzed once when the walk reached the target
    private var autoSaveDone = false                 // an auto-save was started for this tree

    private(set) var lastGoodFit: TrunkMath.Circle?
    private(set) var lastGroundY = Double.nan
    private(set) var distanceHint = Double.nan       // last trunk distance, to place breast height
    var trackingSince = 0.0                          // when tracking (re)started (frame time, seconds)

    init(maker: KeyFrameMaking?) {
        self.maker = maker
    }

    func reset() {
        walkViews.removeAll()
        lastWalkPos = nil
        frameLog.removeAll()
        distanceHint = Double.nan
        keyframes.removeAll()
        lastKeyPos = nil
        keyStep = Self.keyStepM
        lastGoodFit = nil
        lastGroundY = Double.nan
        targetReached = false
        autoSaveDone = false
    }

    /// The auto-save could not start (a save or the save sheet was open): try again on the next frames.
    func autoSaveDidNotStart() {
        autoSaveDone = false
    }

    func track(_ s: FrameSnapshot, _ r: Reading, settings: TrackSettings, dialogOpen: Bool) -> TrackResult {
        var speed = 0.0
        var turn = 0.0
        if let last = lastPose {
            let dt = max(s.timestamp - lastPoseTime, 1e-3)
            let dx = Double(s.position[0] - last.position[0])
            let dy = Double(s.position[1] - last.position[1])
            let dz = Double(s.position[2] - last.position[2])
            speed = (dx * dx + dy * dy + dz * dz).squareRoot() / dt
            let q = last.rotation
            let dot = min(abs(q[0] * s.rotation[0] + q[1] * s.rotation[1] + q[2] * s.rotation[2] + q[3] * s.rotation[3]), 1)
            turn = 2 * acos(Double(dot)) * 180 / Double.pi / dt
        }
        let gap = lastPoseTime != 0 && (s.timestamp - lastPoseTime) > 0.5
        lastPose = (s.position, s.rotation)
        lastPoseTime = s.timestamp
        let blurred = gap || speed > 0.4 || turn > 40.0
        if !s.groundY.isNaN { lastGroundY = s.groundY }

        var result = TrackResult(state: MeasureState())
        let v = r.view
        let pos = [Double(s.position[0]), Double(s.position[2])]
        let moved = lastWalkPos.map { hypot(pos[0] - $0[0], pos[1] - $0[1]) } ?? Double.greatestFiniteMagnitude
        let stableTracking = s.timestamp - trackingSince > 1.0
        let usable = v != nil && !blurred && stableTracking
        if let v, usable, moved >= 0.03, walkViews.count < 400 {
            walkViews.append(v)
            lastWalkPos = pos
        }
        let movedKey = lastKeyPos.map { hypot(pos[0] - $0[0], pos[1] - $0[1]) } ?? Double.greatestFiniteMagnitude
        if usable && movedKey >= keyStep, let kept = maker?.keyFrame(s) {
            keyframes.append(kept.frame)
            lastKeyPos = pos
            result.caughtThumbnail = kept.thumbnail  // a photo was caught: show it in the strip and give a short buzz
            if keyframes.count > Self.maxKeyframes {
                // keep every second one, and from now on keep photos twice as far apart: still even over the walk
                keyframes = keyframes.enumerated().filter { $0.offset % 2 == 0 }.map { $0.element }
                keyStep *= 2
            }
        }
        // the circle most places agree on (places from before or after a tracking jump are left out); it counts only
        // if it is a believable trunk: radius up to 75 cm, every agreeing camera outside the trunk, under 5 m away
        var fit: TrunkMath.Circle?
        if walkViews.count >= 6, let f = TrunkMath.fitCircleRobust(walkViews), f.r >= 0.005, f.r <= 0.75,
           f.inliers.map({ walkViews[$0] }).allSatisfy({ w in
               let d = hypot(w.px - f.cx, w.pz - f.cz)
               return d > f.r + 0.1 && d < 5.0
           }) {
            fit = f
        }
        if let fit { lastGoodFit = fit }
        let span = fit?.spanDeg ?? 0.0
        let locked = fit != nil && span >= Self.minSpanDeg && (fit?.used ?? 0) >= 8
        let dbh = fit.map { 200 * $0.r } ?? Double.nan
        let dist = fit.map { hypot(pos[0] - $0.cx, pos[1] - $0.cz) } ?? Double.nan
        let target = settings.targetSpan
        if locked && span >= target && !targetReached {
            targetReached = true
            result.targetReached = true
        }
        // auto-save: only a good walk (the target reached, a tight fit as for "Good", the ground known), never while
        // typing; tried on every frame until it starts once for this tree
        if settings.autoSave && !autoSaveDone && locked && span >= target, let f = fit, f.rmsCm <= 1.0,
           !lastGroundY.isNaN && !dialogOpen {
            autoSaveDone = true
            result.autoSave = true
        }
        // breast height needs the trunk's distance: the walk-around circle once there is one
        if !dist.isNaN { distanceHint = dist }

        frameLog.append(String(
            format: "{\"t\":%ld,\"speed\":%.3f,\"turn\":%.1f,\"ok\":%@,\"edges\":%@,\"x\":%.3f,\"y\":%.3f,\"z\":%.3f,"
                + "\"ground_y\":%@,\"from_ground\":%@,\"dbh_cm\":%@,\"span_deg\":%.1f,\"model_ms\":%ld,\"msg\":\"%@\"}",
            Int(s.timestamp * 1000), speed, turn, r.ok ? "true" : "false", v != nil ? "true" : "false",
            s.position[0], s.position[1], s.position[2], Self.num(s.groundY), r.fromGround ? "true" : "false",
            Self.num(dbh), span, r.modelMs, r.message.replacingOccurrences(of: "\"", with: "'")))
        if frameLog.count > 3000 { frameLog.removeFirst() }

        let status: String
        if lastGroundY.isNaN && walkViews.isEmpty {
            status = "Step 1: point the phone down at the ground by your feet for a moment (to find breast height)"
        } else if !r.ok {
            status = r.message
        } else if blurred {
            status = "Slower, please: the photo is blurred"
        } else if fit == nil {
            status = "Walk slowly around the trunk, keep it in the cross (\(walkViews.count) places)"
        } else if span < Self.minSpanDeg {
            status = String(format: "Keep walking around: %.0f of %.0f degrees", span, Self.minSpanDeg)
        } else if span < target {
            status = String(format: "You can save now. Walking on to %.0f degrees makes it more exact", target)
        } else {
            status = "Done: save this tree"
        }

        var state = MeasureState()
        state.status = status
        state.reading = r
        state.modelMs = r.modelMs
        state.walkViews = walkViews.count
        state.walkSpanDeg = span
        state.walkRmsCm = fit?.rmsCm ?? Double.nan
        state.walkRadius = fit?.r ?? Double.nan
        if let f = fit {
            state.walkMap = walkViews.map { CGPoint(x: $0.px - f.cx, y: $0.pz - f.cz) }
        }
        state.dbhCm = dbh
        state.spreadCm = fit?.rmsCm ?? Double.nan
        state.distanceM = dist
        state.frames = fit?.used ?? 0
        state.locked = locked
        state.keyframes = keyframes.count
        state.groundFound = !lastGroundY.isNaN
        state.lastGoodFit = lastGoodFit
        result.state = state
        return result
    }

    /// Everything to save for this tree from one fit: the distance from the last place, the 7 photos spread over the
    /// walk, and the frame log with the walk-around edge lines.
    func saveBundle(_ fit: TrunkMath.Circle) -> SaveBundle {
        let dist = lastWalkPos.map { hypot($0[0] - fit.cx, $0[1] - fit.cz) } ?? Double.nan
        let bearings = keyframes.map {
            atan2(Double($0.position[2]) - fit.cz, Double($0.position[0]) - fit.cx) * 180 / Double.pi
        }
        let photos = TrunkMath.spreadPicks(bearings, Self.capturePhotos).map { keyframes[$0] }
        return SaveBundle(fit: fit, distanceM: dist, groundY: lastGroundY, photos: photos, log: logLines())
    }

    /// The log of this tree: every analysed frame, then the walk-around edge lines (JSON lines).
    func logLines() -> [String] {
        frameLog + walkViews.map {
            String(format: "{\"walk_place\":[%.4f,%.4f],\"d1\":[%.5f,%.5f],\"d2\":[%.5f,%.5f]}",
                   $0.px, $0.pz, $0.d1[0], $0.d1[1], $0.d2[0], $0.d2[1])
        }
    }

    private static func num(_ x: Double) -> String {
        x.isNaN ? "null" : String(format: "%.4f", x)
    }
}
