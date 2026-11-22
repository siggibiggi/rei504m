import CoreGraphics
import CoreVideo
import Foundation

/// The trunk mask model: normalised RGB strip in (3 planes of height x width, one after the other), one score per
/// pixel out (height x width, trunk = score > 0).
protocol TrunkModel {
    func logits(input: [Float], height: Int, width: Int) throws -> [Float]
}

/// Where the 96 px strip is cut from the camera image, at the model's scale.
struct StripPlan {
    let scale: Float       // camera image -> model scale (fx 320)
    let scaledW: Int
    let scaledH: Int
    let start: Int         // first column of the strip, at the model's scale
    let fromGround: Bool   // breast height placed from the ground (else the photo's centre column)
}

/// Everything copied out of one camera frame, so the frame itself can be let go straight away. No depth: like Orb
/// Vision, the app only has the photos and where the camera was (Orb's reply to our 12 Nov email: the method should
/// use the camera positions and the images).
struct FrameSnapshot {
    let width: Int               // camera image (sideways: the trunk lies across it)
    let height: Int
    let lens: TrunkMath.Lens
    let position: [Float]        // camera position in the world (m)
    let rotation: [Float]        // camera rotation (quaternion x, y, z, w)
    let timestamp: Double        // seconds
    let toView: [Float]          // image pixels -> screen points: x' = a x + b y + c, y' = d x + e y + f
    let groundY: Double          // height of the ground plane ARKit found (NaN: none yet)
    let plan: StripPlan
    let input: [Float]           // the strip, ready for the model
    let pixelBuffer: CVPixelBuffer?  // the camera image, held only while this frame is analysed (kept photos)

    func toScreen(_ x: Float, _ y: Float) -> CGPoint {
        CGPoint(x: CGFloat(toView[0] * x + toView[1] * y + toView[2]),
                y: CGFloat(toView[3] * x + toView[4] * y + toView[5]))
    }
}

/// What one camera frame gives: the trunk edges at breast height and, seen from above, the two edge lines.
struct Reading {
    var ok: Bool                       // both edges found: the frame can join the walk-around fit
    var message: String
    var edges: [CGPoint] = []          // trunk edges at breast height, screen points
    var strip: [CGPoint] = []          // corners of the strip the model looked at, screen points
    var maskPoints: [CGPoint] = []     // trunk pixels the model drew (a sample), screen points
    var view: TrunkMath.View2D?        // the two edge lines seen from above
    var modelMs = 0
    var fromGround = false             // breast height placed above the ground (else photo centre)
    var angleRad = Double.nan          // angle between the rays through the two edges
}

/// One camera frame to one reading: runs the model on the strip at breast height, finds the trunk edges and turns
/// them into two world rays seen from above, with sanity checks. A port of apps/android/.../TrunkAnalyzer.kt
/// (TreeDBH 2.0). No depth, no LiDAR, no hit tests: the distance comes only from the walk-around circle.
final class TrunkAnalyzer {
    static let strip = 96              // width of the breast-height strip at the model's scale (px)
    static let trainedFx: Float = 320  // focal length of the training photos at 640 x 360 (px)
    static let assumedDistanceM = 1.0  // until the walk-around knows the distance: the user stands about 1 m away
    static let mean: [Float] = [0.485, 0.456, 0.406]
    static let std: [Float] = [0.229, 0.224, 0.225]

    private let model: TrunkModel

    init(model: TrunkModel) {
        self.model = model
    }

    /// Where to cut the strip. distanceHint: the trunk's horizontal distance from the walk-around circle (m), to find
    /// breast height; before there is one, the distance the user is asked to stand at (1 m). breastHeight: metres above
    /// the ground. Breast height is placed above the ground plane when ARKit has found it, else the photo's centre
    /// column (the phone held at chest height, looking straight ahead). The camera stores portrait photos sideways, so
    /// the trunk lies across the photo and heights run along the image's x. On Orb's real Haukadalur trees the strip
    /// at breast height gave 1.77 cm median, the strip at the photo centre gave no DBH for 32 of 47 trees.
    static func plan(lens: TrunkMath.Lens, width: Int, height: Int, rotation: [Float], position: [Float],
                     groundY: Double, distanceHint: Double, breastHeight: Double) -> StripPlan {
        let scale = trainedFx / lens.fx
        let scaledW = Int((Float(width) * scale).rounded())
        let scaledH = Int((Float(height) * scale).rounded())
        let dist = distanceHint.isFinite && distanceHint >= 0.2 && distanceHint <= 5.0 ? distanceHint : assumedDistanceM
        let breastU = groundY.isNaN ? nil
            : TrunkMath.breastColumn(lens, rotation, camPos: position, groundY: groundY, distance: dist,
                                     breastHeight: breastHeight)
        var fromGround = false
        if let breastU {
            let x = breastU * scale
            fromGround = x >= Float(strip) / 2 && x <= Float(scaledW) - Float(strip) / 2
        }
        let centreU = fromGround ? breastU! : lens.cx
        let start = min(max(Int((centreU * scale).rounded()) - strip / 2, 0), max(scaledW - strip, 0))
        return StripPlan(scale: scale, scaledW: scaledW, scaledH: scaledH, start: start, fromGround: fromGround)
    }

    /// The strip the model reads: nearest pixel of the photo, RGB (0...255 from `rgb`), normalised, three planes.
    static func cutStrip(plan: StripPlan, width: Int, height: Int,
                         rgb: (_ x: Int, _ y: Int) -> (Float, Float, Float)) -> [Float] {
        let plane = plan.scaledH * strip
        var input = [Float](repeating: 0, count: 3 * plane)
        for i in 0..<plan.scaledH {
            let sy = min(max(Int((Float(i) + 0.5) / plan.scale), 0), height - 1)
            for j in 0..<strip {
                let sx = min(max(Int((Float(plan.start + j) + 0.5) / plan.scale), 0), width - 1)
                let (r, g, b) = rgb(sx, sy)
                let n = i * strip + j
                input[n] = (r / 255 - mean[0]) / std[0]
                input[plane + n] = (g / 255 - mean[1]) / std[1]
                input[2 * plane + n] = (b / 255 - mean[2]) / std[2]
            }
        }
        return input
    }

    func analyze(_ s: FrameSnapshot) -> Reading {
        let strip = Self.strip
        let t0 = Date()
        let scale = s.plan.scale
        let scaledH = s.plan.scaledH
        let c0 = s.plan.start
        let plane = scaledH * strip

        let logits: [Float]
        do {
            logits = try model.logits(input: s.input, height: scaledH, width: strip)
        } catch {
            return Reading(ok: false, message: "Model error: \(error.localizedDescription)")
        }
        guard logits.count == plane else {
            return Reading(ok: false, message: "Model error: \(logits.count) scores for \(plane) pixels")
        }
        let mask = logits.map { $0 > 0 }

        var r = Reading(ok: false, message: "")
        r.modelMs = Int(Date().timeIntervalSince(t0) * 1000)
        r.fromGround = s.plan.fromGround
        r.strip = [(c0, 0), (c0 + strip, 0), (c0 + strip, scaledH), (c0, scaledH)]
            .map { s.toScreen(Float($0.0) / scale, Float($0.1) / scale) }
        var points: [CGPoint] = []
        for i in stride(from: 0, to: scaledH, by: 3) {
            for j in stride(from: 0, to: strip, by: 3) where mask[i * strip + j] {
                points.append(s.toScreen(Float(c0 + j) / scale, Float(i) / scale))
            }
        }
        r.maskPoints = points

        let nearRow = Int((s.lens.cy * scale).rounded())
        var found: [(Double, Double)] = []
        for column in (strip / 2 - 8)...(strip / 2 + 8) {
            if let run = TrunkMath.trunkRun(mask: mask, height: scaledH, width: strip, column: column, nearRow: nearRow) {
                found.append(TrunkMath.subPixelRun(logits: logits, width: strip, column: column, run: run))
            }
        }
        let runs = TrunkMath.consistentRuns(found, maxOff: 4.0)
        if runs.count < 5 {
            r.message = mask.contains(true) ? "Trunk edge outside the photo: step back"
                                            : "No trunk found: aim the cross at the trunk at chest height"
            return r
        }
        let top = Float(TrunkMath.median(runs.map { $0.0 }) / Double(scale))
        let bottom = Float(TrunkMath.median(runs.map { $0.1 }) / Double(scale))
        let u = (Float(c0) + Float(strip) / 2) / scale
        let angle = TrunkMath.angleBetween(s.lens, u, top, u, bottom)
        if angle > 60 * Double.pi / 180 {
            r.message = "Trunk too wide in the photo: step back"
            return r
        }
        r.edges = [s.toScreen(u, top), s.toScreen(u, bottom)]
        // the two edge lines seen from above (y is up in the world); only when both rays are far from vertical
        // (seen from above they need a clear direction)
        let r1 = TrunkMath.worldRay(s.lens, s.rotation, u, top)
        let r2 = TrunkMath.worldRay(s.lens, s.rotation, u, bottom)
        guard hypot(r1[0], r1[2]) > 0.3 && hypot(r2[0], r2[2]) > 0.3 else {
            r.message = "Hold the phone level, trunk through the cross"
            return r
        }
        r.view = TrunkMath.View2D(px: Double(s.position[0]), pz: Double(s.position[2]),
                                  d1: [r1[0], r1[2]], d2: [r2[0], r2[2]])
        r.ok = true
        r.angleRad = angle
        return r
    }
}
