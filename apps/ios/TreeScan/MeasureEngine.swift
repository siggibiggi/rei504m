import ARKit
import CoreImage
import SceneKit
import UIKit

/// The camera loop: ARKit gives the camera image, the camera position and the ground plane; about 5 times a second a
/// frame goes to the analyzer (trunk mask model + geometry) and the tracker (walk-around circle fit, kept photos).
/// The iPhone side of apps/android/.../MainActivity.kt (TreeDBH 2.0).
///
/// No depth, as Orb asked (reply to our 12 Nov email): no LiDAR, no sceneDepth, no raycasts or hit tests. The DBH
/// comes only from walking around the tree (camera positions + trunk edges, circle fit), so the app works on every
/// iPhone with ARKit and measures the same way as Orb Vision and the Android app.
final class MeasureEngine: NSObject, ObservableObject, ARSessionDelegate {
    let sceneView = ARSCNView(frame: .zero)

    @Published var state = MeasureState()
    @Published var thumbs: [UIImage] = []      // the last photos kept (newest last)
    @Published var saving = false              // a save is running: no second save of the same tree
    @Published var notice = ""                 // "Saved: DBH ..." or "Auto-saved: ...", shown for a moment
    @Published var modelProblem: String?

    let settings: AppSettings
    let store: TreeStore
    let location: LocationManager

    private let work = DispatchQueue(label: "treescan.analysis", qos: .userInitiated)
    private(set) var analyzer: TrunkAnalyzer?  // used on `work` only
    private let tracker: MeasureTracker        // used on `work` only
    private let photoMaker = PhotoMaker()

    // main thread only
    private var started = false
    private var busy = false
    private var lastAnalysis: TimeInterval = 0
    private var lostSince: TimeInterval = 0    // when tracking was lost (0: tracking)
    private var trackingSince: TimeInterval = 0
    private var resetForLoss = false
    private var lastNotTrackingMessage = ""
    private var distanceHint = Double.nan
    var paused = false                         // the trees list, settings or help is open: no analysis
    var dialogOpen = false                     // no auto-save while the user is typing
    var dialogFit: TrunkMath.Circle?           // the fit shown when the save sheet was opened

    init(settings: AppSettings, store: TreeStore, location: LocationManager) {
        self.settings = settings
        self.store = store
        self.location = location
        tracker = MeasureTracker(maker: photoMaker)
        super.init()
        sceneView.scene = SCNScene()
        sceneView.automaticallyUpdatesLighting = false
        sceneView.session.delegate = self
        do {
            analyzer = TrunkAnalyzer(model: try OnnxTrunkModel())
        } catch {
            modelProblem = "The trunk model did not load: \(error.localizedDescription)"
        }
    }

    func start() {
        guard !started else { return }  // the screen can appear again; the camera keeps running
        started = true
        guard ARWorldTrackingConfiguration.isSupported else {
            state.status = "ARKit is not supported on this device"
            return
        }
        let config = ARWorldTrackingConfiguration()
        config.worldAlignment = .gravity
        config.planeDetection = [.horizontal]  // the ground, for breast height
        // no depth: frameSemantics stays empty (no .sceneDepth), and nothing here raycasts or hit-tests
        // fixed focus, as on Android: the lens (and so fx) stays the same while walking, and the photos match it
        config.isAutoFocusEnabled = false
        // 30 fps like the Android app, if this iPhone has a 4:3 camera format at 30 fps (else ARKit's default)
        if let format = ARWorldTrackingConfiguration.supportedVideoFormats.first(where: {
            $0.framesPerSecond == 30 && abs($0.imageResolution.width / $0.imageResolution.height - 4.0 / 3.0) < 0.01
        }) {
            config.videoFormat = format
        }
        trackingSince = 0
        lostSince = 0
        sceneView.session.run(config, options: [.resetTracking, .removeExistingAnchors])
        resetMeasurement()
    }

    func stop() {
        sceneView.session.pause()
        started = false
    }

    /// The next tree starts from nothing.
    func resetMeasurement() {
        distanceHint = Double.nan
        work.async {
            self.tracker.reset()
            DispatchQueue.main.async {
                var fresh = MeasureState()
                fresh.status = self.state.status
                self.state = fresh
                self.thumbs = []
                self.saving = false
            }
        }
    }

    // MARK: - Every camera frame

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        let now = frame.timestamp
        guard case .normal = frame.camera.trackingState else {
            let why = Self.describe(frame.camera.trackingState)
            if lostSince == 0 { lostSince = now; resetForLoss = false }
            let lostFor = now - lostSince
            // the world can shift when tracking comes back, so positions from before and after do not mix:
            // any loss longer than a flicker restarts the measurement
            if lostFor > 0.15 && !resetForLoss {
                resetForLoss = true
                resetMeasurement()
            }
            if lostFor > 0.3 && why != lastNotTrackingMessage {  // no message for a short flicker
                lastNotTrackingMessage = why
                state.status = why
                state.reading = nil  // no old trunk drawn while lost
            }
            return
        }
        // a flicker (lost under 150 ms, no reset) does not restart the 1 s of stable tracking; a real loss does
        if trackingSince == 0 || (lostSince != 0 && resetForLoss) {
            trackingSince = now
            work.async { self.tracker.trackingSince = now }
        }
        lostSince = 0
        lastNotTrackingMessage = ""
        guard !paused, now - lastAnalysis >= 0.2, !busy else { return }

        let t = frame.camera.transform
        let q = simd_quatf(t)
        let rotation: [Float] = [q.imag.x, q.imag.y, q.imag.z, q.real]
        let position: [Float] = [t[3][0], t[3][1], t[3][2]]
        // pointing down at the floor (camera looking more than about 45 degrees down): only find the ground
        let look = TrunkMath.rotate(rotation, [0, 0, -1])
        let groundY = Self.ground(frame, cameraY: position[1])
        if look[1] < -0.7 {
            let status = !groundY.isNaN || state.groundFound
                ? "Ground found: now hold the phone upright, trunk through the cross"
                : "Finding the ground: move the phone slowly over the floor"
            if state.reading != nil { state.reading = nil }
            if state.status != status { state.status = status }
            return
        }
        lastAnalysis = now
        guard let snapshot = makeSnapshot(frame, position: position, rotation: rotation, groundY: groundY) else { return }
        busy = true
        let track = settings.track
        let typing = dialogOpen
        work.async {
            let reading = self.analyzer?.analyze(snapshot)
                ?? Reading(ok: false, message: self.modelProblem ?? "The trunk model did not load")
            let result = self.tracker.track(snapshot, reading, settings: track, dialogOpen: typing)
            let hint = self.tracker.distanceHint
            DispatchQueue.main.async {
                self.state = result.state
                self.distanceHint = hint
                self.busy = false
                if let thumb = result.caughtThumbnail {
                    self.thumbs = Array((self.thumbs + [thumb]).suffix(8))
                    self.buzz(.light)
                }
                if result.targetReached { self.buzzSuccess() }
                if result.autoSave {
                    if !self.saving && !self.dialogOpen {
                        self.saveTree(note: "", species: "", tapeCm: Double.nan, auto: true)
                    } else {
                        self.work.async { self.tracker.autoSaveDidNotStart() }
                    }
                }
            }
        }
    }

    func session(_ session: ARSession, didFailWithError error: Error) {
        state.status = "Camera error: \(error.localizedDescription)"
    }

    /// The ground: the lowest horizontal plane at least half a metre below the phone (NaN: none yet).
    private static func ground(_ frame: ARFrame, cameraY: Float) -> Double {
        var groundY = Double.nan
        for anchor in frame.anchors {
            guard let plane = anchor as? ARPlaneAnchor, plane.alignment == .horizontal else { continue }
            let y = plane.transform[3][1]
            if y < cameraY - 0.5 && (groundY.isNaN || Double(y) < groundY) {
                groundY = Double(y)
            }
        }
        return groundY
    }

    /// Copies what the analyzer needs out of the frame: the 96 px strip (ready for the model), the camera position
    /// and lens, the ground height and the map from image pixels to the screen. The camera image itself is held only
    /// until this frame is analysed (a kept photo is made from it).
    private func makeSnapshot(_ frame: ARFrame, position: [Float], rotation: [Float], groundY: Double) -> FrameSnapshot? {
        let image = frame.capturedImage
        guard CVPixelBufferGetPlaneCount(image) >= 2 else { return nil }
        let width = CVPixelBufferGetWidth(image)
        let height = CVPixelBufferGetHeight(image)
        let k = frame.camera.intrinsics
        let lens = TrunkMath.Lens(fx: k[0][0], fy: k[1][1], cx: k[2][0], cy: k[2][1])

        let plan = TrunkAnalyzer.plan(lens: lens, width: width, height: height, rotation: rotation, position: position,
                                      groundY: groundY, distanceHint: distanceHint, breastHeight: settings.breastHeight)
        guard plan.scaledH > 0, plan.scaledW >= TrunkAnalyzer.strip else { return nil }
        guard let input = Self.cutStrip(image, plan: plan, width: width, height: height) else { return nil }

        // image pixels -> screen points, through ARKit's own map from the camera image to the view
        let view = sceneView.bounds.size
        let d = frame.displayTransform(for: .portrait, viewportSize: view)
        let vw = Float(view.width), vh = Float(view.height)
        let toView: [Float] = [
            Float(d.a) * vw / Float(width), Float(d.c) * vw / Float(height), Float(d.tx) * vw,
            Float(d.b) * vh / Float(width), Float(d.d) * vh / Float(height), Float(d.ty) * vh,
        ]
        return FrameSnapshot(width: width, height: height, lens: lens, position: position, rotation: rotation,
                             timestamp: frame.timestamp, toView: toView, groundY: groundY, plan: plan, input: input,
                             pixelBuffer: image)
    }

    /// The strip the model reads, cut straight from the camera's YCbCr image (full range): nearest pixel, to RGB.
    private static func cutStrip(_ image: CVPixelBuffer, plan: StripPlan, width: Int, height: Int) -> [Float]? {
        CVPixelBufferLockBaseAddress(image, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(image, .readOnly) }
        guard let yBase = CVPixelBufferGetBaseAddressOfPlane(image, 0),
              let cBase = CVPixelBufferGetBaseAddressOfPlane(image, 1) else { return nil }
        let yRow = CVPixelBufferGetBytesPerRowOfPlane(image, 0)
        let cRow = CVPixelBufferGetBytesPerRowOfPlane(image, 1)
        let yPlane = yBase.assumingMemoryBound(to: UInt8.self)
        let cPlane = cBase.assumingMemoryBound(to: UInt8.self)
        return TrunkAnalyzer.cutStrip(plan: plan, width: width, height: height) { sx, sy in
            let yy = Float(yPlane[sy * yRow + sx])
            let c = (sy / 2) * cRow + (sx / 2) * 2
            let cb = Float(cPlane[c]) - 128
            let cr = Float(cPlane[c + 1]) - 128
            return (min(max((yy + 1.402 * cr).rounded(), 0), 255),
                    min(max((yy - 0.344 * cb - 0.714 * cr).rounded(), 0), 255),
                    min(max((yy + 1.772 * cb).rounded(), 0), 255))
        }
    }

    // MARK: - Saving

    /// Starts saving; false (with a message) if there is no measurement any more, e.g. after a tracking loss.
    @discardableResult
    func saveTree(note: String, species: String, tapeCm: Double, auto: Bool = false) -> Bool {
        let chosen = auto ? state.lastGoodFit : (dialogFit ?? state.lastGoodFit)
        guard let fit = chosen, !saving else { return false }
        saving = true
        let gps = location.recent
        let breastHeight = settings.breastHeight
        // a photo for the list if no photo was kept while walking
        let fallback = state.keyframes == 0 ? sceneView.session.currentFrame.flatMap { photoMaker.upright($0.capturedImage) } : nil
        work.async {  // the fit, the frame log, the walk-around lines and the kept photos belong to this queue
            let bundle = self.tracker.saveBundle(fit)
            let dbh = 200 * fit.r  // every saved number comes from this one fit
            let rec = TreeRecord(
                time: "", dbhCm: dbh, fitRmsCm: fit.rmsCm, distanceM: bundle.distanceM, places: fit.used,
                spanDeg: fit.spanDeg, quickDbhCm: Double.nan, lat: gps?.latitude, lon: gps?.longitude, note: note,
                photo: "", log: "", capture: "", species: species, tapeCm: tapeCm, breastHeightM: breastHeight,
                groundFound: !bundle.groundY.isNaN)
            let middle = bundle.photos.isEmpty ? nil : bundle.photos[bundle.photos.count / 2]
            let photo = middle.flatMap { self.photoMaker.upright(jpeg: $0.jpeg) } ?? fallback
            var message: String
            do {
                try self.store.save(rec, photo: photo, log: bundle.log, photos: bundle.photos,
                                    centre: [fit.cx, fit.cz], radiusM: fit.r, groundY: bundle.groundY)
                message = String(format: "%@: DBH %.1f cm, %d photos", auto ? "Auto-saved" : "Saved", dbh, bundle.photos.count)
            } catch {
                message = "Save failed: \(error.localizedDescription)"
            }
            DispatchQueue.main.async {
                self.notice = message
                self.buzz(.medium)
            }
            self.tracker.reset()  // the next tree starts from nothing
            DispatchQueue.main.async {
                var fresh = MeasureState()
                fresh.status = self.state.status
                self.state = fresh
                self.thumbs = []
                self.saving = false
                self.distanceHint = Double.nan
            }
        }
        return true
    }

    // MARK: - Test on Orb's trees

    /// Runs the test on Orb's trees on the analysis queue (the model belongs to it). onEach and onDone are called on
    /// the main thread; onDone gets an error text, or nil when all trees were measured.
    func runOrbTest(root: URL, onEach: @escaping (Int, Int, OrbReplay.TreeResult) -> Void,
                    onDone: @escaping (String?) -> Void) {
        let breastHeight = settings.breastHeight
        work.async {
            guard let analyzer = self.analyzer else {
                DispatchQueue.main.async { onDone(self.modelProblem ?? "The trunk model did not load") }
                return
            }
            do {
                try OrbReplay(root: root, analyzer: analyzer).run(breastHeight: breastHeight) { i, n, r in
                    DispatchQueue.main.async { onEach(i, n, r) }
                }
                DispatchQueue.main.async { onDone(nil) }
            } catch {
                DispatchQueue.main.async { onDone("Failed: \(error.localizedDescription)") }
            }
        }
    }

    // MARK: - Helpers

    private func buzz(_ style: UIImpactFeedbackGenerator.FeedbackStyle) {
        guard settings.vibrate else { return }
        UIImpactFeedbackGenerator(style: style).impactOccurred()
    }

    private func buzzSuccess() {
        guard settings.vibrate else { return }
        UINotificationFeedbackGenerator().notificationOccurred(.success)
    }

    private static func describe(_ state: ARCamera.TrackingState) -> String {
        switch state {
        case .normal:
            return "Tracking OK"
        case .notAvailable:
            return "Starting tracking: slide the phone slowly sideways"
        case .limited(let reason):
            switch reason {
            case .initializing: return "Starting tracking: slide the phone slowly sideways"
            case .excessiveMotion: return "Moving too fast: move slower"
            case .insufficientFeatures: return "Too little detail or light: point at a busy scene (bark, ground, plants)"
            case .relocalizing: return "Finding its place again: hold the phone still"
            @unknown default: return "Tracking limited"
            }
        }
    }
}

/// JPEGs of the camera image: the kept photos as the camera gives them (sideways), small upright thumbnails, and the
/// upright photo for the list of trees.
final class PhotoMaker: KeyFrameMaking {
    private let context = CIContext()

    func keyFrame(_ s: FrameSnapshot) -> (frame: KeyFrame, thumbnail: UIImage?)? {
        guard let buffer = s.pixelBuffer else { return nil }
        let image = CIImage(cvPixelBuffer: buffer)
        guard let jpeg = jpeg(image, quality: 0.9) else { return nil }
        let frame = KeyFrame(jpeg: jpeg, width: s.width, height: s.height, lens: s.lens, position: s.position,
                             rotation: s.rotation, timestamp: s.timestamp)
        let scale = 120 / CGFloat(max(s.width, s.height))
        let small = image.transformed(by: CGAffineTransform(scaleX: scale, y: scale)).oriented(.right)
        let thumb = context.createCGImage(small, from: small.extent).map { UIImage(cgImage: $0) }
        return (frame, thumb)
    }

    /// The camera image turned upright (the camera stores it sideways).
    func upright(_ buffer: CVPixelBuffer) -> Data? {
        jpeg(CIImage(cvPixelBuffer: buffer).oriented(.right), quality: 0.9)
    }

    func upright(jpeg data: Data) -> Data? {
        guard let image = CIImage(data: data) else { return nil }
        return jpeg(image.oriented(.right), quality: 0.9)
    }

    private func jpeg(_ image: CIImage, quality: CGFloat) -> Data? {
        guard let space = CGColorSpace(name: CGColorSpace.sRGB) else { return nil }
        return context.jpegRepresentation(of: image, colorSpace: space,
                                          options: [kCGImageDestinationLossyCompressionQuality as CIImageRepresentationOption: quality])
    }
}
