import CoreGraphics
import Foundation
import ImageIO
import UIKit

/// "Test on Orb's trees": the app's own measuring steps (TrunkAnalyzer: strip model at breast height, edge rays; the
/// circle fit of TrunkMath) run on the phone on Orb's real Haukadalur trees, with the camera positions Orb corrected
/// on 19 November 2026, and compared with Orb's measured DBH. No depth, exactly as on a live walk; only the photos and
/// camera positions come from Orb's capture instead of ARKit. A port of apps/android/.../OrbReplay.kt.
///
/// The data is Orb's and is not in git: a folder `orb_replay` with `trees.json` and the photos, the same folder as
/// the Android app's assets/orb_replay. Copy it into the app's Files folder (Finder: the iPhone, Files, TreeScan, or
/// the Files app: On My iPhone, TreeScan); no new build is needed. tools/orb_to_replay.py makes such a folder from
/// any Orb Trees.json.
/// trees.json: {"trees": [{"name", "species", "orb_dbh_cm", "ground_y", "views": [{"image", "pos": [x, y, z],
/// "q": [x, y, z, w], "fx", "fy", "cx", "cy"}]}]}, cameras in the app's convention (camera looks along -Z, image
/// x = +X, image y = -Y; quaternion camera-to-world).
final class OrbReplay {
    static let folderName = "orb_replay"

    struct TreeResult: Identifiable {
        let id = UUID()
        let name: String
        let species: String
        let orbCm: Double
        let appCm: Double
        let views: Int
        let thumb: UIImage?
        let why: String
        var errorCm: Double { appCm - orbCm }
    }

    let root: URL
    private let analyzer: TrunkAnalyzer

    init(root: URL, analyzer: TrunkAnalyzer) {
        self.root = root
        self.analyzer = analyzer
    }

    /// Where Orb's photos are: the app's Files folder (copied in without building), or inside the app if added there.
    static func findRoot() -> URL? {
        let documents = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let candidates = [documents.appendingPathComponent(folderName), Bundle.main.resourceURL?.appendingPathComponent(folderName)]
        return candidates.compactMap { $0 }.first { available($0) }
    }

    static func available(_ root: URL) -> Bool {
        FileManager.default.fileExists(atPath: root.appendingPathComponent("trees.json").path)
    }

    /// Measures every tree; onEach is called after each one (on the calling thread).
    @discardableResult
    func run(breastHeight: Double, onEach: (Int, Int, TreeResult) -> Void) throws -> [TreeResult] {
        let data = try Data(contentsOf: root.appendingPathComponent("trees.json"))
        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let trees = json["trees"] as? [[String: Any]] else {
            throw CocoaError(.fileReadCorruptFile)
        }
        var out: [TreeResult] = []
        for (i, t) in trees.enumerated() {
            let r = autoreleasepool { measure(t, breastHeight: breastHeight) }
            out.append(r)
            onEach(i + 1, trees.count, r)
        }
        return out
    }

    /// One of Orb's photos, decoded: RGBA pixels with its camera.
    private struct Photo {
        let width: Int
        let height: Int
        let rgba: [UInt8]
        let lens: TrunkMath.Lens
        let position: [Float]
        let rotation: [Float]
        let image: CGImage
    }

    private func measure(_ t: [String: Any], breastHeight: Double) -> TreeResult {
        let name = t["name"] as? String ?? "?"
        let species = t["species"] as? String ?? ""
        let orb = (t["orb_dbh_cm"] as? NSNumber)?.doubleValue ?? Double.nan
        let groundY = (t["ground_y"] as? NSNumber)?.doubleValue ?? Double.nan
        let views = t["views"] as? [[String: Any]] ?? []
        let photos: [Photo] = views.compactMap { v in
            guard let file = v["image"] as? String, let image = Self.decode(root.appendingPathComponent(file)),
                  let pos = v["pos"] as? [NSNumber], pos.count == 3, let q = v["q"] as? [NSNumber], q.count == 4,
                  let fx = v["fx"] as? NSNumber, let fy = v["fy"] as? NSNumber, let cx = v["cx"] as? NSNumber,
                  let cy = v["cy"] as? NSNumber else { return nil }
            return Photo(width: image.width, height: image.height, rgba: image.rgba,
                         lens: TrunkMath.Lens(fx: fx.floatValue, fy: fy.floatValue, cx: cx.floatValue, cy: cy.floatValue),
                         position: pos.map { $0.floatValue }, rotation: q.map { $0.floatValue }, image: image.cg)
        }
        let thumb = photos.first.map { Self.thumbnail($0.image) }
        // like a live walk: breast height first from the assumed 1 m, then from the distance the fit found
        var hint = Double.nan
        var fit: TrunkMath.Circle?
        var why = ""
        for _ in 0..<2 {
            var lines: [TrunkMath.View2D] = []
            for (k, p) in photos.enumerated() {
                let r = analyzer.analyze(snapshot(p, index: k, groundY: groundY, hint: hint, breastHeight: breastHeight))
                if r.view == nil && why.isEmpty { why = r.message }
                if let v = r.view { lines.append(v) }
            }
            fit = nil
            if lines.count >= 2, let f = TrunkMath.fitCircle(lines, maxMissM: 0.03, minViews: 2), f.r >= 0.005, f.r <= 0.75 {
                fit = f
            }
            if let f = fit {
                hint = photos.map { hypot(Double($0.position[0]) - f.cx, Double($0.position[2]) - f.cz) }
                    .reduce(0, +) / Double(photos.count)
            }
        }
        let dbh = fit.map { 200 * $0.r } ?? Double.nan
        return TreeResult(name: name, species: species, orbCm: orb, appCm: dbh, views: photos.count, thumb: thumb,
                          why: fit == nil ? (why.isEmpty ? "no circle from the photos" : why) : "")
    }

    private func snapshot(_ p: Photo, index: Int, groundY: Double, hint: Double, breastHeight: Double) -> FrameSnapshot {
        let plan = TrunkAnalyzer.plan(lens: p.lens, width: p.width, height: p.height, rotation: p.rotation,
                                      position: p.position, groundY: groundY, distanceHint: hint,
                                      breastHeight: breastHeight)
        let width = p.width
        let input = p.rgba.withUnsafeBufferPointer { px in
            TrunkAnalyzer.cutStrip(plan: plan, width: p.width, height: p.height) { x, y in
                let i = 4 * (y * width + x)
                return (Float(px[i]), Float(px[i + 1]), Float(px[i + 2]))
            }
        }
        return FrameSnapshot(width: p.width, height: p.height, lens: p.lens, position: p.position, rotation: p.rotation,
                             timestamp: Double(index), toView: [1, 0, 0, 0, 1, 0], groundY: groundY, plan: plan,
                             input: input, pixelBuffer: nil)
    }

    /// The photo's pixels as RGBA (no alpha premultiplying changes for opaque photos).
    private static func decode(_ url: URL) -> (cg: CGImage, width: Int, height: Int, rgba: [UInt8])? {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let cg = CGImageSourceCreateImageAtIndex(source, 0, nil) else { return nil }
        let w = cg.width, h = cg.height
        var px = [UInt8](repeating: 0, count: 4 * w * h)
        let ok = px.withUnsafeMutableBytes { buf -> Bool in
            guard let ctx = CGContext(data: buf.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 4 * w,
                                      space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                      bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return false }
            ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
            return true
        }
        return ok ? (cg, w, h, px) : nil
    }

    /// A small upright copy (Orb's portrait photos are stored sideways, like the phone's).
    private static func thumbnail(_ cg: CGImage) -> UIImage {
        let small = UIGraphicsImageRenderer(size: CGSize(width: 160, height: 160 * CGFloat(cg.height) / CGFloat(cg.width)))
            .image { _ in UIImage(cgImage: cg).draw(in: CGRect(x: 0, y: 0, width: 160, height: 160 * CGFloat(cg.height) / CGFloat(cg.width))) }
        guard let smallCG = small.cgImage else { return small }
        return UIImage(cgImage: smallCG, scale: small.scale, orientation: .right)
    }

    /// Median absolute error and the share within 3 cm, over the trees that got a DBH.
    static func summary(_ results: [TreeResult]) -> (n: Int, median: Double, within3: Double) {
        let errs = results.filter { !$0.appCm.isNaN }.map { abs($0.errorCm) }
        if errs.isEmpty { return (0, Double.nan, Double.nan) }
        return (errs.count, TrunkMath.median(errs), 100.0 * Double(errs.filter { $0 <= 3.0 }.count) / Double(errs.count))
    }
}
