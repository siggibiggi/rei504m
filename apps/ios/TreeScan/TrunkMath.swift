import Foundation

/// The geometry of a measurement. A line-by-line port of apps/android/.../TrunkMath.kt (rei504m main, TreeDBH 2.0),
/// which follows the project's Python scripts (scripts/mask_geometry.py): the trunk's two edges at breast height in
/// each photo, with the camera position, give two lines that touch the trunk circle; the circle fitted to the lines
/// of many photos gives the DBH and the trunk centre. No depth is used.
/// dbhFromAngle is the one-photo formula for a known distance (the project's known-distance check).
/// No iPhone code in this file: TrunkMathTests.swift checks it gives the same numbers as the Android tests.
enum TrunkMath {

    /// Camera lens numbers of the photo the mask comes from (pixels).
    struct Lens {
        let fx: Float
        let fy: Float
        let cx: Float
        let cy: Float
    }

    /// The trunk's edges straight across it, in one column of a sideways mask (trunk lying across the photo):
    /// the stretch of trunk pixels that contains `nearRow`, else the nearest one. Returns (top, bottom) rows,
    /// bottom exclusive, or nil if there is no trunk or it touches the photo's edge (trunk edge not visible).
    static func trunkRun(mask: [Bool], height: Int, width: Int, column: Int, nearRow: Int) -> (Int, Int)? {
        var best: (Int, Int)?
        var bestGap = Int.max
        var r = 0
        while r < height {
            if !mask[r * width + column] { r += 1; continue }
            let start = r
            while r < height && mask[r * width + column] { r += 1 }
            let gap: Int
            if nearRow >= start && nearRow < r {
                gap = 0
            } else if nearRow < start {
                gap = start - nearRow
            } else {
                gap = nearRow - (r - 1)
            }
            if gap < bestGap { bestGap = gap; best = (start, r) }
        }
        guard let run = best else { return nil }
        if run.0 == 0 || run.1 == height { return nil }
        return run
    }

    /// The trunk's edges to a fraction of a pixel: where the model's score crosses 0 (50 percent) between the last
    /// pixel outside and the first pixel inside the run (pixel centres at i + 0.5). Returns (top, bottom) positions.
    static func subPixelRun(logits: [Float], width: Int, column: Int, run: (Int, Int)) -> (Double, Double) {
        func cross(_ outRow: Int, _ inRow: Int) -> Double {
            let lo = Double(logits[outRow * width + column])
            let li = Double(logits[inRow * width + column])
            let f = (li - lo != 0.0) ? min(max(-lo / (li - lo), 0.0), 1.0) : 0.5
            return Double(outRow) + 0.5 + f * Double(inRow - outRow)
        }
        let (top, bottom) = run  // run rows top until bottom; the caller made sure top > 0 and bottom < height
        return (cross(top - 1, top), cross(bottom, bottom - 1))
    }

    /// Keeps the column runs whose middle is within maxOff pixels of the median middle (drops runs on a branch).
    static func consistentRuns(_ runs: [(Double, Double)], maxOff: Double) -> [(Double, Double)] {
        if runs.count < 3 { return runs }
        let mid = median(runs.map { ($0.0 + $0.1) / 2 })
        return runs.filter { abs(($0.0 + $0.1) / 2 - mid) <= maxOff }
    }

    /// Angle (radians) between the rays through two pixels of the photo.
    static func angleBetween(_ lens: Lens, _ u1: Float, _ v1: Float, _ u2: Float, _ v2: Float) -> Double {
        let a = [Double((u1 - lens.cx) / lens.fx), Double((v1 - lens.cy) / lens.fy), 1.0]
        let b = [Double((u2 - lens.cx) / lens.fx), Double((v2 - lens.cy) / lens.fy), 1.0]
        let dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
        let na = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).squareRoot()
        let nb = (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]).squareRoot()
        return acos(min(max(dot / (na * nb), -1.0), 1.0))
    }

    /// Length of the ray through a pixel per metre of depth (depth maps hold the distance along the camera axis).
    static func rayLength(_ lens: Lens, _ u: Float, _ v: Float) -> Double {
        let x = Double((u - lens.cx) / lens.fx)
        let y = Double((v - lens.cy) / lens.fy)
        return (x * x + y * y + 1.0).squareRoot()
    }

    /// DBH (metres) and distance to the trunk centre (metres) from the edge angle and the front-surface range.
    static func dbhFromAngle(_ angle: Double, frontRange: Double) -> (dbh: Double, centre: Double) {
        let half = sin(angle / 2)
        let centre = frontRange / (1 - half)
        return (2 * centre * half, centre)
    }

    static func median(_ values: [Double]) -> Double {
        let s = values.sorted()
        let n = s.count
        return n % 2 == 1 ? s[n / 2] : (s[n / 2 - 1] + s[n / 2]) / 2
    }

    /// Half the spread between the 25% and 75% points: how much the last measurements disagree.
    static func halfIqr(_ values: [Double]) -> Double {
        if values.count < 4 { return Double.nan }
        let s = values.sorted()
        func q(_ p: Double) -> Double { s[Int(Double(s.count - 1) * p)] }
        return abs(q(0.75) - q(0.25)) / 2
    }

    /// Rotates a vector by a unit quaternion (x, y, z, w).
    static func rotate(_ q: [Float], _ v: [Double]) -> [Double] {
        let x = Double(q[0]), y = Double(q[1]), z = Double(q[2]), w = Double(q[3])
        // t = 2 * cross(q.xyz, v); v' = v + w * t + cross(q.xyz, t)
        let tx = 2 * (y * v[2] - z * v[1])
        let ty = 2 * (z * v[0] - x * v[2])
        let tz = 2 * (x * v[1] - y * v[0])
        return [
            v[0] + w * tx + (y * tz - z * ty),
            v[1] + w * ty + (z * tx - x * tz),
            v[2] + w * tz + (x * ty - y * tx),
        ]
    }

    /// World direction of the ray through a pixel of the camera image, from the camera's rotation (the physical
    /// camera: image x to the right is +X, image y down is -Y, it looks along -Z). The same on ARCore and ARKit.
    static func worldRay(_ lens: Lens, _ q: [Float], _ u: Float, _ v: Float) -> [Double] {
        rotate(q, [Double((u - lens.cx) / lens.fx), Double(-(v - lens.cy) / lens.fy), -1.0])
    }

    /// One photo seen from above: the camera position and the two trunk-edge directions on the ground plane (x, z).
    struct View2D {
        var px: Double
        var pz: Double
        var d1: [Double]
        var d2: [Double]
    }

    struct Circle {
        var cx: Double
        var cz: Double
        var r: Double
        var rmsCm: Double
        var used: Int
        var spanDeg: Double
        var inliers: [Int] = []
    }

    /// The trunk circle from the edge lines of several photos (least squares), like fit_circle in the project's
    /// scripts/mask_geometry.py: every edge line touches the circle, with the trunk on the side of the other edge.
    /// Photos whose lines miss the circle by more than maxMissM are dropped one at a time. Nil if it cannot be fitted.
    static func fitCircle(_ views: [View2D], maxMissM: Double = 0.02, minViews: Int = 4) -> Circle? {
        func ok(_ d: [Double]) -> Bool {
            d.allSatisfy { $0.isFinite } && (d[0] * d[0] + d[1] * d[1]).squareRoot() > 1e-6
        }
        var keep = views.filter { $0.px.isFinite && $0.pz.isFinite && ok($0.d1) && ok($0.d2) }
        while keep.count >= minViews {
            var rows: [[Double]] = []  // nx, nz, -side, rhs
            for v in keep {
                let a = unit(v.d1)
                let b = unit(v.d2)
                for (d, other) in [(a, b), (b, a)] {
                    let n = [-d[1], d[0]]
                    let side = (n[0] * other[0] + n[1] * other[1] >= 0) ? 1.0 : -1.0
                    rows.append([n[0], n[1], -side, n[0] * v.px + n[1] * v.pz])
                }
            }
            guard let sol = solve3(rows), sol.allSatisfy({ $0.isFinite }) else { return nil }
            let miss = rows.map { abs($0[0] * sol[0] + $0[1] * sol[1] + $0[2] * sol[2] - $0[3]) }
            let perView = keep.indices.map { max(miss[2 * $0], miss[2 * $0 + 1]) }
            var worst = 0
            for i in perView.indices where perView[i] > perView[worst] { worst = i }
            if perView[worst] > maxMissM && keep.count > minViews {
                keep.remove(at: worst)
                continue
            }
            if sol[2] <= 0 { return nil }
            let bearings = keep.map { atan2($0.pz - sol[1], $0.px - sol[0]) * 180 / Double.pi }
            let rms = 100 * (miss.map { $0 * $0 }.reduce(0, +) / Double(miss.count)).squareRoot()
            return Circle(cx: sol[0], cz: sol[1], r: sol[2], rmsCm: rms, used: keep.count, spanDeg: angularSpan(bearings))
        }
        return nil
    }

    /// How far a photo's two edge lines miss the circle (m): the larger of the two.
    static func lineMiss(_ v: View2D, _ c: Circle) -> Double {
        func miss(_ d: [Double]) -> Double {
            let n = (d[0] * d[0] + d[1] * d[1]).squareRoot()
            let dist = abs(d[0] * (c.cz - v.pz) - d[1] * (c.cx - v.px)) / n  // centre to the line
            return abs(dist - c.r)
        }
        return max(miss(v.d1), miss(v.d2))
    }

    /// The circle most places agree on (RANSAC). Tracking sometimes loses its place for a moment and comes back with
    /// the world shifted, so places from before and after such a jump do not fit one circle. Many small groups of 4
    /// places are fitted; the circle that the most places agree with (lines within tolM) wins and is fitted again to
    /// those places only. Fixed seed, and the same random numbers as the Android app (java.util.Random): the same
    /// places always give the same circle, on both phones.
    static func fitCircleRobust(_ views: [View2D], tolM: Double = 0.015, iterations: Int = 150, minInliers: Int = 6,
                                seed: Int64 = 1) -> Circle? {
        if views.count < minInliers { return nil }
        var rnd = JavaRandom(seed: seed)
        var best: [Int] = []
        var bestRms = Double.greatestFiniteMagnitude
        for _ in 0..<iterations {
            var pick = Set<Int>()
            while pick.count < 4 { pick.insert(rnd.nextInt(Int32(views.count))) }
            // the order of the 4 does not change the least-squares circle, only the rounding
            guard let c = fitCircle(pick.sorted().map { views[$0] }, maxMissM: Double.greatestFiniteMagnitude,
                                    minViews: 4) else { continue }
            if c.r < 0.005 || c.r > 0.75 { continue }
            let miss = views.map { lineMiss($0, c) }
            let inl = views.indices.filter { miss[$0] <= tolM }
            let rms = inl.isEmpty ? Double.greatestFiniteMagnitude
                : (inl.map { miss[$0] * miss[$0] }.reduce(0, +) / Double(inl.count)).squareRoot()
            if inl.count > best.count || (inl.count == best.count && rms < bestRms) { best = inl; bestRms = rms }
        }
        if best.count < minInliers { return nil }
        guard var fit = fitCircle(best.map { views[$0] }, maxMissM: tolM, minViews: minInliers) else { return nil }
        fit.inliers = best
        return fit
    }

    /// The smallest arc (degrees) that holds all the bearings.
    static func angularSpan(_ bearings: [Double]) -> Double {
        if bearings.count < 2 { return 0.0 }
        let s = bearings.map { wrap360($0) }.sorted()
        var biggestGap = 360 - (s[s.count - 1] - s[0])
        for i in 1..<s.count { biggestGap = max(biggestGap, s[i] - s[i - 1]) }
        return 360 - biggestGap
    }

    /// Which n of the photos to keep, spread evenly over the arc walked around the trunk (like Orb's 7 photos per
    /// tree): bearings are the directions (degrees) from the trunk centre to where each photo was taken, in the order
    /// they were taken. Returns the chosen indices in that order (time), all of them if there are n or fewer.
    static func spreadPicks(_ bearings: [Double], _ n: Int) -> [Int] {
        if bearings.isEmpty || n <= 0 { return [] }
        let b = bearings.map { wrap360($0) }
        // the arc starts just after the biggest gap between neighbouring bearings
        let s = b.sorted()
        var start = s[0]
        var biggestGap = 360 - (s[s.count - 1] - s[0])
        for i in 1..<s.count where s[i] - s[i - 1] > biggestGap { biggestGap = s[i] - s[i - 1]; start = s[i] }
        let rel = b.map { wrap360($0 - start) }
        // a stable sort, as Kotlin's sortedBy: equal angles keep the order they were taken in
        let order = rel.indices.sorted { rel[$0] < rel[$1] || (rel[$0] == rel[$1] && $0 < $1) }
        if b.count <= n { return Array(b.indices) }
        let span = 360 - biggestGap
        var picked: [Int] = []
        for k in 0..<n {
            let target = n == 1 ? span / 2 : span * Double(k) / Double(n - 1)
            var bestIndex: Int?
            for i in order where !picked.contains(i) {  // the first of the nearest, as Kotlin's minByOrNull
                if bestIndex == nil || abs(rel[i] - target) < abs(rel[bestIndex!] - target) { bestIndex = i }
            }
            if let bestIndex { picked.append(bestIndex) }
        }
        return picked.sorted()
    }

    /// ((x % 360) + 360) % 360, as in Kotlin.
    private static func wrap360(_ x: Double) -> Double {
        (x.truncatingRemainder(dividingBy: 360) + 360).truncatingRemainder(dividingBy: 360)
    }

    private static func unit(_ d: [Double]) -> [Double] {
        let n = (d[0] * d[0] + d[1] * d[1]).squareRoot()
        return [d[0] / n, d[1] / n]
    }

    /// Least squares for 3 unknowns: solves (A^T A) x = A^T b by Cramer's rule. Rows are (a1, a2, a3, b).
    private static func solve3(_ rows: [[Double]]) -> [Double]? {
        var m = [[Double]](repeating: [Double](repeating: 0, count: 3), count: 3)
        var r = [Double](repeating: 0, count: 3)
        for row in rows {
            for i in 0..<3 {
                r[i] += row[i] * row[3]
                for j in 0..<3 { m[i][j] += row[i] * row[j] }
            }
        }
        func det(_ a: [[Double]]) -> Double {
            a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
                - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
                + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
        }
        let d = det(m)
        if abs(d) < 1e-12 { return nil }
        return (0..<3).map { k in
            var replaced = m
            for i in 0..<3 { replaced[i][k] = r[i] }
            return det(replaced) / d
        }
    }

    /// The image column at breast height: where a point 1.3 m above the ground, straight ahead at the trunk's
    /// horizontal distance, lands in the sideways camera image (image x runs up and down the world when the phone is
    /// held upright). groundY = height of the ground plane, distance = horizontal distance to the trunk (m). Nil if
    /// the point is behind the camera.
    static func breastColumn(_ lens: Lens, _ q: [Float], camPos: [Float], groundY: Double, distance: Double,
                             breastHeight: Double = 1.3) -> Float? {
        let f = rotate(q, [0.0, 0.0, -1.0])
        let h = (f[0] * f[0] + f[2] * f[2]).squareRoot()
        if h < 1e-6 { return nil }
        let w = [Double(camPos[0]) + distance * f[0] / h, groundY + breastHeight, Double(camPos[2]) + distance * f[2] / h]
        let inv: [Float] = [-q[0], -q[1], -q[2], q[3]]
        let c = rotate(inv, [w[0] - Double(camPos[0]), w[1] - Double(camPos[1]), w[2] - Double(camPos[2])])
        if c[2] >= -1e-6 { return nil }  // the camera looks along -z
        return Float(Double(lens.cx) + Double(lens.fx) * c[0] / -c[2])
    }
}

/// java.util.Random, bit for bit (the same 48-bit generator), so the RANSAC fit draws the same groups of places as
/// the Android app and the tests can use the same noise as the Kotlin tests.
struct JavaRandom {
    private var seed: Int64
    private var nextNextGaussian = 0.0
    private var haveNextNextGaussian = false

    private static let multiplier: Int64 = 0x5DEECE66D
    private static let mask: Int64 = (1 << 48) - 1

    init(seed: Int64) {
        self.seed = (seed ^ Self.multiplier) & Self.mask
    }

    private mutating func next(_ bits: Int) -> Int32 {
        seed = (seed &* Self.multiplier &+ 0xB) & Self.mask
        return Int32(truncatingIfNeeded: seed >> (48 - bits))
    }

    mutating func nextInt(_ bound: Int32) -> Int {
        precondition(bound > 0)
        if bound & -bound == bound {  // a power of 2
            return Int(Int32(truncatingIfNeeded: (Int64(bound) &* Int64(next(31))) >> 31))
        }
        var bits: Int32
        var val: Int32
        repeat {
            bits = next(31)
            val = bits % bound
        } while bits &- val &+ (bound &- 1) < 0
        return Int(val)
    }

    mutating func nextDouble() -> Double {
        Double((Int64(next(26)) << 27) + Int64(next(27))) * 0x1.0p-53
    }

    mutating func nextGaussian() -> Double {
        if haveNextNextGaussian {
            haveNextNextGaussian = false
            return nextNextGaussian
        }
        var v1 = 0.0, v2 = 0.0, s = 0.0
        repeat {
            v1 = 2 * nextDouble() - 1
            v2 = 2 * nextDouble() - 1
            s = v1 * v1 + v2 * v2
        } while s >= 1 || s == 0
        let m = (-2 * log(s) / s).squareRoot()
        nextNextGaussian = v2 * m
        haveNextNextGaussian = true
        return v1 * m
    }
}
