package `is`.hi.treedbh

import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * The geometry of a measurement, the same as the project's Python scripts (scripts/mask_geometry.py): the trunk's two
 * edges at breast height in each photo, with the camera position, give two lines that touch the trunk circle; the
 * circle fitted to the lines of many photos gives the DBH and the trunk centre. No depth is used.
 * dbhFromAngle is the one-photo formula for a known distance (the project's known-distance check).
 */
object TrunkMath {

    /** Camera lens numbers of the photo the mask comes from (pixels). */
    data class Lens(val fx: Float, val fy: Float, val cx: Float, val cy: Float)

    /**
     * The trunk's edges straight across it, in one column of a sideways mask (trunk lying across the photo):
     * the stretch of trunk pixels that contains `nearRow`, else the nearest one. Returns (top, bottom) rows,
     * bottom exclusive, or null if there is no trunk or it touches the photo's edge (trunk edge not visible).
     */
    fun trunkRun(mask: BooleanArray, height: Int, width: Int, column: Int, nearRow: Int): Pair<Int, Int>? {
        var best: Pair<Int, Int>? = null
        var bestGap = Int.MAX_VALUE
        var r = 0
        while (r < height) {
            if (!mask[r * width + column]) { r++; continue }
            val start = r
            while (r < height && mask[r * width + column]) r++
            val gap = when {
                nearRow in start until r -> 0
                nearRow < start -> start - nearRow
                else -> nearRow - (r - 1)
            }
            if (gap < bestGap) { bestGap = gap; best = start to r }
        }
        val run = best ?: return null
        if (run.first == 0 || run.second == height) return null
        return run
    }

    /**
     * The trunk's edges to a fraction of a pixel: where the model's score crosses 0 (50 percent) between the last
     * pixel outside and the first pixel inside the run (pixel centres at i + 0.5). Returns (top, bottom) positions.
     */
    fun subPixelRun(logits: FloatArray, width: Int, column: Int, run: Pair<Int, Int>): Pair<Double, Double> {
        fun cross(outRow: Int, inRow: Int): Double {
            val lo = logits[outRow * width + column].toDouble()
            val li = logits[inRow * width + column].toDouble()
            val f = if (li - lo != 0.0) (-lo / (li - lo)).coerceIn(0.0, 1.0) else 0.5
            return outRow + 0.5 + f * (inRow - outRow)
        }
        val (top, bottom) = run  // run rows top until bottom; the caller made sure top > 0 and bottom < height
        return cross(top - 1, top) to cross(bottom, bottom - 1)
    }

    /** Keeps the column runs whose middle is within maxOff pixels of the median middle (drops runs on a branch). */
    fun consistentRuns(runs: List<Pair<Double, Double>>, maxOff: Double): List<Pair<Double, Double>> {
        if (runs.size < 3) return runs
        val mid = median(runs.map { (it.first + it.second) / 2 })
        return runs.filter { abs((it.first + it.second) / 2 - mid) <= maxOff }
    }

    /** Angle (radians) between the rays through two pixels of the photo. */
    fun angleBetween(lens: Lens, u1: Float, v1: Float, u2: Float, v2: Float): Double {
        val a = doubleArrayOf(((u1 - lens.cx) / lens.fx).toDouble(), ((v1 - lens.cy) / lens.fy).toDouble(), 1.0)
        val b = doubleArrayOf(((u2 - lens.cx) / lens.fx).toDouble(), ((v2 - lens.cy) / lens.fy).toDouble(), 1.0)
        val dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
        val na = sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
        val nb = sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2])
        return acos((dot / (na * nb)).coerceIn(-1.0, 1.0))
    }

    /** Length of the ray through a pixel per metre of depth (depth maps hold the distance along the camera axis). */
    fun rayLength(lens: Lens, u: Float, v: Float): Double {
        val x = ((u - lens.cx) / lens.fx).toDouble()
        val y = ((v - lens.cy) / lens.fy).toDouble()
        return sqrt(x * x + y * y + 1.0)
    }

    /** DBH (metres) and distance to the trunk centre (metres) from the edge angle and the front-surface range. */
    fun dbhFromAngle(angle: Double, frontRange: Double): Pair<Double, Double> {
        val half = sin(angle / 2)
        val centre = frontRange / (1 - half)
        return 2 * centre * half to centre
    }

    fun median(values: List<Double>): Double {
        val s = values.sorted()
        val n = s.size
        return if (n % 2 == 1) s[n / 2] else (s[n / 2 - 1] + s[n / 2]) / 2
    }

    /** Half the spread between the 25% and 75% points: how much the last measurements disagree. */
    fun halfIqr(values: List<Double>): Double {
        if (values.size < 4) return Double.NaN
        val s = values.sorted()
        val q = { p: Double -> s[((s.size - 1) * p).toInt()] }
        return abs(q(0.75) - q(0.25)) / 2
    }

    /** Rotates a vector by a unit quaternion (x, y, z, w). */
    fun rotate(q: FloatArray, v: DoubleArray): DoubleArray {
        val (x, y, z, w) = q.map { it.toDouble() }
        // t = 2 * cross(q.xyz, v); v' = v + w * t + cross(q.xyz, t)
        val tx = 2 * (y * v[2] - z * v[1]); val ty = 2 * (z * v[0] - x * v[2]); val tz = 2 * (x * v[1] - y * v[0])
        return doubleArrayOf(
            v[0] + w * tx + (y * tz - z * ty),
            v[1] + w * ty + (z * tx - x * tz),
            v[2] + w * tz + (x * ty - y * tx),
        )
    }

    /**
     * World direction of the ray through a pixel of ARCore's CPU camera image, from Camera.getPose() (the
     * physical camera: image x to the right is +X, image y down is -Y, it looks along -Z).
     */
    fun worldRay(lens: Lens, q: FloatArray, u: Float, v: Float): DoubleArray =
        rotate(q, doubleArrayOf(((u - lens.cx) / lens.fx).toDouble(), (-(v - lens.cy) / lens.fy).toDouble(), -1.0))

    /** One photo seen from above: the camera position and the two trunk-edge directions on the ground plane (x, z). */
    data class View2D(val px: Double, val pz: Double, val d1: DoubleArray, val d2: DoubleArray)

    data class Circle(val cx: Double, val cz: Double, val r: Double, val rmsCm: Double, val used: Int, val spanDeg: Double,
                      val inliers: List<Int> = emptyList())

    /**
     * The trunk circle from the edge lines of several photos (least squares), like fit_circle in the project's
     * scripts/mask_geometry.py: every edge line touches the circle, with the trunk on the side of the other edge.
     * Photos whose lines miss the circle by more than maxMissM are dropped one at a time. Null if it cannot be fitted.
     */
    fun fitCircle(views: List<View2D>, maxMissM: Double = 0.02, minViews: Int = 4): Circle? {
        val ok = { d: DoubleArray -> d.all { it.isFinite() } && sqrt(d[0] * d[0] + d[1] * d[1]) > 1e-6 }
        var keep = views.filter { it.px.isFinite() && it.pz.isFinite() && ok(it.d1) && ok(it.d2) }.toMutableList()
        while (keep.size >= minViews) {
            val rows = mutableListOf<DoubleArray>()  // nx, nz, -side, rhs
            for (v in keep) {
                val (a, b) = unit(v.d1) to unit(v.d2)
                for ((d, other) in listOf(a to b, b to a)) {
                    val n = doubleArrayOf(-d[1], d[0])
                    val side = if (n[0] * other[0] + n[1] * other[1] >= 0) 1.0 else -1.0
                    rows += doubleArrayOf(n[0], n[1], -side, n[0] * v.px + n[1] * v.pz)
                }
            }
            val sol = solve3(rows)?.takeIf { x -> x.all { it.isFinite() } } ?: return null
            val miss = rows.map { abs(it[0] * sol[0] + it[1] * sol[1] + it[2] * sol[2] - it[3]) }
            val perView = keep.indices.map { maxOf(miss[2 * it], miss[2 * it + 1]) }
            val worst = perView.indices.maxByOrNull { perView[it] }!!
            if (perView[worst] > maxMissM && keep.size > minViews) { keep.removeAt(worst); continue }
            if (sol[2] <= 0) return null
            val bearings = keep.map { Math.toDegrees(kotlin.math.atan2(it.pz - sol[1], it.px - sol[0])) }
            return Circle(sol[0], sol[1], sol[2], 100 * sqrt(miss.map { it * it }.average()), keep.size, angularSpan(bearings))
        }
        return null
    }

    /** How far a photo's two edge lines miss the circle (m): the larger of the two. */
    fun lineMiss(v: View2D, c: Circle): Double {
        fun miss(d: DoubleArray): Double {
            val n = sqrt(d[0] * d[0] + d[1] * d[1])
            val dist = abs(d[0] * (c.cz - v.pz) - d[1] * (c.cx - v.px)) / n  // centre to the line
            return abs(dist - c.r)
        }
        return maxOf(miss(v.d1), miss(v.d2))
    }

    /**
     * The circle most places agree on (RANSAC). ARCore sometimes loses its place for a moment and comes back with the
     * world shifted, so places from before and after such a jump do not fit one circle. Many small groups of 4 places
     * are fitted; the circle that the most places agree with (lines within tolM) wins and is fitted again to those
     * places only. Fixed seed: the same places always give the same circle.
     */
    fun fitCircleRobust(views: List<View2D>, tolM: Double = 0.015, iterations: Int = 150, minInliers: Int = 6,
                        seed: Long = 1L): Circle? {
        if (views.size < minInliers) return null
        val rnd = java.util.Random(seed)
        var best: List<Int> = emptyList()
        var bestRms = Double.MAX_VALUE
        repeat(iterations) {
            val pick = HashSet<Int>()
            while (pick.size < 4) pick += rnd.nextInt(views.size)
            val c = fitCircle(pick.map { views[it] }, maxMissM = Double.MAX_VALUE, minViews = 4) ?: return@repeat
            if (c.r !in 0.005..0.75) return@repeat
            val miss = views.map { lineMiss(it, c) }
            val inl = views.indices.filter { miss[it] <= tolM }
            val rms = if (inl.isEmpty()) Double.MAX_VALUE else sqrt(inl.map { miss[it] * miss[it] }.average())
            if (inl.size > best.size || (inl.size == best.size && rms < bestRms)) { best = inl; bestRms = rms }
        }
        if (best.size < minInliers) return null
        val fit = fitCircle(best.map { views[it] }, maxMissM = tolM, minViews = minInliers) ?: return null
        return fit.copy(inliers = best)
    }

    /** The smallest arc (degrees) that holds all the bearings. */
    fun angularSpan(bearings: List<Double>): Double {
        if (bearings.size < 2) return 0.0
        val s = bearings.map { ((it % 360) + 360) % 360 }.sorted()
        var biggestGap = 360 - (s.last() - s.first())
        for (i in 1 until s.size) biggestGap = maxOf(biggestGap, s[i] - s[i - 1])
        return 360 - biggestGap
    }

    /**
     * Which n of the photos to keep, spread evenly over the arc walked around the trunk (like Orb's 7 photos per
     * tree): bearings are the directions (degrees) from the trunk centre to where each photo was taken, in the order
     * they were taken. Returns the chosen indices in that order (time), all of them if there are n or fewer.
     */
    fun spreadPicks(bearings: List<Double>, n: Int): List<Int> {
        if (bearings.isEmpty() || n <= 0) return emptyList()
        val b = bearings.map { ((it % 360) + 360) % 360 }
        // the arc starts just after the biggest gap between neighbouring bearings
        val s = b.sorted()
        var start = s.first()
        var biggestGap = 360 - (s.last() - s.first())
        for (i in 1 until s.size) if (s[i] - s[i - 1] > biggestGap) { biggestGap = s[i] - s[i - 1]; start = s[i] }
        val rel = b.map { ((it - start) % 360 + 360) % 360 }
        val order = rel.indices.sortedBy { rel[it] }
        if (b.size <= n) return b.indices.toList()
        val span = 360 - biggestGap
        val picked = LinkedHashSet<Int>()
        for (k in 0 until n) {
            val target = if (n == 1) span / 2 else span * k / (n - 1)
            order.filter { it !in picked }.minByOrNull { abs(rel[it] - target) }?.let { picked += it }
        }
        return picked.sorted()
    }

    private fun unit(d: DoubleArray): DoubleArray { val n = sqrt(d[0] * d[0] + d[1] * d[1]); return doubleArrayOf(d[0] / n, d[1] / n) }

    /** Least squares for 3 unknowns: solves (A^T A) x = A^T b by Cramer's rule. Rows are (a1, a2, a3, b). */
    private fun solve3(rows: List<DoubleArray>): DoubleArray? {
        val m = Array(3) { DoubleArray(3) }; val r = DoubleArray(3)
        for (row in rows) for (i in 0..2) { r[i] += row[i] * row[3]; for (j in 0..2) m[i][j] += row[i] * row[j] }
        fun det(a: Array<DoubleArray>) = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) -
            a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0]) + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
        val d = det(m)
        if (abs(d) < 1e-12) return null
        return DoubleArray(3) { k -> det(Array(3) { i -> DoubleArray(3) { j -> if (j == k) r[i] else m[i][j] } }) / d }
    }

    /**
     * The image column at breast height: where a point 1.3 m above the ground, straight ahead at the trunk's
     * horizontal distance, lands in the sideways CPU image (image x runs up and down the world when the phone is held
     * upright). groundY = height of the ground plane, distance = horizontal distance to the trunk (m). Null if the
     * point is behind the camera.
     */
    fun breastColumn(lens: Lens, q: FloatArray, camPos: FloatArray, groundY: Double, distance: Double,
                     breastHeight: Double = 1.3): Float? {
        val f = rotate(q, doubleArrayOf(0.0, 0.0, -1.0))
        val h = sqrt(f[0] * f[0] + f[2] * f[2])
        if (h < 1e-6) return null
        val w = doubleArrayOf(camPos[0] + distance * f[0] / h, groundY + breastHeight, camPos[2] + distance * f[2] / h)
        val inv = floatArrayOf(-q[0], -q[1], -q[2], q[3])
        val c = rotate(inv, doubleArrayOf(w[0] - camPos[0], w[1] - camPos[1], w[2] - camPos[2]))
        if (c[2] >= -1e-6) return null  // the camera looks along -z
        return (lens.cx + lens.fx * c[0] / -c[2]).toFloat()
    }
}
