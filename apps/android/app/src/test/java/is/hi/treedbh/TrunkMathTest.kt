package `is`.hi.treedbh

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test
import kotlin.math.asin
import kotlin.math.sqrt

class TrunkMathTest {
    private val lens = TrunkMath.Lens(500f, 500f, 320f, 240f)

    @Test
    fun aTrunkSeenFromAKnownDistanceGivesItsDbh() {
        // a 20 cm trunk whose centre is 1.0 m straight ahead: its edges are seen at +- asin(0.1)
        val half = asin(0.1)
        val v1 = 240f - (500 * kotlin.math.tan(half)).toFloat()
        val v2 = 240f + (500 * kotlin.math.tan(half)).toFloat()
        val angle = TrunkMath.angleBetween(lens, 320f, v1, 320f, v2)
        assertEquals(2 * half, angle, 1e-4)
        val (dbh, centre) = TrunkMath.dbhFromAngle(angle, frontRange = 1.0 - 0.1)  // front of the trunk at 0.9 m
        assertEquals(0.20, dbh, 1e-3)
        assertEquals(1.0, centre, 1e-3)
    }

    @Test
    fun trunkRunFindsTheStretchAtBreastHeightAndRejectsCutTrunks() {
        val h = 10; val w = 3
        val mask = BooleanArray(h * w)
        for (r in 2..4) mask[r * w + 1] = true     // a branch
        for (r in 6..8) mask[r * w + 1] = true     // the trunk, nearest row 7
        assertEquals(6 to 9, TrunkMath.trunkRun(mask, h, w, 1, 7))
        for (r in 0..9) mask[r * w + 2] = true     // fills the whole column: edges not visible
        assertNull(TrunkMath.trunkRun(mask, h, w, 2, 5))
    }

    @Test
    fun rayLengthAndSpread() {
        assertEquals(1.0, TrunkMath.rayLength(lens, 320f, 240f), 1e-9)
        assertEquals(sqrt(1.0 + 0.04), TrunkMath.rayLength(lens, 420f, 240f), 1e-6)
        assertEquals(20.0, TrunkMath.median(listOf(19.0, 20.0, 25.0)), 1e-9)
        assertEquals(1.0, TrunkMath.halfIqr(listOf(18.0, 19.0, 20.0, 21.0, 22.0)), 1e-9)
    }
}

class WalkAroundTest {
    /** Exact edge directions from a camera at (px, pz) to a circle (cx, cz, r), seen from above. */
    private fun view(px: Double, pz: Double, cx: Double, cz: Double, r: Double, turnDeg: Double = 0.0): TrunkMath.View2D {
        val dx = cx - px; val dz = cz - pz
        val d = kotlin.math.hypot(dx, dz)
        val base = kotlin.math.atan2(dz, dx) + Math.toRadians(turnDeg)
        val half = kotlin.math.asin(r / d)
        fun dir(a: Double) = doubleArrayOf(kotlin.math.cos(a), kotlin.math.sin(a))
        return TrunkMath.View2D(px, pz, dir(base - half), dir(base + half))
    }

    private fun around(cx: Double, cz: Double, r: Double, dist: Double, fromDeg: Double, toDeg: Double, n: Int) =
        (0 until n).map { i ->
            val a = Math.toRadians(fromDeg + (toDeg - fromDeg) * i / (n - 1))
            view(cx + dist * kotlin.math.cos(a), cz + dist * kotlin.math.sin(a), cx, cz, r)
        }

    @Test
    fun aQuarterCircleAroundA20cmTrunkGives20cm() {
        val fit = TrunkMath.fitCircle(around(0.3, -1.0, 0.10, 0.8, 0.0, 90.0, 12))!!
        assertEquals(0.10, fit.r, 1e-6)
        assertEquals(0.3, fit.cx, 1e-6)
        assertEquals(-1.0, fit.cz, 1e-6)
        assertEquals(90.0, fit.spanDeg, 1e-6)
    }

    @Test
    fun aBadPhotoIsDropped() {
        val views = around(0.0, 0.0, 0.15, 1.0, 10.0, 50.0, 10) + view(1.0, 0.2, 0.0, 0.0, 0.40)  // one far too wide
        val fit = TrunkMath.fitCircle(views)!!
        assertEquals(0.15, fit.r, 1e-3)
        assertEquals(10, fit.used)
    }

    @Test
    fun smallPoseErrorsGiveASmallDbhError() {
        val rnd = java.util.Random(1)
        val views = around(0.0, 0.0, 0.12, 0.7, 0.0, 40.0, 20).map {
            view(it.px, it.pz, 0.0, 0.0, 0.12, turnDeg = rnd.nextGaussian() * 0.5)  // half a degree of heading noise
        }
        val fit = TrunkMath.fitCircle(views, maxMissM = 0.05)!!
        assertEquals(24.0, 200 * fit.r, 1.0)  // DBH within 1 cm
    }

    @Test
    fun cameraRaysAndCoverage() {
        val ahead = TrunkMath.worldRay(TrunkMath.Lens(500f, 500f, 320f, 240f), floatArrayOf(0f, 0f, 0f, 1f), 320f, 240f)
        assertEquals(0.0, ahead[0], 1e-9); assertEquals(0.0, ahead[1], 1e-9); assertEquals(-1.0, ahead[2], 1e-9)
        // turned 90 degrees about the vertical (y) axis: forward (-z) becomes -x
        val q = floatArrayOf(0f, kotlin.math.sin(Math.PI / 4).toFloat(), 0f, kotlin.math.cos(Math.PI / 4).toFloat())
        val turned = TrunkMath.worldRay(TrunkMath.Lens(500f, 500f, 320f, 240f), q, 320f, 240f)
        assertEquals(-1.0, turned[0], 1e-6); assertEquals(0.0, turned[2], 1e-6)
        assertEquals(40.0, TrunkMath.angularSpan(listOf(350.0, 10.0, 30.0)), 1e-9)
    }
}

class BreastHeightTest {
    private val lens = TrunkMath.Lens(500f, 500f, 320f, 240f)
    // a phone held upright, looking along world -z: the sideways image's +x is world up, so the camera is
    // rolled 90 degrees about its viewing axis (camera +x = world +y)
    private val q = floatArrayOf(0f, 0f, kotlin.math.sin(Math.PI / 4).toFloat(), kotlin.math.cos(Math.PI / 4).toFloat())

    @Test
    fun phoneHeldAtBreastHeightLooksAtTheCentreColumn() {
        val u = TrunkMath.breastColumn(lens, q, floatArrayOf(0f, 1.3f, 0f), groundY = 0.0, distance = 1.0)!!
        assertEquals(320f, u, 1e-3f)
    }

    @Test
    fun phoneHeldHigherLooksBelowTheCentre() {
        // phone at 1.5 m, trunk 1 m away: breast height is 0.2 m lower, 0.2 * 500 = 100 px to camera -x (world down)
        val u = TrunkMath.breastColumn(lens, q, floatArrayOf(0f, 1.5f, 0f), groundY = 0.0, distance = 1.0)!!
        assertEquals(220f, u, 1e-2f)
    }
}

class FullChainTest {
    private val lens = TrunkMath.Lens(490f, 490f, 320f, 240f)

    @Test
    fun offCentreRaysPointTheRightWay() {
        val id = floatArrayOf(0f, 0f, 0f, 1f)
        val right = TrunkMath.worldRay(lens, id, 420f, 240f)   // image right is camera +x
        val down = TrunkMath.worldRay(lens, id, 320f, 340f)    // image down is camera -y
        assertEquals(true, right[0] > 0); assertEquals(0.0, right[1], 1e-9)
        assertEquals(true, down[1] < 0); assertEquals(0.0, down[0], 1e-9)
    }

    /** Quaternion (x, y, z, w) of a phone held upright, looking horizontally towards `yaw` (radians, from -z). */
    private fun uprightPhone(yaw: Double): FloatArray {
        // roll 90 degrees about the viewing axis (sideways sensor: image x = world up), then turn about world y
        val roll = doubleArrayOf(0.0, 0.0, kotlin.math.sin(Math.PI / 4), kotlin.math.cos(Math.PI / 4))
        val turn = doubleArrayOf(0.0, kotlin.math.sin(yaw / 2), 0.0, kotlin.math.cos(yaw / 2))
        // q = turn * roll (apply roll first)
        val (ax, ay, az, aw) = turn.toList(); val (bx, by, bz, bw) = roll.toList()
        return floatArrayOf((aw * bx + ax * bw + ay * bz - az * by).toFloat(), (aw * by - ax * bz + ay * bw + az * bx).toFloat(),
            (aw * bz + ax * by - ay * bx + az * bw).toFloat(), (aw * bw - ax * bx - ay * by - az * bz).toFloat())
    }

    /** Projects a world point into the sideways CPU image of a camera (pose = q, position cam). */
    private fun project(q: FloatArray, cam: DoubleArray, p: DoubleArray): Pair<Float, Float> {
        val c = TrunkMath.rotate(floatArrayOf(-q[0], -q[1], -q[2], q[3]), doubleArrayOf(p[0] - cam[0], p[1] - cam[1], p[2] - cam[2]))
        return (lens.cx + lens.fx * c[0] / -c[2]).toFloat() to (lens.cy - lens.fy * c[1] / -c[2]).toFloat()
    }

    @Test
    fun pixelsToRaysToCircleGivesTheTrunk() {
        val cx = 0.4; val cz = -1.2; val r = 0.12       // a 24 cm trunk
        val views = (0 until 12).map { i ->
            val a = Math.toRadians(60.0 + 4.0 * i)       // places on a 44 degree arc, 0.9 m from the centre
            val cam = doubleArrayOf(cx + 0.9 * kotlin.math.cos(a), 1.3, cz + 0.9 * kotlin.math.sin(a))
            val yaw = kotlin.math.atan2(-(cx - cam[0]), -(cz - cam[2]))  // look at the trunk
            val q = uprightPhone(yaw)
            // the two tangent points of the trunk seen from this place, at breast height
            val d = kotlin.math.hypot(cx - cam[0], cz - cam[2]); val half = kotlin.math.asin(r / d)
            val base = kotlin.math.atan2(cz - cam[2], cx - cam[0])
            val pix = listOf(base - half, base + half).map { b ->
                val t = kotlin.math.sqrt(d * d - r * r)
                project(q, cam, doubleArrayOf(cam[0] + t * kotlin.math.cos(b), 1.3, cam[2] + t * kotlin.math.sin(b)))
            }
            val r1 = TrunkMath.worldRay(lens, q, pix[0].first, pix[0].second)
            val r2 = TrunkMath.worldRay(lens, q, pix[1].first, pix[1].second)
            TrunkMath.View2D(cam[0], cam[2], doubleArrayOf(r1[0], r1[2]), doubleArrayOf(r2[0], r2[2]))
        }
        val fit = TrunkMath.fitCircle(views)!!
        assertEquals(24.0, 200 * fit.r, 0.05)
        assertEquals(cx, fit.cx, 1e-3); assertEquals(cz, fit.cz, 1e-3)
        assertEquals(44.0, fit.spanDeg, 0.5)
    }

    @Test
    fun badInputGivesNoCircle() {
        val same = List(6) { TrunkMath.View2D(0.0, 0.0, doubleArrayOf(1.0, 0.1), doubleArrayOf(1.0, -0.1)) }
        assertNull(TrunkMath.fitCircle(same.map { it.copy(d1 = doubleArrayOf(Double.NaN, 0.0)) }))
    }
}

class SubPixelTest {
    @Test
    fun edgesFallBetweenPixelsWhereTheScoreCrossesZero() {
        // one column, rows 0..5: scores -3, -1, +1, +3, +1, -1 -> trunk rows 2..4 (run 2 until 5)
        val logits = floatArrayOf(-3f, -1f, 1f, 3f, 1f, -1f)
        val (top, bottom) = TrunkMath.subPixelRun(logits, 1, 0, 2 to 5)
        assertEquals(2.0, top, 1e-9)     // halfway between row centres 1.5 and 2.5
        assertEquals(5.0, bottom, 1e-9)  // halfway between row centres 4.5 and 5.5
        val runs = listOf(2.0 to 5.0, 2.1 to 5.1, 1.9 to 4.9, 12.0 to 16.0)  // the last is a branch
        assertEquals(3, TrunkMath.consistentRuns(runs, 4.0).size)
    }
}

class CapturePhotosTest {
    @Test
    fun sevenPhotosSpreadEvenlyOverTheWalk() {
        // 31 photos every 3 degrees from 170 to 260 degrees (across the 180 line): pick 7, 15 degrees apart
        val bearings = (0..30).map { 170.0 + 3 * it }
        val picks = TrunkMath.spreadPicks(bearings, 7)
        assertEquals(listOf(0, 5, 10, 15, 20, 25, 30), picks)
    }

    @Test
    fun walkAcrossZeroDegreesStaysInWalkingOrder() {
        val bearings = listOf(350.0, 355.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0)
        val picks = TrunkMath.spreadPicks(bearings, 3)
        assertEquals(listOf(0, 4, 8), picks)  // 350, 10, 30
    }

    @Test
    fun fewerPhotosThanWantedKeepsThemAll() {
        assertEquals(listOf(0, 1), TrunkMath.spreadPicks(listOf(40.0, 10.0), 7))  // in the order taken
        assertEquals(emptyList<Int>(), TrunkMath.spreadPicks(emptyList(), 7))
    }

    @Test
    fun tapeValueAndOrbPositionFormat() {
        assertEquals(23.5, TreeStore.tapeCm("Birch, tape 23,5 cm")!!, 1e-9)
        assertNull(TreeStore.tapeCm("no tape here"))
        assertEquals("X=1.00000 Y=-0.50000 Z=2.25000", TreeStore.xyz(1.0, -0.5, 2.25))
    }
}

class CapturePhotosClockwiseTest {
    @Test
    fun clockwiseWalkKeepsTimeOrder() {
        // walking the other way: bearings fall over time, the photos still come back in the order they were taken
        val bearings = (0..30).map { 260.0 - 3 * it }
        assertEquals(listOf(0, 5, 10, 15, 20, 25, 30), TrunkMath.spreadPicks(bearings, 7))
    }
}

class RobustFitTest {
    private fun view(px: Double, pz: Double, cx: Double, cz: Double, r: Double): TrunkMath.View2D {
        val dx = cx - px; val dz = cz - pz
        val d = kotlin.math.hypot(dx, dz)
        val base = kotlin.math.atan2(dz, dx)
        val half = kotlin.math.asin(r / d)
        fun dir(a: Double) = doubleArrayOf(kotlin.math.cos(a), kotlin.math.sin(a))
        return TrunkMath.View2D(px, pz, dir(base - half), dir(base + half))
    }

    private fun arc(cx: Double, cz: Double, r: Double, from: Double, to: Double, n: Int, shiftX: Double = 0.0) =
        (0 until n).map { i ->
            val a = Math.toRadians(from + (to - from) * i / (n - 1))
            // shiftX: ARCore came back with the world moved: the photo still shows the trunk from the true place,
            // but the camera place it reports is off by that much
            view(cx + 0.9 * kotlin.math.cos(a), cz + 0.9 * kotlin.math.sin(a), cx, cz, r).let { it.copy(px = it.px + shiftX) }
        }

    @Test
    fun placesAfterAJumpAreOutvoted() {
        // a 30 cm trunk: 30 good places over 70 degrees, then 12 places after a 25 cm world jump
        val good = arc(0.0, 0.0, 0.15, 0.0, 70.0, 30)
        val shifted = arc(0.0, 0.0, 0.15, 70.0, 100.0, 12, shiftX = 0.25)
        val fit = TrunkMath.fitCircleRobust(good + shifted)!!
        assertEquals(30.0, 200 * fit.r, 0.1)
        assertEquals(0.0, fit.cx, 1e-3)
        assertEquals(true, fit.inliers.all { it < 30 })
        assertEquals(70.0, fit.spanDeg, 0.5)
    }

    @Test
    fun cleanWalkGivesTheSameAsThePlainFit() {
        val views = arc(0.4, -1.2, 0.12, 60.0, 120.0, 20)
        val robust = TrunkMath.fitCircleRobust(views)!!
        assertEquals(24.0, 200 * robust.r, 0.05)
        assertEquals(20, robust.used)
    }
}

class TreeQualityTest {
    @Test
    fun qualityFollowsTheWalkTheFitAndTheGround() {
        assertEquals("Good", TreeRecord.qualityOf(70.0, 0.6, true))
        assertEquals("OK", TreeRecord.qualityOf(70.0, 0.6, false))   // breast height not from the ground
        assertEquals("OK", TreeRecord.qualityOf(40.0, 0.4, true))
        assertEquals("OK", TreeRecord.qualityOf(80.0, 2.0, true))     // loose fit
        assertEquals("Check", TreeRecord.qualityOf(20.0, 0.3, true))
        assertEquals("Check", TreeRecord.qualityOf(Double.NaN, 0.3, true))
    }

    @Test
    fun typedNumbersAndSafeText() {
        assertEquals(23.5, TreeStore.parseNumber(" 23,5 "), 1e-9)
        assertEquals(true, TreeStore.parseNumber("").isNaN())
        assertEquals("Birch; tall", TreeStore.safe("Birch, tall"))
        assertEquals("'=1+1", TreeStore.safe("=1+1"))
    }
}
