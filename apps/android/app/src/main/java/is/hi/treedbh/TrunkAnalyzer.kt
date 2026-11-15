package `is`.hi.treedbh

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import android.media.Image
import com.google.ar.core.CameraIntrinsics
import android.util.Log
import java.nio.FloatBuffer
import kotlin.math.roundToInt

/** Everything copied out of one ARCore frame, so the frame's images can be closed straight away. */
class Snapshot(
    val width: Int, val height: Int,
    val y: ByteArray, val yRowStride: Int,
    val u: ByteArray, val v: ByteArray, val uvRowStride: Int, val uvPixelStride: Int,
    val depth: ShortArray?, val depthWidth: Int, val depthHeight: Int, val depthRowStride: Int,
    val lens: TrunkMath.Lens,
    val position: FloatArray,       // camera position in the world (m)
    val rotation: FloatArray,       // camera rotation (quaternion x, y, z, w)
    val timestampNs: Long,
    val toView: FloatArray,         // affine map image pixels -> screen pixels: x' = a x + b y + c, y' = d x + e y + f
    val groundY: Double = Double.NaN,   // height of the ground plane ARCore found (NaN: none yet)
    val toTexture: FloatArray = floatArrayOf(1f, 0f, 0f, 0f, 1f, 0f),  // affine map image pixels -> texture 0..1
    val hitPoints: FloatArray = FloatArray(0),      // screen x, y pairs where ARCore was asked for the 3D point
    val hitRangesM: DoubleArray = DoubleArray(0),   // distance camera -> ARCore's 3D point there (m, NaN: no hit)
    val depthAgeMs: Long = 0,                       // how old the depth image was (ms)
    val depthFormat: Int = 0,
) {
    companion object {
        fun from(image: Image, depth: Image?, intrinsics: CameraIntrinsics, position: FloatArray,
                 rotation: FloatArray, timestampNs: Long, toView: FloatArray, groundY: Double,
                 toTexture: FloatArray, hitPoints: FloatArray = FloatArray(0),
                 hitRangesM: DoubleArray = DoubleArray(0), depthAgeMs: Long = 0): Snapshot {
            fun bytes(p: Image.Plane): ByteArray { val b = p.buffer; b.rewind(); return ByteArray(b.remaining()).also { b.get(it) } }
            val (yP, uP, vP) = image.planes
            var depthShorts: ShortArray? = null
            var dw = 0; var dh = 0; var drs = 0
            if (depth != null) {
                val plane = depth.planes[0]
                val buf = plane.buffer.order(java.nio.ByteOrder.LITTLE_ENDIAN).asShortBuffer()
                depthShorts = ShortArray(buf.remaining()).also { buf.get(it) }
                dw = depth.width; dh = depth.height; drs = plane.rowStride / 2
            }
            val f = intrinsics.focalLength
            val c = intrinsics.principalPoint
            val dims = intrinsics.imageDimensions
            // intrinsics are for the CPU image; scale them if its size differs (it should not)
            val sx = image.width.toFloat() / dims[0]
            val sy = image.height.toFloat() / dims[1]
            return Snapshot(
                image.width, image.height, bytes(yP), yP.rowStride, bytes(uP), bytes(vP), uP.rowStride, uP.pixelStride,
                depthShorts, dw, dh, drs, TrunkMath.Lens(f[0] * sx, f[1] * sy, c[0] * sx, c[1] * sy),
                position, rotation, timestampNs, toView, groundY, toTexture, depthFormat = depth?.format ?: 0,
                hitPoints = hitPoints, hitRangesM = hitRangesM, depthAgeMs = depthAgeMs,
            )
        }
    }

    fun rgb(x: Int, y: Int): Int {
        val yy = this.y[y * yRowStride + x].toInt() and 0xff
        val i = (y / 2) * uvRowStride + (x / 2) * uvPixelStride
        val uu = (u[i].toInt() and 0xff) - 128
        val vv = (v[i].toInt() and 0xff) - 128
        val r = (yy + 1.402f * vv).roundToInt().coerceIn(0, 255)
        val g = (yy - 0.344f * uu - 0.714f * vv).roundToInt().coerceIn(0, 255)
        val b = (yy + 1.772f * uu).roundToInt().coerceIn(0, 255)
        return (0xff shl 24) or (r shl 16) or (g shl 8) or b
    }

    /**
     * Depth in millimetres at a pixel of the camera image (0 = unknown). ARCore's depth image lines up with the
     * GPU camera texture, not with the CPU image (they can be cropped differently), so the pixel goes through
     * texture coordinates first, like ARCore's own depth samples.
     */
    fun depthMm(x: Float, y: Float): Int {
        val d = depth ?: return 0
        val tx = toTexture[0] * x + toTexture[1] * y + toTexture[2]
        val ty = toTexture[3] * x + toTexture[4] * y + toTexture[5]
        if (tx !in 0f..1f || ty !in 0f..1f) return 0
        val dx = (tx * depthWidth).toInt().coerceIn(0, depthWidth - 1)
        val dy = (ty * depthHeight).toInt().coerceIn(0, depthHeight - 1)
        // DEPTH16 layout (seen on the Galaxy S24): millimetres in the low 13 bits, a confidence code in the top 3
        return d[dy * depthRowStride + dx].toInt() and 0x1fff
    }

    fun toScreen(x: Float, y: Float): Pair<Float, Float> =
        (toView[0] * x + toView[1] * y + toView[2]) to (toView[3] * x + toView[4] * y + toView[5])

    /** The photo turned upright (the camera stores it sideways), for saving. */
    fun uprightBitmap(): Bitmap {
        val px = IntArray(width * height)
        for (yy in 0 until height) for (xx in 0 until width) px[yy * width + xx] = rgb(xx, yy)
        val raw = Bitmap.createBitmap(px, width, height, Bitmap.Config.ARGB_8888)
        return Bitmap.createBitmap(raw, 0, 0, width, height, Matrix().apply { postRotate(90f) }, true)
    }
}

/** One measurement from one camera frame. */
data class Reading(
    val ok: Boolean,                                    // a DBH from this frame's depth
    val message: String,
    val dbhM: Double = Double.NaN,
    val distanceM: Double = Double.NaN,
    val edges: List<Pair<Float, Float>> = emptyList(),  // trunk edges at breast height, screen pixels
    val strip: List<Pair<Float, Float>> = emptyList(),  // corners of the strip the model looked at, screen pixels
    val maskPoints: FloatArray = FloatArray(0),         // trunk pixels the model drew (a sample), screen x, y pairs
    val view: TrunkMath.View2D? = null,                 // the two edge lines seen from above, for walk-around mode
    val modelMs: Long = 0,
    val fromGround: Boolean = false,                    // breast height placed 1.3 m above the ground (else photo centre)
)

/**
 * The trunk mask model on the phone: Siggi's light model (US22) that only looks at a strip around breast
 * height, trained on Orb's synthetic trees. Photos are scaled to the lens it was trained with (fx 320 px for a
 * 640 px wide photo), like the project's scripts do.
 */
class TrunkAnalyzer(context: Context) {
    private val env = OrtEnvironment.getEnvironment()
    private val session: OrtSession = context.assets.open(MODEL).use { it.readBytes() }.let { bytes ->
        try {  // XNNPACK: ONNX Runtime's fast backend for phone CPUs
            OrtSession.SessionOptions().use { o -> o.addXnnpack(mapOf("intra_op_num_threads" to "4")); env.createSession(bytes, o) }
        } catch (e: Exception) {
            OrtSession.SessionOptions().use { o -> o.setIntraOpNumThreads(4); env.createSession(bytes, o) }
        }
    }

    /** distanceHint: the trunk's horizontal distance from the last measurements (m), to find breast height. */
    fun analyze(s: Snapshot, distanceHint: Double = Double.NaN): Reading {
        val t0 = System.nanoTime()
        val scale = TRAINED_FX / s.lens.fx
        val scaledW = (s.width * scale).roundToInt()
        val scaledH = (s.height * scale).roundToInt()
        // breast height: 1.3 m above the ground plane when ARCore has found it and the distance is known, else the
        // photo's centre column (the phone held at chest height, looking straight ahead). The camera stores portrait
        // photos sideways, so the trunk lies across the photo and heights run along the image's x.
        val breastU = if (!s.groundY.isNaN() && distanceHint.isFinite() && distanceHint in 0.2..5.0)
            TrunkMath.breastColumn(s.lens, s.rotation, s.position, s.groundY, distanceHint) else null
        val fromGround = breastU != null && breastU * scale in (STRIP / 2f)..(scaledW - STRIP / 2f)
        val centreU = if (fromGround) breastU!! else s.lens.cx
        val c0 = ((centreU * scale).roundToInt() - STRIP / 2).coerceIn(0, scaledW - STRIP)

        val input = FloatBuffer.allocate(3 * scaledH * STRIP)
        val plane = scaledH * STRIP
        for (i in 0 until scaledH) {
            val sy = ((i + 0.5f) / scale).toInt().coerceIn(0, s.height - 1)
            for (j in 0 until STRIP) {
                val sx = ((c0 + j + 0.5f) / scale).toInt().coerceIn(0, s.width - 1)
                val p = s.rgb(sx, sy)
                val k = i * STRIP + j
                input.put(k, (((p shr 16) and 0xff) / 255f - MEAN[0]) / STD[0])
                input.put(plane + k, (((p shr 8) and 0xff) / 255f - MEAN[1]) / STD[1])
                input.put(2 * plane + k, ((p and 0xff) / 255f - MEAN[2]) / STD[2])
            }
        }
        val mask = BooleanArray(plane)
        val logits = FloatArray(plane)
        OnnxTensor.createTensor(env, input, longArrayOf(1, 3, scaledH.toLong(), STRIP.toLong())).use { t ->
            session.run(mapOf("photo" to t)).use { out ->
                (out[0] as OnnxTensor).floatBuffer.get(logits)
                for (k in 0 until plane) mask[k] = logits[k] > 0f
            }
        }
        val modelMs = (System.nanoTime() - t0) / 1_000_000

        val stripCorners = listOf(c0 to 0, c0 + STRIP to 0, c0 + STRIP to scaledH, c0 to scaledH)
            .map { (x, y) -> s.toScreen(x / scale, y / scale) }
        val pts = ArrayList<Float>()
        for (i in 0 until scaledH step 3) for (j in 0 until STRIP step 3) if (mask[i * STRIP + j]) {
            val (x, y) = s.toScreen((c0 + j) / scale, i / scale)
            pts += x; pts += y
        }
        val maskPoints = pts.toFloatArray()
        val nearRow = (s.lens.cy * scale).roundToInt()
        val runs = TrunkMath.consistentRuns((STRIP / 2 - 8..STRIP / 2 + 8).mapNotNull { col ->
            TrunkMath.trunkRun(mask, scaledH, STRIP, col, nearRow)?.let { TrunkMath.subPixelRun(logits, STRIP, col, it) }
        }, maxOff = 4.0)
        if (runs.size < 5) {
            val anyTrunk = mask.any { it }
            return Reading(false, if (anyTrunk) "Trunk edge outside the photo: step back"
                                  else "No trunk found: aim the cross at the trunk at chest height",
                strip = stripCorners, maskPoints = maskPoints, modelMs = modelMs, fromGround = fromGround)
        }
        val top = (TrunkMath.median(runs.map { it.first }) / scale).toFloat()
        val bottom = (TrunkMath.median(runs.map { it.second }) / scale).toFloat()
        val u = (c0 + STRIP / 2f) / scale
        val angle = TrunkMath.angleBetween(s.lens, u, top, u, bottom)
        if (angle > Math.toRadians(60.0)) return Reading(false, "Trunk too wide in the photo: step back",
            strip = stripCorners, maskPoints = maskPoints, modelMs = modelMs, fromGround = fromGround)
        val edges = listOf(s.toScreen(u, top), s.toScreen(u, bottom))
        // the two edge lines seen from above (y is up in ARCore's world), for walk-around mode
        val r1 = TrunkMath.worldRay(s.lens, s.rotation, u, top)
        val r2 = TrunkMath.worldRay(s.lens, s.rotation, u, bottom)
        // only when both rays are far from vertical (seen from above they need a clear direction)
        val view = if (kotlin.math.hypot(r1[0], r1[2]) > 0.3 && kotlin.math.hypot(r2[0], r2[2]) > 0.3)
            TrunkMath.View2D(s.position[0].toDouble(), s.position[2].toDouble(),
                doubleArrayOf(r1[0], r1[2]), doubleArrayOf(r2[0], r2[2])) else null

        diagnose(s, u, (top + bottom) / 2, edges)
        // first choice: ARCore's own 3D points on the trunk (hit tests), only those that fall between the edges now
        val hits = hitsOnTrunk(s, edges)
        if (hits.size >= 2) {
            val front = TrunkMath.median(hits)
            val sortedH = hits.sorted()
            if (sortedH.last() - sortedH.first() > 0.25 * front)
                return Reading(false, "Depth unsure on the trunk: move the phone slowly",
                    edges = edges, strip = stripCorners, maskPoints = maskPoints, view = view, modelMs = modelMs, fromGround = fromGround)
            val (dbh, centre) = TrunkMath.dbhFromAngle(angle.toDouble(), front)
            if (dbh > 1.5) return Reading(false, "Not a believable trunk: aim the cross at the trunk",
                edges = edges, strip = stripCorners, maskPoints = maskPoints, view = view, modelMs = modelMs, fromGround = fromGround)
            return Reading(true, "", dbh, centre, edges, stripCorners, maskPoints, view, modelMs, fromGround)
        }
        // the depth image only as a fallback, and never when it has stopped updating
        if (s.depthAgeMs > 1000) return Reading(false, "No depth on the trunk yet: move the phone slowly",
            edges = edges, strip = stripCorners, maskPoints = maskPoints, view = view, modelMs = modelMs, fromGround = fromGround)
        val depthReady = s.depth?.let { d -> d.count { it.toInt() != 0 } > d.size / 100 } ?: false
        if (!depthReady) return Reading(false, "Depth not ready yet: move the phone left and right about 20 cm, slowly",
            edges = edges, strip = stripCorners, maskPoints = maskPoints, view = view, modelMs = modelMs, fromGround = fromGround)
        // depth at the front of the trunk: the middle part between the edges, a few columns around breast height
        val depths = mutableListOf<Double>()
        for (f in listOf(0.35f, 0.45f, 0.5f, 0.55f, 0.65f)) {
            val vv = top + f * (bottom - top)
            for (du in -6..6 step 3) {
                val mm = s.depthMm(u + du, vv)
                if (mm in 100..8000) depths += mm / 1000.0 * TrunkMath.rayLength(s.lens, u + du, vv)
            }
        }
        if (depths.size < 5) return Reading(false, "No depth on the trunk yet: move the phone slowly",
            edges = edges, strip = stripCorners, maskPoints = maskPoints, view = view, modelMs = modelMs, fromGround = fromGround)
        // the trunk front is one surface: if the depth samples on it disagree a lot, the depth is not to be trusted
        val front = TrunkMath.median(depths)
        val sorted = depths.sorted()
        val iqr = sorted[(sorted.size * 3) / 4] - sorted[sorted.size / 4]
        if (iqr > 0.15 * front) return Reading(false, "Depth unsure on the trunk: move the phone slowly",
            edges = edges, strip = stripCorners, maskPoints = maskPoints, view = view, modelMs = modelMs, fromGround = fromGround)
        val (dbh, centre) = TrunkMath.dbhFromAngle(angle.toDouble(), front)
        if (dbh > 1.5) return Reading(false, "Not a believable trunk: aim the cross at the trunk",
            edges = edges, strip = stripCorners, maskPoints = maskPoints, view = view, modelMs = modelMs, fromGround = fromGround)
        return Reading(true, "", dbh, centre, edges, stripCorners, maskPoints, view, modelMs, fromGround)
    }

    private var lastDiag = 0L

    /** The hit-test distances whose screen point lies on the trunk now: between the two edges, near their line. */
    private fun hitsOnTrunk(s: Snapshot, edges: List<Pair<Float, Float>>): List<Double> {
        if (edges.size != 2) return emptyList()
        val (ax, ay) = edges[0]; val (bx, by) = edges[1]
        val ex = bx - ax; val ey = by - ay
        val len2 = ex * ex + ey * ey
        if (len2 < 1f) return emptyList()
        val len = kotlin.math.sqrt(len2)
        val out = ArrayList<Double>()
        for (i in s.hitRangesM.indices) {
            val r = s.hitRangesM[i]
            if (r.isNaN() || r !in 0.1..8.0) continue
            val px = s.hitPoints[2 * i] - ax; val py = s.hitPoints[2 * i + 1] - ay
            val along = (px * ex + py * ey) / len2            // 0 at one edge, 1 at the other
            val across = kotlin.math.abs(px * ey - py * ex) / len  // pixels away from the edge line
            if (along in 0.15f..0.85f && across < 0.3f * len) out += r
        }
        return out
    }

    /** Once a second: what the depth looks like where the trunk is (adb logcat -s TreeDBH). */
    private fun diagnose(s: Snapshot, u: Float, v: Float, edges: List<Pair<Float, Float>>) {
        val now = System.currentTimeMillis()
        if (now - lastDiag < 1000) return
        lastDiag = now
        val t = s.toTexture
        val tx = t[0] * u + t[1] * v + t[2]; val ty = t[3] * u + t[4] * v + t[5]
        val d = s.depth
        val nonZero = d?.count { it.toInt() != 0 } ?: -1
        Log.i("TreeDBH", "depth age ${s.depthAgeMs} ms | hits " +
            s.hitRangesM.joinToString(" ") { String.format(java.util.Locale.US, "%.3f", it) } +
            " | on trunk " + hitsOnTrunk(s, edges).joinToString(" ") { String.format(java.util.Locale.US, "%.3f", it) })
        if (d != null) {
            val v = d.map { it.toInt() and 0xffff }.sorted()
            val low13 = d.map { it.toInt() and 0x1fff }.sorted()
            Log.i("TreeDBH", String.format(java.util.Locale.US,
                "depth format %d | values min %d p10 %d median %d p90 %d max %d | low 13 bits: p10 %d median %d p90 %d",
                s.depthFormat, v.first(), v[v.size / 10], v[v.size / 2], v[v.size * 9 / 10], v.last(),
                low13[low13.size / 10], low13[low13.size / 2], low13[low13.size * 9 / 10]))
        }
        Log.i("TreeDBH", String.format(java.util.Locale.US,
            "img %dx%d depth %dx%d stride %d nonzero %d | trunk px (%.0f,%.0f) -> tex (%.3f,%.3f) depth %d mm | centre depth %d mm | toTexture %s",
            s.width, s.height, s.depthWidth, s.depthHeight, s.depthRowStride, nonZero, u, v, tx, ty, s.depthMm(u, v),
            s.depthMm(s.width / 2f, s.height / 2f), t.joinToString(",") { String.format(java.util.Locale.US, "%.4f", it) }))
    }

    fun close() = session.close()

    companion object {
        const val MODEL = "trunk_strip_light.onnx"
        const val STRIP = 96            // width of the breast-height strip at the model's scale (px)
        const val TRAINED_FX = 320f     // focal length of the training photos at 640 x 360 (px)
        private val MEAN = floatArrayOf(0.485f, 0.456f, 0.406f)
        private val STD = floatArrayOf(0.229f, 0.224f, 0.225f)
    }
}
