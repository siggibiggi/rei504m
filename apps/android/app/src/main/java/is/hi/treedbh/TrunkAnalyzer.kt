package `is`.hi.treedbh

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import android.media.Image
import com.google.ar.core.CameraIntrinsics
import java.nio.FloatBuffer
import kotlin.math.roundToInt

/**
 * Everything copied out of one ARCore frame, so the frame's image can be closed straight away. No depth: like Orb
 * Vision, the app only has the photos and where the camera was (Orb's reply to our 12 Nov email: the model should learn from the camera
 * positions and the images).
 */
class Snapshot(
    val width: Int, val height: Int,
    val y: ByteArray, val yRowStride: Int,
    val u: ByteArray, val v: ByteArray, val uvRowStride: Int, val uvPixelStride: Int,
    val lens: TrunkMath.Lens,
    val position: FloatArray,       // camera position in the world (m)
    val rotation: FloatArray,       // camera rotation (quaternion x, y, z, w)
    val timestampNs: Long,
    val toView: FloatArray,         // affine map image pixels -> screen pixels: x' = a x + b y + c, y' = d x + e y + f
    val groundY: Double = Double.NaN,   // height of the ground plane ARCore found (NaN: none yet)
    val argb: IntArray? = null,         // a decoded photo instead of the camera's YUV planes (the Orb test)
) {
    companion object {
        fun from(image: Image, intrinsics: CameraIntrinsics, position: FloatArray, rotation: FloatArray,
                 timestampNs: Long, toView: FloatArray, groundY: Double): Snapshot {
            fun bytes(p: Image.Plane): ByteArray { val b = p.buffer; b.rewind(); return ByteArray(b.remaining()).also { b.get(it) } }
            val (yP, uP, vP) = image.planes
            val f = intrinsics.focalLength
            val c = intrinsics.principalPoint
            val dims = intrinsics.imageDimensions
            // intrinsics are for the CPU image; scale them if its size differs (it should not)
            val sx = image.width.toFloat() / dims[0]
            val sy = image.height.toFloat() / dims[1]
            return Snapshot(
                image.width, image.height, bytes(yP), yP.rowStride, bytes(uP), bytes(vP), uP.rowStride, uP.pixelStride,
                TrunkMath.Lens(f[0] * sx, f[1] * sy, c[0] * sx, c[1] * sy), position, rotation, timestampNs, toView, groundY,
            )
        }
    }

    fun rgb(x: Int, y: Int): Int {
        argb?.let { return it[y * width + x] }
        val yy = this.y[y * yRowStride + x].toInt() and 0xff
        val i = (y / 2) * uvRowStride + (x / 2) * uvPixelStride
        val uu = (u[i].toInt() and 0xff) - 128
        val vv = (v[i].toInt() and 0xff) - 128
        val r = (yy + 1.402f * vv).roundToInt().coerceIn(0, 255)
        val g = (yy - 0.344f * uu - 0.714f * vv).roundToInt().coerceIn(0, 255)
        val b = (yy + 1.772f * uu).roundToInt().coerceIn(0, 255)
        return (0xff shl 24) or (r shl 16) or (g shl 8) or b
    }

    fun toScreen(x: Float, y: Float): Pair<Float, Float> =
        (toView[0] * x + toView[1] * y + toView[2]) to (toView[3] * x + toView[4] * y + toView[5])

    /** The photo as the camera stores it (sideways for an upright phone, like Orb's portrait photos): the lens and
     *  the camera position belong to this one. */
    fun rawBitmap(): Bitmap {
        val px = IntArray(width * height)
        for (yy in 0 until height) for (xx in 0 until width) px[yy * width + xx] = rgb(xx, yy)
        return Bitmap.createBitmap(px, width, height, Bitmap.Config.ARGB_8888)
    }

    /** A small upright copy (about `side` px on the long side), for the strip of kept photos on screen. */
    fun thumbnail(side: Int = 120): Bitmap {
        val step = maxOf(1, maxOf(width, height) / side)
        val w = width / step; val h = height / step
        val px = IntArray(w * h)
        for (yy in 0 until h) for (xx in 0 until w) px[yy * w + xx] = rgb(xx * step, yy * step)
        val raw = Bitmap.createBitmap(px, w, h, Bitmap.Config.ARGB_8888)
        return Bitmap.createBitmap(raw, 0, 0, w, h, Matrix().apply { postRotate(90f) }, true)
    }

    /** The photo turned upright, for the tree list. */
    fun uprightBitmap(): Bitmap {
        val raw = rawBitmap()
        return Bitmap.createBitmap(raw, 0, 0, width, height, Matrix().apply { postRotate(90f) }, true)
    }
}

/** What one camera frame gives: the trunk edges at breast height and, seen from above, the two edge lines. */
data class Reading(
    val ok: Boolean,                                    // both edges found: the frame can join the walk-around fit
    val message: String,
    val edges: List<Pair<Float, Float>> = emptyList(),  // trunk edges at breast height, screen pixels
    val strip: List<Pair<Float, Float>> = emptyList(),  // corners of the strip the model looked at, screen pixels
    val maskPoints: FloatArray = FloatArray(0),         // trunk pixels the model drew (a sample), screen x, y pairs
    val view: TrunkMath.View2D? = null,                 // the two edge lines seen from above
    val modelMs: Long = 0,
    val fromGround: Boolean = false,                    // breast height placed 1.3 m above the ground (else photo centre)
    val angleRad: Double = Double.NaN,                  // angle between the rays through the two edges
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
            OrtSession.SessionOptions().use { o -> o.addXnnpack(mapOf("intra_op_num_threads" to "2")); env.createSession(bytes, o) }
        } catch (e: Exception) {
            OrtSession.SessionOptions().use { o -> o.setIntraOpNumThreads(2); env.createSession(bytes, o) }  // 2: leave cores to ARCore
        }
    }

    /**
     * distanceHint: the trunk's horizontal distance from the last measurements (m), to find breast height; before
     * there is one, the distance the user is asked to stand at (1 m). breastHeight: metres above the ground.
     * On Orb's real Haukadalur trees the strip at breast height gave 1.77 cm median (75% within 3 cm), the strip at
     * the photo centre gave no DBH for 32 of 47 trees: placing the strip from the ground matters.
     */
    fun analyze(s: Snapshot, distanceHint: Double = Double.NaN, breastHeight: Double = 1.3): Reading {
        val t0 = System.nanoTime()
        val scale = TRAINED_FX / s.lens.fx
        val scaledW = (s.width * scale).roundToInt()
        val scaledH = (s.height * scale).roundToInt()
        // breast height: 1.3 m above the ground plane when ARCore has found it and the distance is known, else the
        // photo's centre column (the phone held at chest height, looking straight ahead). The camera stores portrait
        // photos sideways, so the trunk lies across the photo and heights run along the image's x.
        val dist = if (distanceHint.isFinite() && distanceHint in 0.2..5.0) distanceHint else ASSUMED_DISTANCE_M
        val breastU = if (!s.groundY.isNaN())
            TrunkMath.breastColumn(s.lens, s.rotation, s.position, s.groundY, dist, breastHeight) else null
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

        if (view == null) return Reading(false, "Hold the phone level, trunk through the cross",
            edges = edges, strip = stripCorners, maskPoints = maskPoints, modelMs = modelMs, fromGround = fromGround)
        return Reading(true, "", edges, stripCorners, maskPoints, view, modelMs, fromGround, angle)
    }

    fun close() = session.close()

    companion object {
        const val MODEL = "trunk_strip_light.onnx"
        const val STRIP = 96            // width of the breast-height strip at the model's scale (px)
        const val TRAINED_FX = 320f     // focal length of the training photos at 640 x 360 (px)
        const val ASSUMED_DISTANCE_M = 1.0  // until the walk-around knows the distance: the user stands about 1 m away
        private val MEAN = floatArrayOf(0.485f, 0.456f, 0.406f)
        private val STD = floatArrayOf(0.229f, 0.224f, 0.225f)
    }
}
