package `is`.hi.treedbh

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import java.nio.FloatBuffer
import kotlin.math.exp
import kotlin.math.floor

/**
 * The quick one-photo estimate: how far the trunk is, learned from Orb's synthetic photos (no depth, no walking).
 * Two models from the project's JURECA runs, exported by tools/export_distance.py:
 *  trunk_full.onnx      the trunk mask model on the whole photo (seg_15825247_seed0)
 *  trunk_distance.onnx  photo + trunk mask -> log distance to the trunk centre (dist_15824994_seed0; on Orb's 47 real
 *                       Haukadalur trees, with the full-photo masks and edge angles of the JURECA scripts, the DBH
 *                       from it was 2.41 cm median off; the phone's strip angle has not been tested on real trees)
 * Both read the photo as the camera stores it, scaled to the synthetic lens (fx 320) and cut to 448 x 336 around the
 * centre, as in training. A phone photo that is smaller than that at fx 320 is padded with the mean colour; on Orb's
 * sample photos that padding reads the distance about 5% short (export_distance.py). So it is a rough first number;
 * the walk-around circle is the measurement. The models are not in git (100 MB): without them this is switched off.
 */
class DistanceEstimator private constructor(private val seg: OrtSession, private val dist: OrtSession) {
    private val env = OrtEnvironment.getEnvironment()

    /** Distance from the camera to the trunk centre (m), or NaN if the model finds too little trunk. */
    fun distance(s: Snapshot): Double {
        val plane = H * W
        val input = FloatBuffer.allocate(3 * plane)
        val visible = BooleanArray(plane)
        val scale = FX / ((s.lens.fx + s.lens.fy) / 2)
        val top = (H - s.height * scale) / 2
        val left = (W - s.width * scale) / 2
        val q = 0.25f / scale  // four bilinear samples spread over the output pixel: close to OpenCV's INTER_AREA
        val rgb = FloatArray(3)
        for (i in 0 until H) for (j in 0 until W) {
            // the source position under this output pixel's centre
            val sy = (i + 0.5f - top) / scale - 0.5f
            val sx = (j + 0.5f - left) / scale - 0.5f
            val k = i * W + j
            if (sx < 0 || sy < 0 || sx > s.width - 1 || sy > s.height - 1) continue  // padding: 0 = mean colour
            visible[k] = true
            rgb.fill(0f)
            for ((dx, dy) in OFFSETS) bilinear(s, sx + dx * q, sy + dy * q, rgb)
            for (c in 0..2) input.put(c * plane + k, (rgb[c] / 4 - MEAN[c]) / STD[c])
        }
        val mask = FloatArray(plane)
        OnnxTensor.createTensor(env, input, longArrayOf(1, 3, H.toLong(), W.toLong())).use { t ->
            seg.run(mapOf("photo" to t)).use { out ->
                val logits = (out[0] as OnnxTensor).floatBuffer
                for (k in 0 until plane) mask[k] = if (visible[k] && logits.get(k) > 0f) 1f else 0f
            }
        }
        if (mask.sum() < MIN_TRUNK_SHARE * plane) return Double.NaN
        val both = FloatBuffer.allocate(4 * plane)
        input.rewind(); both.put(input); both.put(mask); both.rewind()
        return OnnxTensor.createTensor(env, both, longArrayOf(1, 4, H.toLong(), W.toLong())).use { t ->
            dist.run(mapOf("photo_mask" to t)).use { out -> exp((out[0] as OnnxTensor).floatBuffer.get(0).toDouble()) }
        }
    }

    /** Adds the bilinear colour (0..1) at a source position, clamped to the photo, to acc. */
    private fun bilinear(s: Snapshot, x: Float, y: Float, acc: FloatArray) {
        val sx = x.coerceIn(0f, s.width - 1f); val sy = y.coerceIn(0f, s.height - 1f)
        val x0 = floor(sx).toInt().coerceAtMost(s.width - 2); val y0 = floor(sy).toInt().coerceAtMost(s.height - 2)
        val fx = sx - x0; val fy = sy - y0
        val p00 = s.rgb(x0, y0); val p01 = s.rgb(x0 + 1, y0); val p10 = s.rgb(x0, y0 + 1); val p11 = s.rgb(x0 + 1, y0 + 1)
        for (c in 0..2) {
            val sh = 16 - 8 * c
            fun ch(p: Int) = ((p shr sh) and 0xff) / 255f
            acc[c] += (ch(p00) * (1 - fx) + ch(p01) * fx) * (1 - fy) + (ch(p10) * (1 - fx) + ch(p11) * fx) * fy
        }
    }

    fun close() { seg.close(); dist.close() }

    companion object {
        const val SEG_MODEL = "trunk_full.onnx"
        const val DIST_MODEL = "trunk_distance.onnx"
        const val H = 336
        const val W = 448
        const val FX = 320f
        const val MIN_TRUNK_SHARE = 0.01f
        private val MEAN = floatArrayOf(0.485f, 0.456f, 0.406f)
        private val STD = floatArrayOf(0.229f, 0.224f, 0.225f)
        private val OFFSETS = listOf(-1f to -1f, 1f to -1f, -1f to 1f, 1f to 1f)

        /** Null if the two model files are not in the app (they are not in git: tools/export_distance.py). */
        fun create(context: Context): DistanceEstimator? {
            val names = context.assets.list("")?.toSet() ?: emptySet()
            if (SEG_MODEL !in names || DIST_MODEL !in names) return null
            val env = OrtEnvironment.getEnvironment()
            fun open(name: String): OrtSession {
                val bytes = context.assets.open(name).use { it.readBytes() }
                return try {
                    OrtSession.SessionOptions().use { o -> o.addXnnpack(mapOf("intra_op_num_threads" to "2")); env.createSession(bytes, o) }
                } catch (e: Exception) {  // 2 threads: the strip model that drives the walk-around keeps the rest
                    OrtSession.SessionOptions().use { o -> o.setIntraOpNumThreads(2); env.createSession(bytes, o) }
                }
            }
            return DistanceEstimator(open(SEG_MODEL), open(DIST_MODEL))
        }
    }
}
