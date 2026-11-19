package `is`.hi.treedbh

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import org.json.JSONObject
import kotlin.math.abs
import kotlin.math.hypot

/**
 * "Test on Orb's trees": the app's own measuring steps (TrunkAnalyzer: strip model at breast height, edge rays; the
 * circle fit of TrunkMath) run on the phone on Orb's real Haukadalur trees, with the camera positions Orb corrected on
 * 19 November 2026, and compared with Orb's measured DBH. No depth, exactly as on a live walk; only the photos and
 * camera positions come from Orb's capture instead of ARCore. Orb's convention was turned into the app's one when the
 * data was exported (camera looks along -Z, image x = +X, image y = -Y; quaternion camera-to-world, x y z w); checked
 * against the project's Python geometry (rays equal to 2e-7). The data is Orb's: assets/orb_replay, not in git.
 */
class OrbReplay(private val context: Context, private val analyzer: TrunkAnalyzer) {

    data class TreeResult(
        val name: String, val species: String, val orbCm: Double, val appCm: Double, val views: Int,
        val thumb: Bitmap?, val why: String,
    ) {
        val errorCm: Double get() = appCm - orbCm
    }

    fun available(): Boolean = try {
        context.assets.list(DIR)?.contains("trees.json") == true
    } catch (e: Exception) { false }

    /** Measures every tree; onEach is called after each one (on the calling thread). */
    fun run(breastHeight: Double, onEach: (Int, Int, TreeResult) -> Unit): List<TreeResult> {
        val root = JSONObject(context.assets.open("$DIR/trees.json").use { it.readBytes().decodeToString() })
        val trees = root.getJSONArray("trees")
        val out = ArrayList<TreeResult>()
        for (i in 0 until trees.length()) {
            val t = trees.getJSONObject(i)
            val r = measure(t, breastHeight)
            out += r
            onEach(i + 1, trees.length(), r)
        }
        return out
    }

    private fun measure(t: JSONObject, breastHeight: Double): TreeResult {
        val name = t.getString("name"); val species = t.optString("species")
        val orb = t.getDouble("orb_dbh_cm"); val groundY = t.getDouble("ground_y")
        val vs = t.getJSONArray("views")
        val snaps = (0 until vs.length()).map { k ->
            val v = vs.getJSONObject(k)
            val bmp = context.assets.open("$DIR/" + v.getString("image")).use { BitmapFactory.decodeStream(it) }
            val w = bmp.width; val h = bmp.height
            val px = IntArray(w * h).also { bmp.getPixels(it, 0, w, 0, 0, w, h) }
            val pos = v.getJSONArray("pos"); val q = v.getJSONArray("q")
            Snapshot(w, h, ByteArray(0), 0, ByteArray(0), ByteArray(0), 0, 0,
                TrunkMath.Lens(v.getDouble("fx").toFloat(), v.getDouble("fy").toFloat(), v.getDouble("cx").toFloat(),
                    v.getDouble("cy").toFloat()),
                FloatArray(3) { pos.getDouble(it).toFloat() }, FloatArray(4) { q.getDouble(it).toFloat() }, k.toLong(),
                floatArrayOf(1f, 0f, 0f, 0f, 1f, 0f), groundY, argb = px)
        }
        val thumb = snaps.firstOrNull()?.thumbnail(160)
        // like a live walk: breast height first from the assumed 1 m, then from the distance the fit found
        var hint = Double.NaN
        var fit: TrunkMath.Circle? = null
        var why = ""
        repeat(2) {
            val lines = snaps.mapNotNull { s ->
                val r = analyzer.analyze(s, hint, breastHeight)
                if (r.view == null && why.isEmpty()) why = r.message
                r.view
            }
            fit = if (lines.size >= 2) TrunkMath.fitCircle(lines, maxMissM = 0.03, minViews = 2)
                ?.takeIf { it.r in 0.005..0.75 } else null
            fit?.let { f ->
                hint = snaps.map { hypot(it.position[0] - f.cx, it.position[2] - f.cz) }.average()
            }
        }
        val dbh = fit?.let { 200 * it.r } ?: Double.NaN
        return TreeResult(name, species, orb, dbh, snaps.size, thumb,
            if (fit == null) why.ifEmpty { "no circle from the photos" } else "")
    }

    companion object {
        const val DIR = "orb_replay"

        /** Median absolute error and the share within 3 cm, over the trees that got a DBH. */
        fun summary(results: List<TreeResult>): Triple<Int, Double, Double> {
            val errs = results.filter { !it.appCm.isNaN() }.map { abs(it.errorCm) }
            if (errs.isEmpty()) return Triple(0, Double.NaN, Double.NaN)
            return Triple(errs.size, TrunkMath.median(errs), 100.0 * errs.count { it <= 3.0 } / errs.size)
        }
    }
}
