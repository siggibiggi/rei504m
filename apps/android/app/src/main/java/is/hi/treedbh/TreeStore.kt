package `is`.hi.treedbh

import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import androidx.core.content.FileProvider
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/** One saved tree. Both methods are kept, whatever the mode it was saved in. */
data class TreeRecord(
    val time: String,
    val mode: String,
    val dbhCm: Double,        // the number shown when saving (from the mode)
    val spreadCm: Double,
    val distanceM: Double,
    val frames: Int,
    val liveDbhCm: Double,    // live depth method
    val walkDbhCm: Double,    // walk-around method
    val walkSpanDeg: Double,
    val walkPlaces: Int,
    val lat: Double?,
    val lon: Double?,
    val note: String,
    val photo: String,
    val log: String,
)

/**
 * Saved trees: one photo, one log of every analysed frame (JSON lines) and one line in trees.csv per tree, in the
 * app's own folder on the phone (Android/data/is.hi.treedbh/files/trees, also reachable over USB). Nothing leaves
 * the phone unless shared.
 */
class TreeStore(private val context: Context) {
    private val dir = File(context.getExternalFilesDir(null) ?: context.filesDir, "trees").apply { mkdirs() }
    private val csv = File(dir, "trees.csv")

    init {
        // a trees.csv from an older version of the app keeps its own name, so nothing is lost
        if (csv.exists() && csv.useLines { it.firstOrNull() } != HEADER) {
            csv.renameTo(File(dir, "trees_old_${System.currentTimeMillis()}.csv"))
        }
    }

    fun save(r: TreeRecord, photo: Bitmap?, log: List<String>): TreeRecord {
        val now = Date()
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss_SSS", Locale.US).format(now)  // two saves in a second differ
        val photoName = if (photo != null) "tree_$stamp.jpg" else ""
        if (photo != null) File(dir, photoName).outputStream().use { photo.compress(Bitmap.CompressFormat.JPEG, 90, it) }
        val logName = "tree_$stamp.jsonl"
        File(dir, logName).writeText(log.joinToString("\n") + "\n")
        val rec = r.copy(
            time = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US).format(now),
            note = safeNote(r.note), photo = photoName, log = logName,
        )
        if (!csv.exists()) csv.writeText(HEADER + "\n")
        csv.appendText(
            listOf(rec.time, rec.mode, fmt(rec.dbhCm), fmt(rec.spreadCm), fmt(rec.distanceM, 3), rec.frames,
                fmt(rec.liveDbhCm), fmt(rec.walkDbhCm), fmt(rec.walkSpanDeg, 0), rec.walkPlaces,
                rec.lat?.let { fmt(it, 6) } ?: "", rec.lon?.let { fmt(it, 6) } ?: "", rec.note, rec.photo, rec.log)
                .joinToString(",") + "\n"
        )
        return rec
    }

    fun all(): List<TreeRecord> {
        if (!csv.exists()) return emptyList()
        val lines = csv.readLines()
        val cols = lines.first().split(",").withIndex().associate { it.value to it.index }
        return lines.drop(1).filter { it.isNotBlank() }.mapNotNull { line ->
            val p = line.split(",")
            if (p.size < cols.size) return@mapNotNull null
            fun d(k: String) = p[cols.getValue(k)].toDoubleOrNull() ?: Double.NaN
            fun t(k: String) = p[cols.getValue(k)]
            TreeRecord(t("time"), t("mode"), d("dbh_cm"), d("spread_cm"), d("distance_m"), t("frames").toIntOrNull() ?: 0,
                d("dbh_live_cm"), d("dbh_walk_cm"), d("walk_span_deg"), t("walk_places").toIntOrNull() ?: 0,
                t("lat").toDoubleOrNull(), t("lon").toDoubleOrNull(), t("note"), t("photo"), t("log"))
        }.reversed()
    }

    fun photoFile(name: String): File? = if (name.isBlank()) null else File(dir, name).takeIf { it.exists() }

    /** A share sheet for trees.csv (email, Drive, ...). */
    fun shareCsvIntent(): Intent? {
        if (!csv.exists()) return null
        val uri = FileProvider.getUriForFile(context, "${context.packageName}.files", csv)
        return Intent.createChooser(
            Intent(Intent.ACTION_SEND).apply {
                type = "text/csv"
                putExtra(Intent.EXTRA_STREAM, uri)
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }, "Export trees.csv"
        )
    }

    /** One CSV field: no commas or line breaks, and no leading = + - @ (spreadsheets would run it as a formula). */
    private fun safeNote(n: String): String {
        val t = n.replace(",", ";").replace("\r", " ").replace("\n", " ").trim()
        return if (t.isNotEmpty() && t[0] in "=+-@") "'$t" else t
    }

    private fun fmt(x: Double, digits: Int = 2) = if (x.isNaN()) "" else String.format(Locale.US, "%.${digits}f", x)

    companion object {
        const val HEADER = "time,mode,dbh_cm,spread_cm,distance_m,frames,dbh_live_cm,dbh_walk_cm,walk_span_deg," +
            "walk_places,lat,lon,note,photo,log"
    }
}
