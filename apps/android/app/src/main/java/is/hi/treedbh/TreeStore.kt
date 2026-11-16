package `is`.hi.treedbh

import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import androidx.core.content.FileProvider
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/** One saved tree (walk-around measurement: camera positions and photos, no depth). */
data class TreeRecord(
    val time: String,
    val dbhCm: Double,
    val fitRmsCm: Double,     // how far the edge lines miss the fitted circle (quality)
    val distanceM: Double,    // from the last camera place to the trunk centre
    val places: Int,          // walk-around places used in the circle fit
    val spanDeg: Double,      // how far around the trunk the photos were taken
    val quickDbhCm: Double,   // the quick one-photo estimate (distance model), NaN if off
    val lat: Double?,
    val lon: Double?,
    val note: String,
    val photo: String,
    val log: String,
    val capture: String,      // folder with the 7 photos and their cameras (Trees.json), "" if none
)

/**
 * Saved trees, in the app's own folder on the phone (Android/data/is.hi.treedbh/files/trees, also reachable over
 * USB): one line per tree in trees.csv, one photo, one log of every analysed frame (JSON lines), and a capture
 * folder in the layout of Orb's datasets (Trees.json + tree_<time>_view_<n>.jpg) so the project's scripts can read
 * our own real trees. Nothing leaves the phone unless shared.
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

    /**
     * Saves one tree. `photos` are the capture photos in the order they were taken (up to 7); `centre` is the fitted
     * trunk centre (x, z) and `groundY` the ground height (NaN: not found), in ARCore's world (metres, y up).
     */
    fun save(r: TreeRecord, photo: Bitmap?, log: List<String>, photos: List<Snapshot>,
             centre: DoubleArray?, radiusM: Double, groundY: Double): TreeRecord {
        val now = Date()
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss_SSS", Locale.US).format(now)  // two saves in a second differ
        val photoName = if (photo != null) "tree_$stamp.jpg" else ""
        if (photo != null) File(dir, photoName).outputStream().use { photo.compress(Bitmap.CompressFormat.JPEG, 90, it) }
        val logName = "tree_$stamp.jsonl"
        File(dir, logName).writeText(log.joinToString("\n") + "\n")
        val captureName = if (photos.isNotEmpty()) "capture_$stamp" else ""
        if (photos.isNotEmpty()) writeCapture(File(dir, captureName), "tree_$stamp", photos, centre, radiusM, groundY,
            r.dbhCm, r.quickDbhCm, safeNote(r.note))
        val rec = r.copy(
            time = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US).format(now),
            note = safeNote(r.note), photo = photoName, log = logName, capture = captureName,
        )
        if (!csv.exists()) csv.writeText(HEADER + "\n")
        csv.appendText(
            listOf(rec.time, fmt(rec.dbhCm), fmt(rec.fitRmsCm), fmt(rec.distanceM, 3), rec.places, fmt(rec.spanDeg, 0),
                fmt(rec.quickDbhCm),
                rec.lat?.let { fmt(it, 6) } ?: "", rec.lon?.let { fmt(it, 6) } ?: "", rec.note, rec.photo, rec.log,
                rec.capture).joinToString(",") + "\n"
        )
        return rec
    }

    /**
     * Trees.json in Orb's layout (one element, the same field names as Orb's Views), with the photos as the camera
     * stores them. Camera convention (ARCore, different from Orb's, written into the file): the quaternion turns the
     * camera into the world; the camera looks along its -Z, image x (to the right) is +X, image y (down) is -Y;
     * world y is up, metres.
     */
    private fun writeCapture(folder: File, tree: String, photos: List<Snapshot>, centre: DoubleArray?,
                             radiusM: Double, groundY: Double, dbhCm: Double, quickDbhCm: Double, note: String) {
        val images = File(folder, "images").apply { mkdirs() }
        val views = JSONArray()
        photos.forEachIndexed { i, s ->
            val name = "${tree}_view_$i.jpg"
            File(images, name).outputStream().use { s.rawBitmap().compress(Bitmap.CompressFormat.JPEG, 95, it) }
            val (qx, qy, qz, qw) = s.rotation.toList()
            views.put(JSONObject().apply {
                put("Image", "images/$name")
                put("CameraLocation", xyz(s.position[0].toDouble(), s.position[1].toDouble(), s.position[2].toDouble()))
                put("RotationQuaternionW", qw.toDouble()); put("RotationQuaternionX", qx.toDouble())
                put("RotationQuaternionY", qy.toDouble()); put("RotationQuaternionZ", qz.toDouble())
                put("fx", s.lens.fx.toDouble()); put("fy", s.lens.fy.toDouble())
                put("cx", s.lens.cx.toDouble()); put("cy", s.lens.cy.toDouble())
                put("ImageWidth", s.width); put("ImageHeight", s.height)
                put("TimestampNs", s.timestampNs)
            })
        }
        val element = JSONObject().apply {
            put("Name", tree)
            put("Species", "")
            put("Note", note)
            tapeCm(note)?.let { put("TapeDBHcm", it) }
            put("AppDBHcm", dbhCm)
            if (!quickDbhCm.isNaN()) put("QuickDBHcm", quickDbhCm)
            if (centre != null && !radiusM.isNaN()) put("AppCircle", JSONObject().apply {
                // the height of the circle is only known when ARCore found the ground (breast height = ground + 1.3 m)
                if (!groundY.isNaN()) put("Centre", xyz(centre[0], groundY + 1.3, centre[1]))
                put("CentreX", centre[0]); put("CentreZ", centre[1])
                put("Radius", radiusM)
            })
            if (!groundY.isNaN()) put("GroundY", groundY)
            put("Views", views)
        }
        val root = JSONObject().apply {
            put("Convention", "ARCore camera pose: quaternion camera-to-world; camera looks along -Z, image x = +X, " +
                "image y = -Y; world Y up; metres; photos stored as the camera gives them (sideways for an upright phone)")
            put("Elements", JSONArray().put(element))
        }
        File(folder, "Trees.json").writeText(root.toString(2))
    }

    fun all(): List<TreeRecord> {
        if (!csv.exists()) return emptyList()
        val lines = csv.readLines()
        val cols = lines.first().split(",").withIndex().associate { it.value to it.index }
        return lines.drop(1).filter { it.isNotBlank() }.mapNotNull { line ->
            val p = line.split(",")
            if (p.size < cols.size) return@mapNotNull null
            fun t(k: String) = cols[k]?.let { p[it] } ?: ""  // a column an older file lacks reads as empty
            fun d(k: String) = t(k).toDoubleOrNull() ?: Double.NaN
            TreeRecord(t("time"), d("dbh_cm"), d("fit_rms_cm"), d("distance_m"), t("places").toIntOrNull() ?: 0,
                d("span_deg"), d("quick_dbh_cm"), t("lat").toDoubleOrNull(), t("lon").toDoubleOrNull(), t("note"), t("photo"), t("log"),
                t("capture"))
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
        const val HEADER = "time,dbh_cm,fit_rms_cm,distance_m,places,span_deg,quick_dbh_cm,lat,lon,note,photo,log,capture"

        /** Orb's position format: "X=... Y=... Z=..." */
        fun xyz(x: Double, y: Double, z: Double) = String.format(Locale.US, "X=%.5f Y=%.5f Z=%.5f", x, y, z)

        /** The tape value written in the note ("tape 23.5", cm), if any. */
        fun tapeCm(note: String): Double? =
            Regex("tape\\s*([0-9]+(?:[.,][0-9]+)?)", RegexOption.IGNORE_CASE).find(note)
                ?.groupValues?.get(1)?.replace(",", ".")?.toDoubleOrNull()
    }
}
