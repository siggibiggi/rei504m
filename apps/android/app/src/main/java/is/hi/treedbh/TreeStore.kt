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
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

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
    val log: String,          // the frame log's file name: also the tree's id
    val capture: String,      // folder with the 7 photos and their cameras (Trees.json), "" if none
    val species: String = "",
    val tapeCm: Double = Double.NaN,      // the user's tape value (DBH in cm), NaN if none
    val breastHeightM: Double = 1.3,
    val groundFound: Boolean = false,     // breast height placed from the ground (else the photo centre)
) {
    /** Good: walked 60 degrees or more with a tight fit; OK: 30 degrees or more; Check: anything less. */
    val quality: String get() = qualityOf(spanDeg, fitRmsCm, groundFound)

    companion object {
        fun qualityOf(spanDeg: Double, rmsCm: Double, groundFound: Boolean): String = when {
            spanDeg.isNaN() || spanDeg < 30 -> "Check"
            spanDeg >= 60 && !rmsCm.isNaN() && rmsCm <= 1.0 && groundFound -> "Good"
            else -> "OK"
        }
    }
}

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
        // a trees.csv from an older version of the app: its trees are carried over to the new columns (columns are
        // read by name), and the old file is kept as a copy
        if (csv.exists() && csv.useLines { it.firstOrNull() } != HEADER) {
            val old = File(dir, "trees_old_${System.currentTimeMillis()}.csv")
            csv.copyTo(old)
            rewrite(parse(old).reversed())
        }
    }

    /**
     * Saves one tree. `photos` are the capture photos in the order they were taken (up to 7); `centre` is the fitted
     * trunk centre (x, z) and `groundY` the ground height (NaN: not found), in ARCore's world (metres, y up).
     */
    @Synchronized
    fun save(r: TreeRecord, photo: Bitmap?, log: List<String>, photos: List<Snapshot>,
             centre: DoubleArray?, radiusM: Double, groundY: Double): TreeRecord {
        val now = Date()
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss_SSS", Locale.US).format(now)  // two saves in a second differ
        val photoName = if (photo != null) "tree_$stamp.jpg" else ""
        if (photo != null) File(dir, photoName).outputStream().use { photo.compress(Bitmap.CompressFormat.JPEG, 90, it) }
        val logName = "tree_$stamp.jsonl"
        File(dir, logName).writeText(log.joinToString("\n") + "\n")
        val captureName = if (photos.isNotEmpty()) "capture_$stamp" else ""
        val clean = r.copy(note = safe(r.note), species = safe(r.species))
        if (photos.isNotEmpty()) writeCapture(File(dir, captureName), "tree_$stamp", photos, centre, radiusM, groundY, clean)
        val rec = clean.copy(
            time = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US).format(now),
            photo = photoName, log = logName, capture = captureName,
        )
        if (!csv.exists()) csv.writeText(HEADER + "\n")
        csv.appendText(line(rec) + "\n")
        return rec
    }

    /** Changes the note, species and tape value of a saved tree (in trees.csv and its Trees.json). */
    @Synchronized
    fun update(id: String, note: String, species: String, tapeCm: Double) {
        val trees = all().reversed().map {
            if (it.log == id) it.copy(note = safe(note), species = safe(species), tapeCm = tapeCm) else it
        }
        rewrite(trees)
        trees.firstOrNull { it.log == id }?.takeIf { it.capture.isNotBlank() }?.let { t ->
            val f = File(File(dir, t.capture), "Trees.json")
            if (f.exists()) try {
                val root = JSONObject(f.readText())
                val el = root.getJSONArray("Elements").getJSONObject(0)
                el.put("Note", t.note); el.put("Species", t.species)
                if (t.tapeCm.isNaN()) el.remove("TapeDBHcm") else el.put("TapeDBHcm", t.tapeCm)
                f.writeText(root.toString(2))
            } catch (e: Exception) {}
        }
    }

    /** Deletes a saved tree: its line in trees.csv, its photo, log and capture folder. */
    @Synchronized
    fun delete(id: String) {
        val trees = all().reversed()
        val gone = trees.firstOrNull { it.log == id } ?: return
        rewrite(trees.filter { it.log != id })
        listOf(gone.photo, gone.log).filter { it.isNotBlank() }.forEach { File(dir, it).delete() }
        if (gone.capture.isNotBlank()) File(dir, gone.capture).deleteRecursively()
    }

    private fun rewrite(trees: List<TreeRecord>) {
        val tmp = File(dir, "trees.csv.tmp")
        tmp.writeText(HEADER + "\n" + trees.joinToString("") { line(it) + "\n" })
        if (!tmp.renameTo(csv)) { csv.delete(); tmp.renameTo(csv) }
    }

    private fun line(t: TreeRecord) = listOf(t.time, fmt(t.dbhCm), fmt(t.fitRmsCm), fmt(t.distanceM, 3), t.places,
        fmt(t.spanDeg, 0), fmt(t.quickDbhCm), t.lat?.let { fmt(it, 6) } ?: "", t.lon?.let { fmt(it, 6) } ?: "",
        t.species, fmt(t.tapeCm), fmt(t.breastHeightM), if (t.groundFound) "1" else "0", t.quality,
        t.note, t.photo, t.log, t.capture).joinToString(",")

    /**
     * Trees.json in Orb's layout (one element, the same field names as Orb's Views), with the photos as the camera
     * stores them. Camera convention (ARCore, different from Orb's, written into the file): the quaternion turns the
     * camera into the world; the camera looks along its -Z, image x (to the right) is +X, image y (down) is -Y;
     * world y is up, metres.
     */
    private fun writeCapture(folder: File, tree: String, photos: List<Snapshot>, centre: DoubleArray?,
                             radiusM: Double, groundY: Double, r: TreeRecord) {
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
            put("Species", r.species)
            put("Note", r.note)
            if (!r.tapeCm.isNaN()) put("TapeDBHcm", r.tapeCm)
            put("AppDBHcm", r.dbhCm)
            put("BreastHeightM", r.breastHeightM)
            if (!r.quickDbhCm.isNaN()) put("QuickDBHcm", r.quickDbhCm)
            if (centre != null && !radiusM.isNaN()) put("AppCircle", JSONObject().apply {
                // the height of the circle is only known when ARCore found the ground
                if (!groundY.isNaN()) put("Centre", xyz(centre[0], groundY + r.breastHeightM, centre[1]))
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

    fun all(): List<TreeRecord> = parse(csv)

    /** The trees of a trees.csv, newest first; columns are found by name, so older files read too. */
    private fun parse(file: File): List<TreeRecord> {
        if (!file.exists()) return emptyList()
        val lines = file.readLines()
        if (lines.isEmpty()) return emptyList()
        val cols = lines.first().split(",").withIndex().associate { it.value to it.index }
        return lines.drop(1).filter { it.isNotBlank() }.mapNotNull { line ->
            val p = line.split(",")
            if (p.size < cols.size) return@mapNotNull null
            fun t(k: String) = cols[k]?.let { p[it] } ?: ""  // a column an older file lacks reads as empty
            fun d(k: String) = t(k).toDoubleOrNull() ?: Double.NaN
            TreeRecord(t("time"), d("dbh_cm"), d("fit_rms_cm"), d("distance_m"), t("places").toIntOrNull() ?: 0,
                d("span_deg"), d("quick_dbh_cm"), t("lat").toDoubleOrNull(), t("lon").toDoubleOrNull(), t("note"),
                t("photo"), t("log"), t("capture"), t("species"), d("tape_cm"),
                t("breast_height_m").toDoubleOrNull() ?: 1.3, t("ground_found") == "1")
        }.reversed()
    }

    fun photoFile(name: String): File? = if (name.isBlank()) null else File(dir, name).takeIf { it.exists() }

    /** The capture photos of a tree, in the order they were taken. */
    fun capturePhotos(t: TreeRecord): List<File> =
        if (t.capture.isBlank()) emptyList()
        else File(File(dir, t.capture), "images").listFiles()?.filter { it.extension == "jpg" }
            ?.sortedBy { it.name.substringAfterLast("_view_").substringBefore(".").toIntOrNull() ?: 0 } ?: emptyList()

    /** A share sheet for trees.csv (email, Drive, ...). */
    fun shareCsvIntent(): Intent? = if (!csv.exists()) null else share(csv, "text/csv", "Export trees.csv")

    /**
     * Everything in one zip (trees.csv, photos, frame logs and the capture folders in Orb's layout), or only one tree
     * when `only` is given. Made in the app's cache, shared with the share sheet.
     */
    @Synchronized
    fun shareZipIntent(only: TreeRecord? = null): Intent? {
        val trees = all()
        if (trees.isEmpty()) return null
        val out = File(File(context.getExternalFilesDir(null) ?: context.filesDir, "trees"), "export").apply { mkdirs() }
        out.listFiles()?.filter { System.currentTimeMillis() - it.lastModified() > 3_600_000L }?.forEach { it.delete() }
        val stamp = SimpleDateFormat("yyyyMMdd_HHmm", Locale.US).format(Date())
        val zip = File(out, if (only == null) "treedbh_all_$stamp.zip" else "treedbh_${only.log.removeSuffix(".jsonl")}.zip")
        ZipOutputStream(zip.outputStream().buffered()).use { z ->
            fun add(f: File, name: String) {
                if (f.isDirectory) f.listFiles()?.forEach { add(it, "$name/${it.name}") }
                else if (f.exists()) { z.putNextEntry(ZipEntry(name)); f.inputStream().use { it.copyTo(z) }; z.closeEntry() }
            }
            val pick = if (only == null) trees else trees.filter { it.log == only.log }
            if (only == null) add(csv, "trees.csv")
            else { z.putNextEntry(ZipEntry("tree.csv")); z.write((HEADER + "\n" + line(only) + "\n").toByteArray()); z.closeEntry() }
            for (t in pick) {
                listOf(t.photo, t.log).filter { it.isNotBlank() }.forEach { add(File(dir, it), it) }
                if (t.capture.isNotBlank()) add(File(dir, t.capture), t.capture)
            }
        }
        return share(zip, "application/zip", if (only == null) "Export all trees" else "Share this tree")
    }

    private fun share(f: File, type: String, title: String): Intent {
        val uri = FileProvider.getUriForFile(context, "${context.packageName}.files", f)
        return Intent.createChooser(
            Intent(Intent.ACTION_SEND).apply {
                this.type = type
                putExtra(Intent.EXTRA_STREAM, uri)
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }, title
        )
    }

    private fun fmt(x: Double, digits: Int = 2) = if (x.isNaN()) "" else String.format(Locale.US, "%.${digits}f", x)

    companion object {
        const val HEADER = "time,dbh_cm,fit_rms_cm,distance_m,places,span_deg,quick_dbh_cm,lat,lon,species,tape_cm," +
            "breast_height_m,ground_found,quality,note,photo,log,capture"

        /** Orb's position format: "X=... Y=... Z=..." */
        fun xyz(x: Double, y: Double, z: Double) = String.format(Locale.US, "X=%.5f Y=%.5f Z=%.5f", x, y, z)

        /** The tape value written in the note ("tape 23.5", cm), if any. */
        fun tapeCm(note: String): Double? =
            Regex("tape\\s*([0-9]+(?:[.,][0-9]+)?)", RegexOption.IGNORE_CASE).find(note)
                ?.groupValues?.get(1)?.replace(",", ".")?.toDoubleOrNull()

        /** A number typed by the user ("23,5" or "23.5"); NaN if empty or not a number. */
        fun parseNumber(s: String): Double = s.trim().replace(",", ".").toDoubleOrNull() ?: Double.NaN

        /** One CSV field: no commas or line breaks, and no leading = + - @ (spreadsheets would run it as a formula). */
        fun safe(n: String): String {
            val t = n.replace(",", ";").replace("\r", " ").replace("\n", " ").trim()
            return if (t.isNotEmpty() && t[0] in "=+-@") "'$t" else t
        }
    }
}
