package `is`.hi.treedbh

import android.Manifest
import android.annotation.SuppressLint
import android.content.pm.PackageManager
import android.graphics.BitmapFactory
import android.location.LocationManager
import android.opengl.GLES20
import android.opengl.GLSurfaceView
import android.os.Bundle
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import com.google.ar.core.ArCoreApk
import com.google.ar.core.Config
import com.google.ar.core.Coordinates2d
import com.google.ar.core.DepthPoint
import com.google.ar.core.Frame
import com.google.ar.core.Point
import com.google.ar.core.Pose
import com.google.ar.core.Plane
import com.google.ar.core.Session
import com.google.ar.core.TrackingFailureReason
import com.google.ar.core.TrackingState
import com.google.ar.core.exceptions.NotYetAvailableException
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.max
import kotlin.math.sqrt

/** What the measuring screen shows; written by the analysis thread, read by the UI. */
class MeasureState {
    var status by mutableStateOf("Starting the camera ...")
    var reading by mutableStateOf<Reading?>(null)
    var dbhCm by mutableStateOf(Double.NaN)
    var spreadCm by mutableStateOf(Double.NaN)
    var distanceM by mutableStateOf(Double.NaN)
    var frames by mutableStateOf(0)
    var steady by mutableStateOf(false)
    var locked by mutableStateOf(false)
    var walkAround by mutableStateOf(false)      // mode: false = live (depth), true = walk around the trunk
    var walkViews by mutableStateOf(0)
    var walkSpanDeg by mutableStateOf(0.0)
    var walkRmsCm by mutableStateOf(Double.NaN)
    var modelMs by mutableStateOf(0L)
    var walkMap by mutableStateOf<FloatArray?>(null)   // camera places relative to the trunk centre (x, z pairs, m)
    var walkRadius by mutableStateOf(Double.NaN)       // fitted trunk radius (m)
    var liveDbhCm by mutableStateOf(Double.NaN)        // both methods, whatever the mode
    var walkDbhCm by mutableStateOf(Double.NaN)
}

class MainActivity : ComponentActivity() {
    private var session: Session? = null
    private var installRequested = false
    private lateinit var glView: GLSurfaceView
    private val background = BackgroundRenderer()
    private lateinit var analyzer: TrunkAnalyzer
    private lateinit var store: TreeStore
    private val worker = Executors.newSingleThreadExecutor()
    private val busy = AtomicBoolean(false)
    private val state = MeasureState()
    private var displayRotation = 0
    @Volatile private var lastSnapshot: Snapshot? = null
    @Volatile private var lastEdges: List<Pair<Float, Float>>? = null   // trunk edges of the last frame, screen px
    private var depthStamp = 0L          // timestamp of the last new depth image
    private var depthSeenNs = 0L         // when it was first seen
    @Volatile private var lostSinceNs = 0L                     // when tracking was lost (0: tracking)
    @Volatile private var trackingSinceNs = 0L                 // when tracking (re)started
    private var resetForLoss = false
    private var lastNotTrackingMsg = ""
    private var lastPose: Pair<FloatArray, FloatArray>? = null
    private var lastPoseTime = 0L
    private var lastAnalysis = 0L
    private val window = ArrayDeque<Pair<Double, Double>>()   // (dbh m, distance m) of the last steady readings
    private val walkViews = ArrayList<TrunkMath.View2D>()      // walk-around mode: edge lines from many places
    private var lastWalkPos: DoubleArray? = null
    @Volatile private var distanceHint = Double.NaN            // last trunk distance, to place breast height
    private val frameLog = ArrayList<String>()                 // every analysed frame since the last reset (JSON lines)

    private val permissions = registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) {
        if (it[Manifest.permission.CAMERA] != true) state.status = "The camera permission is needed to measure"
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        analyzer = TrunkAnalyzer(this)
        store = TreeStore(this)
        glView = GLSurfaceView(this).apply {
            preserveEGLContextOnPause = true
            setEGLContextClientVersion(2)
            setEGLConfigChooser(8, 8, 8, 8, 16, 0)
            setRenderer(Renderer())
            renderMode = GLSurfaceView.RENDERMODE_CONTINUOUSLY
        }
        permissions.launch(arrayOf(Manifest.permission.CAMERA, Manifest.permission.ACCESS_FINE_LOCATION,
            Manifest.permission.ACCESS_COARSE_LOCATION))  // Android 12+ needs both asked together
        setContent { MaterialTheme { App() } }
    }

    /**
     * ARCore's own 3D points (depth or feature points) at a few places across the trunk: between the last frame's
     * edges, and around the cross. Returns the screen points and the distance from the camera to each hit (NaN: none).
     */
    private fun hitTrunk(frame: Frame, cam: Pose, viewW: Int, viewH: Int): Pair<FloatArray, DoubleArray> {
        val pts = ArrayList<Float>()
        lastEdges?.let { e ->
            for (f in listOf(0.3f, 0.4f, 0.5f, 0.6f, 0.7f)) {
                pts += e[0].first + f * (e[1].first - e[0].first); pts += e[0].second + f * (e[1].second - e[0].second)
            }
        }
        val cx = viewW / 2f; val cy = viewH / 2f
        for ((dx, dy) in listOf(0f to 0f, -25f to 0f, 25f to 0f, 0f to -25f, 0f to 25f)) { pts += cx + dx; pts += cy + dy }
        val ranges = DoubleArray(pts.size / 2) { i ->
            val hit = try {
                frame.hitTest(pts[2 * i], pts[2 * i + 1]).firstOrNull { it.trackable is DepthPoint || it.trackable is Point }
            } catch (e: Exception) { null }
            if (hit == null) Double.NaN else {
                val p = hit.hitPose
                val dx = (p.tx() - cam.tx()).toDouble(); val dy = (p.ty() - cam.ty()).toDouble(); val dz = (p.tz() - cam.tz()).toDouble()
                kotlin.math.sqrt(dx * dx + dy * dy + dz * dz)
            }
        }
        return pts.toFloatArray() to ranges
    }

    override fun onResume() {
        super.onResume()
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) return
        if (session == null) {
            try {
                when (ArCoreApk.getInstance().requestInstall(this, !installRequested)) {
                    ArCoreApk.InstallStatus.INSTALL_REQUESTED -> { installRequested = true; return }
                    else -> {}
                }
                session = Session(this).also { s ->
                    val config = Config(s).apply {
                        depthMode = if (s.isDepthModeSupported(Config.DepthMode.AUTOMATIC)) Config.DepthMode.AUTOMATIC
                                    else Config.DepthMode.DISABLED
                        focusMode = Config.FocusMode.AUTO
                        updateMode = Config.UpdateMode.LATEST_CAMERA_IMAGE
                        planeFindingMode = Config.PlaneFindingMode.HORIZONTAL  // the ground, for breast height
                    }
                    s.configure(config)
                    if (config.depthMode == Config.DepthMode.DISABLED) state.status = "This phone has no ARCore depth"
                }
            } catch (e: Exception) {
                state.status = "ARCore could not start: ${e.message}"
                return
            }
        }
        try {
            session?.resume()
        } catch (e: Exception) {
            state.status = "Camera not available: ${e.message}"
            session?.close()
            session = null
            return
        }
        glView.onResume()
    }

    override fun onPause() {
        super.onPause()
        glView.onPause()
        session?.pause()
    }

    override fun onDestroy() {
        super.onDestroy()
        session?.close()
        worker.execute { analyzer.close() }  // after any model run still going
        worker.shutdown()
    }

    /** The camera loop: draws the camera image and, about 5 times a second, hands a frame to the analyzer. */
    private inner class Renderer : GLSurfaceView.Renderer {
        private var viewW = 1
        private var viewH = 1

        override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
            GLES20.glClearColor(0f, 0f, 0f, 1f)
            background.create()
        }

        override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
            GLES20.glViewport(0, 0, width, height)
            viewW = width; viewH = height
            @Suppress("DEPRECATION")
            displayRotation = windowManager.defaultDisplay.rotation
            session?.setDisplayGeometry(displayRotation, width, height)
        }

        override fun onDrawFrame(gl: GL10?) {
            GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT or GLES20.GL_DEPTH_BUFFER_BIT)
            val s = session ?: return
            s.setCameraTextureName(background.textureId)
            s.setDisplayGeometry(displayRotation, viewW, viewH)
            val frame = try { s.update() } catch (e: Exception) { return }
            background.draw(frame)
            val camera = frame.camera
            if (camera.trackingState != TrackingState.TRACKING) {
                val why = when (camera.trackingFailureReason) {
                    TrackingFailureReason.INSUFFICIENT_LIGHT -> "Too dark: find more light"
                    TrackingFailureReason.INSUFFICIENT_FEATURES -> "Too little detail: point at a busy scene (bark, ground, plants)"
                    TrackingFailureReason.EXCESSIVE_MOTION -> "Moving too fast: move slower"
                    TrackingFailureReason.CAMERA_UNAVAILABLE -> "Camera in use by another app"
                    else -> "Starting tracking: slide the phone slowly sideways"
                }
                val now = System.nanoTime()
                if (lostSinceNs == 0L) { lostSinceNs = now; resetForLoss = false }
                val lostFor = now - lostSinceNs
                // the world can shift when tracking comes back, so positions from before and after do not mix:
                // any loss longer than a flicker restarts the measurement
                if (lostFor > 150_000_000L && !resetForLoss) { resetForLoss = true; resetMeasurement() }
                if (lostFor > 300_000_000L && why != lastNotTrackingMsg) {  // no message for a short flicker
                    lastNotTrackingMsg = why
                    runOnUiThread { state.status = why; state.steady = false }
                }
                return
            }
            if (lostSinceNs != 0L || trackingSinceNs == 0L) trackingSinceNs = System.nanoTime()
            lostSinceNs = 0L
            lastNotTrackingMsg = ""
            val now = System.nanoTime()
            if (now - lastAnalysis < 200_000_000L || busy.get()) return
            lastAnalysis = now
            val image = try { frame.acquireCameraImage() } catch (e: Exception) { return }
            val depth = try { frame.acquireDepthImage16Bits() } catch (e: Exception) { null }
            // the depth image can stop updating while the camera moves on: note how long it has been the same
            if (depth != null && depth.timestamp != depthStamp) { depthStamp = depth.timestamp; depthSeenNs = now }
            val depthAgeMs = if (depth == null) Long.MAX_VALUE else (now - depthSeenNs) / 1_000_000
            val (hitPts, hitRanges) = hitTrunk(frame, camera.pose, viewW, viewH)
            val snap = try {
                val src = floatArrayOf(0f, 0f, image.width.toFloat(), 0f, 0f, image.height.toFloat())
                val dst = FloatArray(6)
                frame.transformCoordinates2d(Coordinates2d.IMAGE_PIXELS, src, Coordinates2d.VIEW, dst)
                val toView = floatArrayOf(
                    (dst[2] - dst[0]) / image.width, (dst[4] - dst[0]) / image.height, dst[0],
                    (dst[3] - dst[1]) / image.width, (dst[5] - dst[1]) / image.height, dst[1],
                )
                val tex = FloatArray(6)
                frame.transformCoordinates2d(Coordinates2d.IMAGE_PIXELS, src, Coordinates2d.TEXTURE_NORMALIZED, tex)
                val toTexture = floatArrayOf(
                    (tex[2] - tex[0]) / image.width, (tex[4] - tex[0]) / image.height, tex[0],
                    (tex[3] - tex[1]) / image.width, (tex[5] - tex[1]) / image.height, tex[1],
                )
                val pose = camera.pose
                val q = FloatArray(4).also { pose.getRotationQuaternion(it, 0) }
                // the ground: the lowest upward-facing plane at least half a metre below the phone
                val ground = s.getAllTrackables(Plane::class.java)
                    .filter { it.trackingState == TrackingState.TRACKING && it.subsumedBy == null &&
                              it.type == Plane.Type.HORIZONTAL_UPWARD_FACING && it.centerPose.ty() < pose.ty() - 0.5f }
                    .minOfOrNull { it.centerPose.ty().toDouble() } ?: Double.NaN
                Snapshot.from(image, depth, camera.imageIntrinsics, floatArrayOf(pose.tx(), pose.ty(), pose.tz()), q,
                    frame.timestamp, toView, ground, toTexture, hitPts, hitRanges, depthAgeMs)
            } catch (e: Exception) {
                null
            } finally {
                image.close()
                depth?.close()
            }
            if (snap == null) return
            busy.set(true)
            worker.execute {
                try {
                    val reading = analyzer.analyze(snap, distanceHint)
                    lastSnapshot = snap
                    track(snap, reading)
                } catch (e: Exception) {
                    runOnUiThread { state.status = "Error: ${e.message}" }
                } finally {
                    busy.set(false)
                }
            }
        }
    }

    /**
     * Both methods run on every frame, whatever the mode, so every saved tree has both numbers:
     *  live depth   the median DBH of the last steady frames (distance from ARCore depth)
     *  walk around  the trunk circle fitted to the edge lines seen from many places (ARCore camera positions)
     * The mode only decides which one is shown big and which one decides "locked".
     */
    private fun track(s: Snapshot, r: Reading) {
        var speed = 0.0
        var turn = 0.0
        lastPose?.let { (p, q) ->
            val dt = max((s.timestampNs - lastPoseTime) / 1e9, 1e-3)
            val dx = (s.position[0] - p[0]).toDouble(); val dy = (s.position[1] - p[1]).toDouble(); val dz = (s.position[2] - p[2]).toDouble()
            speed = sqrt(dx * dx + dy * dy + dz * dz) / dt
            val dot = abs(q[0] * s.rotation[0] + q[1] * s.rotation[1] + q[2] * s.rotation[2] + q[3] * s.rotation[3]).coerceAtMost(1f)
            turn = Math.toDegrees(2 * acos(dot.toDouble())) / dt
        }
        val gap = lastPoseTime != 0L && (s.timestampNs - lastPoseTime) > 500_000_000L
        val steady = !gap && lastPoseTime != 0L && speed < 0.05 && turn < 4.0
        lastPose = s.position to s.rotation
        lastPoseTime = s.timestampNs
        val blurred = gap || speed > 0.4 || turn > 40.0

        // live depth
        if (!state.walkAround && (speed > 0.25 || turn > 20.0)) window.clear()  // moved on to another tree
        if (r.ok && steady) {
            window.addLast(r.dbhM to r.distanceM)
            while (window.size > 15) window.removeFirst()
        }
        val dbhs = window.map { it.first * 100 }
        val liveDbh = if (dbhs.isNotEmpty()) TrunkMath.median(dbhs) else Double.NaN
        val liveSpread = TrunkMath.halfIqr(dbhs)
        val liveLocked = dbhs.size >= 8 && !liveSpread.isNaN() && liveSpread <= max(0.5, 0.03 * liveDbh)
        val liveDist = if (window.isNotEmpty()) TrunkMath.median(window.map { it.second }) else Double.NaN

        // walk around
        val v = r.view
        val pos = doubleArrayOf(s.position[0].toDouble(), s.position[2].toDouble())
        val moved = lastWalkPos?.let { kotlin.math.hypot(pos[0] - it[0], pos[1] - it[1]) } ?: Double.MAX_VALUE
        val stableTracking = System.nanoTime() - trackingSinceNs > 1_000_000_000L
        if (v != null && !blurred && stableTracking && moved >= 0.03 && walkViews.size < 400) { walkViews += v; lastWalkPos = pos }
        // a fit counts only if it is a believable trunk: radius up to 75 cm, every camera outside the trunk, 0.2 to 5 m away
        val fit = (if (walkViews.size >= 6) TrunkMath.fitCircle(walkViews) else null)?.takeIf { f ->
            f.r in 0.005..0.75 && walkViews.all { w ->
                val d = kotlin.math.hypot(w.px - f.cx, w.pz - f.cz); d > f.r + 0.1 && d < 5.0
            }
        }
        val span = fit?.spanDeg ?: 0.0
        val walkLocked = fit != null && span >= 30 && fit.used >= 8
        val walkDbh = fit?.let { 200 * it.r } ?: Double.NaN
        val walkDist = fit?.let { kotlin.math.hypot(pos[0] - it.cx, pos[1] - it.cz) } ?: Double.NaN
        distanceHint = when {  // walk-around first: it does not depend on the depth map
            !walkDist.isNaN() -> walkDist
            !liveDist.isNaN() -> liveDist
            r.ok -> r.distanceM
            else -> distanceHint
        }

        frameLog += String.format(Locale.US,
            "{\"t\":%d,\"speed\":%.3f,\"turn\":%.1f,\"ok\":%b,\"dbh_cm\":%s,\"dist_m\":%s,\"edges\":%b,\"x\":%.3f,\"z\":%.3f,\"model_ms\":%d,\"msg\":\"%s\"}",
            s.timestampNs / 1_000_000, speed, turn, r.ok, num(r.dbhM * 100), num(r.distanceM), v != null,
            s.position[0], s.position[2], r.modelMs, r.message.replace("\"", "'"))
        frameLog[frameLog.size - 1] = frameLog.last().dropLast(1) + String.format(Locale.US,
            ",\"ground_y\":%s,\"cam_y\":%.3f,\"from_ground\":%b}", num(s.groundY), s.position[1], r.fromGround)
        if (frameLog.size > 3000) frameLog.removeAt(0)

        val walkMode = state.walkAround
        val status = if (walkMode) when {
            v == null -> r.message
            blurred -> "Slower, please: the photo is blurred"
            fit == null -> "Walk slowly around the trunk, keep it in the cross (${walkViews.size} places)"
            span < 30 -> String.format(Locale.US, "Keep walking around: %.0f of 30 degrees", span)
            else -> "Done: you can save this tree (or walk further to check)"
        } else when {
            !r.ok -> r.message
            !steady -> "Hold steady"
            liveLocked -> "Locked: you can save this tree"
            else -> "Measuring ... keep still"
        }
        val mapPts = fit?.let { f ->
            FloatArray(2 * walkViews.size).also { a ->
                walkViews.forEachIndexed { i, w -> a[2 * i] = (w.px - f.cx).toFloat(); a[2 * i + 1] = (w.pz - f.cz).toFloat() }
            }
        }
        runOnUiThread {
            state.reading = r
            lastEdges = r.edges.takeIf { it.size == 2 }
            state.steady = steady
            state.modelMs = r.modelMs
            state.liveDbhCm = liveDbh
            state.walkDbhCm = walkDbh
            state.walkViews = walkViews.size
            state.walkSpanDeg = span
            state.walkRmsCm = fit?.rmsCm ?: Double.NaN
            state.walkRadius = fit?.r ?: Double.NaN
            state.walkMap = mapPts
            if (walkMode) {
                state.dbhCm = walkDbh; state.spreadCm = fit?.rmsCm ?: Double.NaN; state.distanceM = walkDist
                state.frames = fit?.used ?: 0; state.locked = walkLocked
            } else {
                state.dbhCm = liveDbh; state.spreadCm = liveSpread; state.distanceM = liveDist
                state.frames = dbhs.size; state.locked = liveLocked
            }
            state.status = status
        }
    }

    private fun num(x: Double) = if (x.isNaN()) "null" else String.format(Locale.US, "%.4f", x)

    private fun resetMeasurement() {
        worker.execute {
            window.clear(); walkViews.clear(); lastWalkPos = null; frameLog.clear(); distanceHint = Double.NaN
            runOnUiThread {
                state.dbhCm = Double.NaN; state.spreadCm = Double.NaN; state.distanceM = Double.NaN
                state.frames = 0; state.locked = false; state.walkViews = 0; state.walkSpanDeg = 0.0
                state.walkMap = null; state.walkRadius = Double.NaN
                state.liveDbhCm = Double.NaN; state.walkDbhCm = Double.NaN
            }
        }
    }

    @SuppressLint("MissingPermission")
    private fun lastLocation(): Pair<Double, Double>? {
        val granted = listOf(Manifest.permission.ACCESS_FINE_LOCATION, Manifest.permission.ACCESS_COARSE_LOCATION)
            .any { ContextCompat.checkSelfPermission(this, it) == PackageManager.PERMISSION_GRANTED }
        if (!granted) return null
        val lm = getSystemService(LOCATION_SERVICE) as LocationManager
        val loc = lm.getProviders(true).mapNotNull { try { lm.getLastKnownLocation(it) } catch (e: Exception) { null } }
            .maxByOrNull { it.time } ?: return null
        if (System.currentTimeMillis() - loc.time > 2 * 60_000) return null  // older than 2 minutes: another place
        return loc.latitude to loc.longitude
    }

    private fun saveTree(note: String) {
        val dbh = state.dbhCm
        if (dbh.isNaN()) return
        val rec = TreeRecord(
            time = "", mode = if (state.walkAround) "walk-around" else "live depth", dbhCm = dbh,
            spreadCm = state.spreadCm, distanceM = state.distanceM, frames = state.frames,
            liveDbhCm = state.liveDbhCm, walkDbhCm = state.walkDbhCm, walkSpanDeg = state.walkSpanDeg,
            walkPlaces = state.walkViews, lat = null, lon = null, note = note, photo = "", log = "",
        )
        val snap = lastSnapshot
        val loc = lastLocation()
        worker.execute {  // the frame log and the walk-around lines belong to this thread
            val bmp = try { snap?.uprightBitmap() } catch (e: Exception) { null }
            val walk = walkViews.map {
                String.format(Locale.US, "{\"walk_place\":[%.4f,%.4f],\"d1\":[%.5f,%.5f],\"d2\":[%.5f,%.5f]}",
                    it.px, it.pz, it.d1[0], it.d1[1], it.d2[0], it.d2[1])
            }
            try {
                store.save(rec.copy(lat = loc?.first, lon = loc?.second), bmp, frameLog.toList() + walk)
                runOnUiThread { Toast.makeText(this, String.format(Locale.US, "Saved: DBH %.1f cm", dbh), Toast.LENGTH_SHORT).show() }
            } catch (e: Exception) {
                runOnUiThread { Toast.makeText(this, "Save failed: ${e.message}", Toast.LENGTH_LONG).show() }
            }
            resetMeasurement()  // the next tree starts from nothing
        }
    }

    @Composable
    private fun App() {
        var showTrees by remember { mutableStateOf(false) }
        if (showTrees) TreeList(onBack = { showTrees = false }) else MeasureScreen(onTrees = { showTrees = true })
    }

    @Composable
    private fun MeasureScreen(onTrees: () -> Unit) {
        var askNote by remember { mutableStateOf(false) }
        var help by remember { mutableStateOf(false) }
        var note by remember { mutableStateOf("") }
        Box(Modifier.fillMaxSize()) {
            AndroidView(factory = { glView }, modifier = Modifier.fillMaxSize())
            Canvas(Modifier.fillMaxSize()) {
                // aiming cross: breast height is the middle of the photo
                val c = Offset(size.width / 2, size.height / 2)
                drawLine(Color(0xCCFFFFFF), c.copy(x = c.x - 40f), c.copy(x = c.x + 40f), strokeWidth = 3f)
                drawLine(Color(0xCCFFFFFF), c.copy(y = c.y - 40f), c.copy(y = c.y + 40f), strokeWidth = 3f)
                val map = state.walkMap
                if (state.walkAround && map != null && !state.walkRadius.isNaN()) {
                    // top-down map: the fitted trunk (green circle) and where the phone was (dots), 1.5 m across
                    val box = 260f
                    val o = Offset(30f, size.height - box - 420f)
                    drawRect(Color(0xAA000000), o, androidx.compose.ui.geometry.Size(box, box))
                    val mid = Offset(o.x + box / 2, o.y + box / 2)
                    val pxPerM = box / 1.5f
                    drawCircle(Color(0xFF00E676), (state.walkRadius * pxPerM).toFloat().coerceAtLeast(3f), mid, style = Stroke(3f))
                    var i = 0
                    while (i + 1 < map.size) {
                        val p = Offset(mid.x + map[i] * pxPerM, mid.y + map[i + 1] * pxPerM)
                        if (p.x in o.x..(o.x + box) && p.y in o.y..(o.y + box)) drawCircle(Color.White, 4f, p)
                        i += 2
                    }
                }
                val r = state.reading ?: return@Canvas
                val m = r.maskPoints
                var k = 0
                while (k + 1 < m.size) { drawCircle(Color(0x5500E5FF), 5f, Offset(m[k], m[k + 1])); k += 2 }
                if (r.strip.size == 4) {
                    val path = Path().apply {
                        moveTo(r.strip[0].first, r.strip[0].second)
                        r.strip.drop(1).forEach { lineTo(it.first, it.second) }
                        close()
                    }
                    drawPath(path, Color(0x66FFFFFF), style = Stroke(width = 4f))
                }
                if (r.edges.size == 2) {
                    val c = if (state.locked) Color(0xFF00E676) else if (r.ok) Color(0xFFFFD600) else Color(0xFFFF5252)
                    val a = Offset(r.edges[0].first, r.edges[0].second)
                    val b = Offset(r.edges[1].first, r.edges[1].second)
                    drawLine(c, a, b, strokeWidth = 6f)
                    drawCircle(c, 14f, a)
                    drawCircle(c, 14f, b)
                }
            }
            Column(
                Modifier.align(Alignment.TopCenter).safeDrawingPadding().padding(12.dp).fillMaxWidth()
                    .background(Color(0xAA000000), RoundedCornerShape(12.dp)).padding(14.dp)
            ) {
                Text(state.status, color = Color.White, fontSize = 16.sp)
                Spacer(Modifier.height(6.dp))
                val dbh = state.dbhCm
                Text(
                    if (dbh.isNaN()) "DBH  --" else String.format(Locale.US, "DBH  %.1f cm", dbh) +
                        (if (state.spreadCm.isNaN()) "" else String.format(Locale.US, "  ± %.1f", state.spreadCm)),
                    color = if (state.locked) Color(0xFF00E676) else Color.White, fontSize = 30.sp,
                )
                Text(
                    (if (state.distanceM.isNaN()) "Distance  --" else String.format(Locale.US, "Distance  %.2f m", state.distanceM)) +
                        (if (state.walkAround) String.format(Locale.US, "    %d places, %.0f°", state.walkViews, state.walkSpanDeg)
                         else "    frames ${state.frames}" + if (state.steady) "    steady" else "") +
                        "    model ${state.modelMs} ms" +
                        (if (state.reading?.fromGround == true) "\nBreast height: 1.3 m above the ground"
                         else "\nBreast height: photo centre (no ground found yet)"),
                    color = Color(0xFFDDDDDD), fontSize = 14.sp,
                )
                Text(
                    "Live depth " + (if (state.liveDbhCm.isNaN()) "--" else String.format(Locale.US, "%.1f cm", state.liveDbhCm)) +
                        "    Walk around " + (if (state.walkDbhCm.isNaN()) "--" else String.format(Locale.US, "%.1f cm", state.walkDbhCm)),
                    color = Color(0xFFBBBBBB), fontSize = 13.sp,
                )
                Spacer(Modifier.height(8.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    val modes = listOf(false to "Live (depth)", true to "Walk around")
                    for ((walk, label) in modes) {
                        if (state.walkAround == walk) Button(onClick = {}) { Text(label) }
                        else OutlinedButton(onClick = { state.walkAround = walk; resetMeasurement() }) { Text(label, color = Color.White) }
                    }
                }
            }
            Row(
                Modifier.align(Alignment.BottomCenter).safeDrawingPadding().padding(16.dp).fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceEvenly,
            ) {
                val pad = androidx.compose.foundation.layout.PaddingValues(horizontal = 10.dp, vertical = 6.dp)
                val light = Modifier.background(Color(0xCCFFFFFF), RoundedCornerShape(24.dp))
                OutlinedButton(onClick = onTrees, modifier = light, contentPadding = pad) { Text("Trees", fontSize = 13.sp) }
                Button(onClick = { note = ""; askNote = true }, enabled = !state.dbhCm.isNaN(), contentPadding = pad,
                    colors = androidx.compose.material3.ButtonDefaults.buttonColors(
                        disabledContainerColor = Color(0xCC555555), disabledContentColor = Color(0xFFCCCCCC))) {
                    Text(if (state.locked) "Save tree" else "Save anyway", fontSize = 13.sp)
                }
                OutlinedButton(onClick = { help = true }, modifier = light, contentPadding = pad) { Text("Help", fontSize = 13.sp) }
                OutlinedButton(onClick = { resetMeasurement() }, modifier = light, contentPadding = pad) { Text("Reset", fontSize = 13.sp) }
            }
        }
        if (help) {
            AlertDialog(
                onDismissRequest = { help = false },
                title = { Text("How to measure") },
                text = {
                    Text(
                        "1. Hold the phone upright at chest height, 0.5 to 1.5 m from the trunk, trunk through the cross.\n" +
                        "2. Wait for tracking: good light, some detail in view. Slide the phone slowly sideways at first.\n" +
                        "3. Live (depth): keep still until it says Locked, then Save tree.\n" +
                        "4. Walk around: walk slowly around the trunk, keeping it in the cross, until it says Done " +
                        "(30 degrees or more). The map shows where you stood and the trunk.\n" +
                        "5. Both methods are measured and saved every time. Write the tape value in the note " +
                        "(for example: tape 23.5) to compare later.\n\n" +
                        "White box: the strip the model reads. Blue dots: trunk it found. Line: trunk edges " +
                        "(yellow measuring, green locked, red problem). Breast height is 1.3 m above the ground " +
                        "once the phone has seen the ground."
                    )
                },
                confirmButton = { TextButton(onClick = { help = false }) { Text("OK") } },
            )
        }
        if (askNote) {
            AlertDialog(
                onDismissRequest = { askNote = false },
                title = { Text(String.format(Locale.US, "Save tree: %.1f cm", state.dbhCm)) },
                text = { OutlinedTextField(note, { note = it }, label = { Text("Note (e.g. tape 23.5 cm, species)") }) },
                confirmButton = { TextButton(onClick = { saveTree(note); askNote = false }) { Text("Save") } },
                dismissButton = { TextButton(onClick = { askNote = false }) { Text("Cancel") } },
            )
        }
    }

    @Composable
    private fun TreeList(onBack: () -> Unit) {
        val trees = remember { store.all() }
        Column(Modifier.fillMaxSize().safeDrawingPadding().padding(16.dp)) {
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                OutlinedButton(onClick = onBack) { Text("Back") }
                Button(onClick = {
                    store.shareCsvIntent()?.let { startActivity(it) }
                        ?: Toast.makeText(this@MainActivity, "No trees saved yet", Toast.LENGTH_SHORT).show()
                }) { Text("Export CSV") }
            }
            Spacer(Modifier.height(12.dp))
            Text("${trees.size} trees saved", fontSize = 18.sp)
            Spacer(Modifier.height(8.dp))
            LazyColumn(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                items(trees) { t ->
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        val bmp = remember(t.photo) {
                            store.photoFile(t.photo)?.let { f ->
                                BitmapFactory.decodeFile(f.path, BitmapFactory.Options().apply { inSampleSize = 8 })
                            }
                        }
                        if (bmp != null) Image(bmp.asImageBitmap(), null, Modifier.size(72.dp))
                        Spacer(Modifier.size(12.dp))
                        Column {
                            Text(String.format(Locale.US, "DBH %.1f cm  (± %.1f)  %s", t.dbhCm, t.spreadCm, t.mode), fontSize = 18.sp)
                            Text(String.format(Locale.US, "live depth %.1f   walk around %.1f (%.0f°)", t.liveDbhCm, t.walkDbhCm, t.walkSpanDeg), fontSize = 12.sp)
                            Text(String.format(Locale.US, "%s   distance %.2f m   %d frames", t.time, t.distanceM, t.frames), fontSize = 12.sp)
                            if (t.note.isNotBlank()) Text(t.note, fontSize = 13.sp)
                        }
                    }
                }
            }
        }
    }
}
