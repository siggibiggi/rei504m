package `is`.hi.treedbh

import android.Manifest
import android.annotation.SuppressLint
import android.content.pm.PackageManager
import android.graphics.BitmapFactory
import android.location.LocationManager
import android.opengl.GLES20
import android.opengl.GLSurfaceView
import android.os.Bundle
import android.util.Log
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
import com.google.ar.core.Frame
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
    var locked by mutableStateOf(false)
    var walkViews by mutableStateOf(0)
    var walkSpanDeg by mutableStateOf(0.0)
    var walkRmsCm by mutableStateOf(Double.NaN)
    var modelMs by mutableStateOf(0L)
    var walkMap by mutableStateOf<FloatArray?>(null)   // camera places relative to the trunk centre (x, z pairs, m)
    var walkRadius by mutableStateOf(Double.NaN)       // fitted trunk radius (m)
    var keyframes by mutableStateOf(0)                 // photos kept for the capture
    var saving by mutableStateOf(false)                // a save is running: no second save of the same tree
    var quickDbhCm by mutableStateOf(Double.NaN)       // quick one-photo estimate (distance model), median of the last 5
    var quickDistM by mutableStateOf(Double.NaN)
    var quickStatus by mutableStateOf("Quick estimate: loading the models ...")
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
    private val slow = Executors.newSingleThreadExecutor()     // the quick estimate's two big models (about 1 s)
    private val slowBusy = AtomicBoolean(false)
    @Volatile private var estimator: DistanceEstimator? = null // set and used on `slow`; others only check for null
    private val quick = ArrayDeque<Pair<Double, Double>>()     // (dbh cm, distance m) of the last estimates, on `slow`
    @Volatile private var quickDist = Double.NaN
    @Volatile private var quickDbh = Double.NaN
    @Volatile private var quickGeneration = 0                  // bumped by a reset: older estimates are dropped
    private var lastQuickNs = 0L
    private var lastLogMs = 0L
    private val state = MeasureState()
    private var displayRotation = 0
    @Volatile private var lastSnapshot: Snapshot? = null
    @Volatile private var lostSinceNs = 0L                     // when tracking was lost (0: tracking)
    @Volatile private var trackingSinceNs = 0L                 // when tracking (re)started
    @Volatile private var losses = 0                           // tracking losses (any length), for the log
    @Volatile private var notTrackedFrames = 0
    @Volatile private var trackedFrames = 0
    private var resetForLoss = false
    private var lastNotTrackingMsg = ""
    private var lastPose: Pair<FloatArray, FloatArray>? = null
    private var lastPoseTime = 0L
    private var lastAnalysis = 0L
    private val walkViews = ArrayList<TrunkMath.View2D>()      // edge lines from many places
    private val keyframes = ArrayList<Snapshot>()              // photos kept for the capture, at least KEY_STEP_M apart
    private var lastKeyPos: DoubleArray? = null
    private var keyStep = KEY_STEP_M                           // doubles each time the kept photos are thinned
    private var lastGoodFit: TrunkMath.Circle? = null          // the last believable fit (a bad frame does not drop it)
    private var lastGroundY = Double.NaN
    private var lastWalkPos: DoubleArray? = null
    @Volatile private var distanceHint = Double.NaN            // last trunk distance, to place breast height
    private val frameLog = ArrayList<String>()                 // every analysed frame since the last reset (JSON lines)

    private val permissions = registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) {
        if (it[Manifest.permission.CAMERA] != true) state.status = "The camera permission is needed to measure"
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        window.addFlags(android.view.WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)  // no sleep while measuring
        analyzer = TrunkAnalyzer(this)
        store = TreeStore(this)
        slow.execute {
            val e = try { DistanceEstimator.create(this) } catch (e: Throwable) { null }  // also out of memory
            estimator = e
            runOnUiThread {
                state.quickStatus = if (e == null) "Quick estimate: off (model files not in this app)" else "Quick estimate: --"
            }
        }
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
                        // no depth, like Orb Vision: camera positions and photos only. (Tested 16 Nov: depth on did not
                        // make ARCore's tracking any steadier on the S24, about 6 losses a second either way.)
                        depthMode = Config.DepthMode.DISABLED
                        focusMode = Config.FocusMode.AUTO
                        updateMode = Config.UpdateMode.LATEST_CAMERA_IMAGE
                        planeFindingMode = Config.PlaneFindingMode.HORIZONTAL  // the ground, for breast height
                    }
                    s.configure(config)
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
        slow.execute { estimator?.close() }
        slow.shutdown()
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
                notTrackedFrames++
                if (lostSinceNs == 0L) { lostSinceNs = now; resetForLoss = false; losses++ }
                val lostFor = now - lostSinceNs
                // the world can shift when tracking comes back, so positions from before and after do not mix:
                // any loss longer than a flicker restarts the measurement
                if (lostFor > 150_000_000L && !resetForLoss) { resetForLoss = true; resetMeasurement() }
                if (lostFor > 300_000_000L && why != lastNotTrackingMsg) {  // no message for a short flicker
                    lastNotTrackingMsg = why
                    runOnUiThread { state.status = why; state.reading = null }  // no old trunk drawn while lost
                    Log.i(TAG, "not tracking: $why")
                }
                return
            }
            // a flicker (lost under 150 ms, no reset) does not restart the 1 s of stable tracking; a real loss does
            if (trackingSinceNs == 0L || (lostSinceNs != 0L && resetForLoss)) trackingSinceNs = System.nanoTime()
            lostSinceNs = 0L
            trackedFrames++
            lastNotTrackingMsg = ""
            val now = System.nanoTime()
            if (now - lastAnalysis < 200_000_000L || busy.get()) return
            lastAnalysis = now
            val image = try { frame.acquireCameraImage() } catch (e: Exception) { return }
            val snap = try {
                val src = floatArrayOf(0f, 0f, image.width.toFloat(), 0f, 0f, image.height.toFloat())
                val dst = FloatArray(6)
                frame.transformCoordinates2d(Coordinates2d.IMAGE_PIXELS, src, Coordinates2d.VIEW, dst)
                val toView = floatArrayOf(
                    (dst[2] - dst[0]) / image.width, (dst[4] - dst[0]) / image.height, dst[0],
                    (dst[3] - dst[1]) / image.width, (dst[5] - dst[1]) / image.height, dst[1],
                )
                val pose = camera.pose
                val q = FloatArray(4).also { pose.getRotationQuaternion(it, 0) }
                // the ground: the lowest upward-facing plane at least half a metre below the phone
                val ground = s.getAllTrackables(Plane::class.java)
                    .filter { it.trackingState == TrackingState.TRACKING && it.subsumedBy == null &&
                              it.type == Plane.Type.HORIZONTAL_UPWARD_FACING && it.centerPose.ty() < pose.ty() - 0.5f }
                    .minOfOrNull { it.centerPose.ty().toDouble() } ?: Double.NaN
                Snapshot.from(image, camera.imageIntrinsics, floatArrayOf(pose.tx(), pose.ty(), pose.tz()), q,
                    frame.timestamp, toView, ground)
            } catch (e: Exception) {
                null
            } finally {
                image.close()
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
     * Walk around: the trunk circle fitted to the edge lines seen from many places (ARCore camera positions, no
     * depth), the project's two-step method. Photos at least KEY_STEP_M apart are kept, so 7 spread around the trunk
     * can be saved with their cameras, like Orb's trees.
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
        lastPose = s.position to s.rotation
        lastPoseTime = s.timestampNs
        val blurred = gap || speed > 0.4 || turn > 40.0
        if (!s.groundY.isNaN()) lastGroundY = s.groundY

        val v = r.view
        val pos = doubleArrayOf(s.position[0].toDouble(), s.position[2].toDouble())
        val moved = lastWalkPos?.let { kotlin.math.hypot(pos[0] - it[0], pos[1] - it[1]) } ?: Double.MAX_VALUE
        val stableTracking = System.nanoTime() - trackingSinceNs > 1_000_000_000L
        val usable = v != null && !blurred && stableTracking
        if (usable && moved >= 0.03 && walkViews.size < 400) { walkViews += v!!; lastWalkPos = pos }
        val movedKey = lastKeyPos?.let { kotlin.math.hypot(pos[0] - it[0], pos[1] - it[1]) } ?: Double.MAX_VALUE
        if (usable && movedKey >= keyStep) {
            keyframes += s; lastKeyPos = pos
            if (keyframes.size > MAX_KEYFRAMES) {  // keep every second one, and from now on keep photos twice as far
                val thinned = keyframes.filterIndexed { i, _ -> i % 2 == 0 }  // apart: still even over the whole walk
                keyframes.clear(); keyframes.addAll(thinned)
                keyStep *= 2
            }
        }
        // a fit counts only if it is a believable trunk: radius up to 75 cm, every camera outside the trunk, 0.2 to 5 m away
        val fit = (if (walkViews.size >= 6) TrunkMath.fitCircle(walkViews) else null)?.takeIf { f ->
            f.r in 0.005..0.75 && walkViews.all { w ->
                val d = kotlin.math.hypot(w.px - f.cx, w.pz - f.cz); d > f.r + 0.1 && d < 5.0
            }
        }
        if (fit != null) lastGoodFit = fit
        val span = fit?.spanDeg ?: 0.0
        val locked = fit != null && span >= MIN_SPAN_DEG && fit.used >= 8
        val dbh = fit?.let { 200 * it.r } ?: Double.NaN
        val dist = fit?.let { kotlin.math.hypot(pos[0] - it.cx, pos[1] - it.cz) } ?: Double.NaN
        // breast height needs the trunk's distance: the walk-around circle once there is one, else the quick estimate
        distanceHint = if (!dist.isNaN()) dist else if (!quickDist.isNaN()) quickDist else distanceHint
        val now = System.nanoTime()
        if (r.ok && !blurred && estimator != null && now - lastQuickNs > QUICK_EVERY_NS && slowBusy.compareAndSet(false, true)) {
            lastQuickNs = now
            val angle = r.angleRad
            val gen = quickGeneration
            slow.execute {
                try {
                    val d = estimator?.distance(s) ?: Double.NaN
                    if (gen == quickGeneration && d.isFinite() && d in 0.1..5.0 && angle.isFinite()) {
                        // a reset clears quick on this same thread, so after this check nothing old can come back
                        quick.addLast(200 * d * kotlin.math.sin(angle / 2) to d)  // DBH = 2 D sin(a/2), in cm
                        while (quick.size > 5) quick.removeFirst()
                        quickDbh = TrunkMath.median(quick.map { it.first })
                        quickDist = TrunkMath.median(quick.map { it.second })
                        val (qd, qm) = quickDbh to quickDist
                        runOnUiThread {
                            state.quickDbhCm = qd; state.quickDistM = qm
                            state.quickStatus = String.format(Locale.US,
                                "Quick estimate (one photo, rough): %.1f cm at %.2f m", qd, qm)
                        }
                    }
                } catch (e: Throwable) {
                    runOnUiThread { state.quickStatus = "Quick estimate failed: ${e.message}" }
                } finally {
                    slowBusy.set(false)
                }
            }
        }

        frameLog += String.format(Locale.US,
            "{\"t\":%d,\"speed\":%.3f,\"turn\":%.1f,\"ok\":%b,\"edges\":%b,\"x\":%.3f,\"y\":%.3f,\"z\":%.3f," +
                "\"ground_y\":%s,\"from_ground\":%b,\"dbh_cm\":%s,\"span_deg\":%.1f,\"model_ms\":%d,\"msg\":\"%s\"}",
            s.timestampNs / 1_000_000, speed, turn, r.ok, v != null, s.position[0], s.position[1], s.position[2],
            num(s.groundY), r.fromGround, num(dbh), span, r.modelMs, r.message.replace("\"", "'"))
        if (frameLog.size > 3000) frameLog.removeAt(0)

        val status = when {
            !r.ok -> r.message
            blurred -> "Slower, please: the photo is blurred"
            fit == null -> "Walk slowly around the trunk, keep it in the cross (${walkViews.size} places)"
            span < MIN_SPAN_DEG -> String.format(Locale.US, "Keep walking around: %.0f of %.0f degrees", span, MIN_SPAN_DEG)
            span < GOOD_SPAN_DEG -> "You can save now. Walking on to 60 to 90 degrees makes it more exact"
            else -> "Done: save this tree"
        }
        val mapPts = fit?.let { f ->
            FloatArray(2 * walkViews.size).also { a ->
                walkViews.forEachIndexed { i, w -> a[2 * i] = (w.px - f.cx).toFloat(); a[2 * i + 1] = (w.pz - f.cz).toFloat() }
            }
        }
        val keys = keyframes.size
        val nowMs = System.currentTimeMillis()
        if (nowMs - lastLogMs >= 1000) {  // once a second, for watching a test live: adb logcat -s TreeDBH
            lastLogMs = nowMs
            Log.i(TAG, String.format(Locale.US,
                "ok=%b edges=%b trunk_px=%d msg='%s' | speed %.2f m/s turn %.0f deg/s blurred=%b | places %d span %.0f " +
                    "fit %s rms %s | photos %d | quick %s at %s m | model %d ms | ground %b | tracking %.1f s, losses %d, " +
                    "frames tracked %d lost %d, usable %b moved %.3f",
                r.ok, v != null, r.maskPoints.size / 2, r.message, speed, turn, blurred, walkViews.size, span,
                num(dbh), num(fit?.rmsCm ?: Double.NaN), keys, num(quickDbh), num(quickDist), r.modelMs, r.fromGround,
                (System.nanoTime() - trackingSinceNs) / 1e9, losses, trackedFrames, notTrackedFrames, usable,
                if (moved == Double.MAX_VALUE) -1.0 else moved))
        }
        runOnUiThread {
            state.reading = r
            state.modelMs = r.modelMs
            state.walkViews = walkViews.size
            state.walkSpanDeg = span
            state.walkRmsCm = fit?.rmsCm ?: Double.NaN
            state.walkRadius = fit?.r ?: Double.NaN
            state.walkMap = mapPts
            state.dbhCm = dbh; state.spreadCm = fit?.rmsCm ?: Double.NaN; state.distanceM = dist
            state.frames = fit?.used ?: 0; state.locked = locked
            state.keyframes = keys
            state.status = status
        }
    }

    private fun num(x: Double) = if (x.isNaN()) "null" else String.format(Locale.US, "%.4f", x)

    private fun resetMeasurement() {
        worker.execute {
            walkViews.clear(); lastWalkPos = null; frameLog.clear(); distanceHint = Double.NaN
            keyframes.clear(); lastKeyPos = null; keyStep = KEY_STEP_M; lastGoodFit = null; lastGroundY = Double.NaN
            quickGeneration++; quickDist = Double.NaN; quickDbh = Double.NaN
            try {  // on the slow thread, after any estimate still running, so its values cannot survive the reset
                slow.execute { quick.clear(); quickDist = Double.NaN; quickDbh = Double.NaN }
            } catch (e: java.util.concurrent.RejectedExecutionException) {}  // the app is closing
            runOnUiThread {
                state.dbhCm = Double.NaN; state.spreadCm = Double.NaN; state.distanceM = Double.NaN
                state.frames = 0; state.locked = false; state.walkViews = 0; state.walkSpanDeg = 0.0
                state.walkMap = null; state.walkRadius = Double.NaN; state.keyframes = 0; state.saving = false
                state.quickDbhCm = Double.NaN; state.quickDistM = Double.NaN
                if (estimator != null) state.quickStatus = "Quick estimate: --"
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
        if (state.dbhCm.isNaN() || state.saving) return
        state.saving = true
        val loc = lastLocation()
        worker.execute {  // the fit, the frame log, the walk-around lines and the kept photos belong to this thread
            val fit = lastGoodFit
            if (fit == null) { runOnUiThread { state.saving = false }; return@execute }
            val dbh = 200 * fit.r  // every saved number comes from this one fit
            val dist = lastWalkPos?.let { kotlin.math.hypot(it[0] - fit.cx, it[1] - fit.cz) } ?: Double.NaN
            val rec = TreeRecord(
                time = "", dbhCm = dbh, fitRmsCm = fit.rmsCm, distanceM = dist, places = fit.used,
                spanDeg = fit.spanDeg, quickDbhCm = quickDbh, lat = null, lon = null, note = note, photo = "", log = "",
                capture = "",
            )
            val bearings = keyframes.map {
                Math.toDegrees(kotlin.math.atan2(it.position[2] - fit.cz, it.position[0] - fit.cx))
            }
            val photos = TrunkMath.spreadPicks(bearings, CAPTURE_PHOTOS).map { keyframes[it] }
            val bmp = try { (photos.getOrNull(photos.size / 2) ?: lastSnapshot)?.uprightBitmap() } catch (e: Exception) { null }
            val walk = walkViews.map {
                String.format(Locale.US, "{\"walk_place\":[%.4f,%.4f],\"d1\":[%.5f,%.5f],\"d2\":[%.5f,%.5f]}",
                    it.px, it.pz, it.d1[0], it.d1[1], it.d2[0], it.d2[1])
            }
            try {
                store.save(rec.copy(lat = loc?.first, lon = loc?.second), bmp, frameLog.toList() + walk, photos,
                    doubleArrayOf(fit.cx, fit.cz), fit.r, lastGroundY)
                runOnUiThread {
                    Toast.makeText(this, String.format(Locale.US, "Saved: DBH %.1f cm, %d photos", dbh, photos.size),
                        Toast.LENGTH_SHORT).show()
                }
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
                if (map != null && !state.walkRadius.isNaN()) {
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
                Spacer(Modifier.height(6.dp))
                // how far around the trunk: the bar is full at 90 degrees, the white mark at 30 is the least for a DBH
                val span = state.walkSpanDeg.toFloat()
                Box(Modifier.fillMaxWidth().height(10.dp).background(Color(0x55FFFFFF), RoundedCornerShape(5.dp))) {
                    Box(Modifier.fillMaxWidth((span / FULL_SPAN_DEG).coerceIn(0f, 1f)).height(10.dp).background(
                        when {
                            span >= GOOD_SPAN_DEG -> Color(0xFF00E676)
                            span >= MIN_SPAN_DEG -> Color(0xFFFFD600)
                            else -> Color(0xFFFF8A65)
                        }, RoundedCornerShape(5.dp)))
                    Box(Modifier.fillMaxWidth((MIN_SPAN_DEG / FULL_SPAN_DEG).toFloat()).height(10.dp)) {
                        Box(Modifier.align(Alignment.CenterEnd).size(2.dp, 10.dp).background(Color.White))
                    }
                }
                Text(
                    String.format(Locale.US, "Around the trunk %.0f° (least 30, best 60 to 90)    %d places    %d photos",
                        state.walkSpanDeg, state.walkViews, state.keyframes) +
                        "\n" + (if (state.distanceM.isNaN()) "Distance  --" else String.format(Locale.US, "Distance  %.2f m", state.distanceM)) +
                        "    model ${state.modelMs} ms" +
                        (if (state.reading?.fromGround == true) "\nBreast height: 1.3 m above the ground"
                         else "\nBreast height: photo centre (no ground found yet)"),
                    color = Color(0xFFDDDDDD), fontSize = 13.sp,
                )
                Text(state.quickStatus, color = Color(0xFFBBBBBB), fontSize = 13.sp)
            }
            Row(
                Modifier.align(Alignment.BottomCenter).safeDrawingPadding().padding(16.dp).fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceEvenly,
            ) {
                val pad = androidx.compose.foundation.layout.PaddingValues(horizontal = 10.dp, vertical = 6.dp)
                val light = Modifier.background(Color(0xCCFFFFFF), RoundedCornerShape(24.dp))
                OutlinedButton(onClick = onTrees, modifier = light, contentPadding = pad) { Text("Trees", fontSize = 13.sp) }
                Button(onClick = { note = ""; askNote = true }, enabled = !state.dbhCm.isNaN() && !state.saving, contentPadding = pad,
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
                        "3. Walk slowly around the trunk, keeping it in the cross. The bar shows how far around you are: " +
                        "30 degrees is the least, 60 to 90 degrees is best. The map shows where you stood and the trunk.\n" +
                        "4. Save tree. The app keeps 7 photos spread around the trunk with the camera positions, like " +
                        "Orb's trees. No depth is used. Write the tape value in the note (for example: tape 23.5).\n" +
                        "5. The quick estimate under the bar comes from one photo at a time (a model trained on Orb's " +
                        "synthetic trees guesses the distance). It is rough: the walk-around DBH is the measurement.\n\n" +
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
                            Text(String.format(Locale.US, "DBH %.1f cm  (fit ± %.1f)", t.dbhCm, t.fitRmsCm), fontSize = 18.sp)
                            Text(String.format(Locale.US, "%.0f° around   %d places   distance %.2f m", t.spanDeg, t.places,
                                t.distanceM) + if (t.quickDbhCm.isNaN()) "" else String.format(Locale.US, "   quick %.1f cm",
                                t.quickDbhCm), fontSize = 12.sp)
                            Text(t.time + if (t.capture.isNotBlank()) "   photos: ${t.capture}" else "", fontSize = 12.sp)
                            if (t.note.isNotBlank()) Text(t.note, fontSize = 13.sp)
                        }
                    }
                }
            }
        }
    }

    companion object {
        const val MIN_SPAN_DEG = 30.0     // least walked around the trunk for a DBH (Haukadalur: 6 degrees is too little)
        const val GOOD_SPAN_DEG = 60.0
        const val FULL_SPAN_DEG = 90f
        const val KEY_STEP_M = 0.05       // kept photos at least 5 cm apart
        const val MAX_KEYFRAMES = 60
        const val TAG = "TreeDBH"
        const val CAPTURE_PHOTOS = 7      // like Orb's 7 photos per tree
        const val QUICK_EVERY_NS = 1_500_000_000L  // the quick estimate at most every 1.5 s
    }
}
