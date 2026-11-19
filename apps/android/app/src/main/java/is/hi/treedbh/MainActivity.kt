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
import android.graphics.Bitmap
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.foundation.clickable
import androidx.compose.foundation.lazy.LazyRow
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
    var groundFound by mutableStateOf(false)          // ARCore has found the ground: breast height is placed from it
    var thumbs by mutableStateOf<List<ImageBitmap>>(emptyList())  // the last photos kept (newest last)
    var autoSaved by mutableStateOf("")                // the last auto-saved tree, shown for a moment
}

/** The user's settings, kept between runs. Read on the analysis thread too, so plain volatile fields. */
class Settings(private val prefs: android.content.SharedPreferences) {
    @Volatile var breastHeight = Math.round(prefs.getFloat("breast_height", 1.3f) * 100) / 100.0
    @Volatile var autoSave = prefs.getBoolean("auto_save", false)
    @Volatile var vibrate = prefs.getBoolean("vibrate", true)
    @Volatile var targetSpan = Math.round(prefs.getFloat("target_span", 60f)).toDouble()

    fun store() = prefs.edit().putFloat("breast_height", breastHeight.toFloat()).putBoolean("auto_save", autoSave)
        .putBoolean("vibrate", vibrate).putFloat("target_span", targetSpan.toFloat()).apply()
}

class MainActivity : ComponentActivity() {
    private var session: Session? = null
    private var installRequested = false
    private lateinit var glView: GLSurfaceView
    private val background = BackgroundRenderer()
    private lateinit var analyzer: TrunkAnalyzer
    private lateinit var store: TreeStore
    private lateinit var settings: Settings
    @Volatile private var dialogOpen = false                   // no auto-save while the user is typing
    private var targetReached = false                          // buzzed once when the walk reached the target
    private var autoSaveDone = false                           // an auto-save was started for this tree
    @Volatile private var dialogFit: TrunkMath.Circle? = null  // the fit shown when the save dialog was opened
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
    private var lastFrameTs = 0L
    private var lastGlLogMs = 0L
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
    @Volatile private var lastGoodFit: TrunkMath.Circle? = null // the last believable fit (a bad frame does not drop it)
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
        settings = Settings(getSharedPreferences("treedbh", MODE_PRIVATE))
        slow.execute {
            val e = if (!QUICK_ON) null else try { DistanceEstimator.create(this) } catch (e: Throwable) { null }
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
                        // FIXED (ARCore's default, as Google's own viewer): autofocus changes the lens while walking and
                        // broke the motion tracking on the S24 ("IMU and feature measurements are not synced")
                        focusMode = Config.FocusMode.FIXED
                        // BLOCKING (ARCore's default): one update per camera frame. LATEST_CAMERA_IMAGE let the
                        // renderer ask about 180 times a second, which kept ARCore's tracking busy
                        updateMode = Config.UpdateMode.BLOCKING
                        planeFindingMode = Config.PlaneFindingMode.HORIZONTAL  // the ground, for breast height
                    }
                    // a 30 fps camera: ARCore's tracking is tuned for it
                    try {
                        val filter = com.google.ar.core.CameraConfigFilter(s).setTargetFps(
                            java.util.EnumSet.of(com.google.ar.core.CameraConfig.TargetFps.TARGET_FPS_30))
                        s.getSupportedCameraConfigs(filter).firstOrNull()?.let { s.cameraConfig = it }
                    } catch (e: Exception) {}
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
            if (frame.timestamp == lastFrameTs) return  // no new camera image: nothing new to track or analyse
            lastFrameTs = frame.timestamp
            val camera = frame.camera
            val nowLog = System.currentTimeMillis()
            if (nowLog - lastGlLogMs >= 1000) {  // once a second, from the camera loop itself: adb logcat -s TreeDBH
                lastGlLogMs = nowLog
                val planes = s.getAllTrackables(Plane::class.java).count { it.trackingState == TrackingState.TRACKING }
                Log.i(TAG, "camera: ${camera.trackingState} ${camera.trackingFailureReason} | planes $planes | " +
                    "frames tracked $trackedFrames lost $notTrackedFrames losses $losses")
            }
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
            // pointing down at the floor (camera looking more than about 45 degrees down): only find the ground
            val look = FloatArray(3).also { camera.pose.getTransformedAxis(2, -1f, it, 0) }  // camera -Z in the world
            if (look[1] < -0.7f) {
                val groundNow = s.getAllTrackables(Plane::class.java).any {
                    it.trackingState == TrackingState.TRACKING && it.type == Plane.Type.HORIZONTAL_UPWARD_FACING }
                runOnUiThread {
                    state.reading = null
                    state.status = if (groundNow || state.groundFound) "Ground found: now hold the phone upright, " +
                        "trunk through the cross" else "Finding the ground: move the phone slowly over the floor"
                }
                return
            }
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
                    val reading = analyzer.analyze(snap, distanceHint, settings.breastHeight)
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
            // a photo was caught: show it in the strip and give a short buzz
            val thumb = try { s.thumbnail().asImageBitmap() } catch (e: Exception) { null }
            if (thumb != null) runOnUiThread { state.thumbs = (state.thumbs + thumb).takeLast(8) }
            buzz(15)
            if (keyframes.size > MAX_KEYFRAMES) {  // keep every second one, and from now on keep photos twice as far
                val thinned = keyframes.filterIndexed { i, _ -> i % 2 == 0 }  // apart: still even over the whole walk
                keyframes.clear(); keyframes.addAll(thinned)
                keyStep *= 2
            }
        }
        // the circle most places agree on (places from before or after an ARCore jump are left out); it counts only if
        // it is a believable trunk: radius up to 75 cm, every agreeing camera outside the trunk, 0.2 to 5 m away
        val fit = (if (walkViews.size >= 6) TrunkMath.fitCircleRobust(walkViews) else null)?.takeIf { f ->
            f.r in 0.005..0.75 && f.inliers.map { walkViews[it] }.all { w ->
                val d = kotlin.math.hypot(w.px - f.cx, w.pz - f.cz); d > f.r + 0.1 && d < 5.0
            }
        }
        if (fit != null) lastGoodFit = fit
        val span = fit?.spanDeg ?: 0.0
        val locked = fit != null && span >= MIN_SPAN_DEG && fit.used >= 8
        val dbh = fit?.let { 200 * it.r } ?: Double.NaN
        val dist = fit?.let { kotlin.math.hypot(pos[0] - it.cx, pos[1] - it.cz) } ?: Double.NaN
        val target = settings.targetSpan
        if (locked && span >= target && !targetReached) { targetReached = true; buzz(120) }
        // auto-save: only a good walk (the target reached, a tight fit as for "Good", the ground known), never while
        // typing; tried on every frame until it starts once for this tree
        if (settings.autoSave && !autoSaveDone && locked && span >= target && fit!!.rmsCm <= 1.0 &&
            !lastGroundY.isNaN() && !dialogOpen) {
            autoSaveDone = true
            runOnUiThread { if (!state.saving && !dialogOpen) saveTree("", "", Double.NaN, auto = true) else autoSaveDone = false }
        }
        // breast height needs the trunk's distance: the walk-around circle once there is one, else the quick estimate
        // (the quick estimate only within the distances its model was trained on, 0.2 to 1.3 m)
        distanceHint = if (!dist.isNaN()) dist else if (quickDist in 0.2..1.3) quickDist else distanceHint
        val now = System.nanoTime()
        if (QUICK_ON && r.ok && !blurred && estimator != null && now - lastQuickNs > QUICK_EVERY_NS &&
            slowBusy.compareAndSet(false, true)) {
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
            lastGroundY.isNaN() && walkViews.isEmpty() ->
                "Step 1: point the phone down at the ground by your feet for a moment (to find breast height)"
            !r.ok -> r.message
            blurred -> "Slower, please: the photo is blurred"
            fit == null -> "Walk slowly around the trunk, keep it in the cross (${walkViews.size} places)"
            span < MIN_SPAN_DEG -> String.format(Locale.US, "Keep walking around: %.0f of %.0f degrees", span, MIN_SPAN_DEG)
            span < target -> String.format(Locale.US,
                "You can save now. Walking on to %.0f degrees makes it more exact", target)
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
            state.groundFound = !lastGroundY.isNaN()
            state.status = status
        }
    }

    private fun num(x: Double) = if (x.isNaN()) "null" else String.format(Locale.US, "%.4f", x)

    private fun resetMeasurement() {
        worker.execute {
            walkViews.clear(); lastWalkPos = null; frameLog.clear(); distanceHint = Double.NaN
            keyframes.clear(); lastKeyPos = null; keyStep = KEY_STEP_M; lastGoodFit = null; lastGroundY = Double.NaN
            targetReached = false; autoSaveDone = false
            quickGeneration++; quickDist = Double.NaN; quickDbh = Double.NaN
            try {  // on the slow thread, after any estimate still running, so its values cannot survive the reset
                slow.execute { quick.clear(); quickDist = Double.NaN; quickDbh = Double.NaN }
            } catch (e: java.util.concurrent.RejectedExecutionException) {}  // the app is closing
            runOnUiThread {
                state.dbhCm = Double.NaN; state.spreadCm = Double.NaN; state.distanceM = Double.NaN
                state.frames = 0; state.locked = false; state.walkViews = 0; state.walkSpanDeg = 0.0
                state.walkMap = null; state.walkRadius = Double.NaN; state.keyframes = 0; state.saving = false
                state.quickDbhCm = Double.NaN; state.quickDistM = Double.NaN
                state.thumbs = emptyList(); state.groundFound = false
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

    /** Short vibration (setting), e.g. when a photo is caught or the walk is long enough. */
    private fun buzz(ms: Long) {
        if (!settings.vibrate) return
        try {
            val v = if (android.os.Build.VERSION.SDK_INT >= 31)
                getSystemService(android.os.VibratorManager::class.java)?.defaultVibrator
            else @Suppress("DEPRECATION") getSystemService(android.os.Vibrator::class.java)
            v?.vibrate(android.os.VibrationEffect.createOneShot(ms, android.os.VibrationEffect.DEFAULT_AMPLITUDE))
        } catch (e: Exception) {}
    }

    /** Starts saving; false (with a message) if there is no measurement any more, e.g. after a tracking loss. */
    private fun saveTree(note: String, species: String, tapeCm: Double, auto: Boolean = false): Boolean {
        val chosen = if (auto) lastGoodFit else dialogFit ?: lastGoodFit
        if (chosen == null || state.saving) {
            if (!auto) Toast.makeText(this, "The measurement was reset (tracking lost): walk again, then save",
                Toast.LENGTH_LONG).show()
            return false
        }
        state.saving = true
        val loc = lastLocation()
        worker.execute {  // the fit, the frame log, the walk-around lines and the kept photos belong to this thread
            val fit = chosen
            val dbh = 200 * fit.r  // every saved number comes from this one fit
            val dist = lastWalkPos?.let { kotlin.math.hypot(it[0] - fit.cx, it[1] - fit.cz) } ?: Double.NaN
            val rec = TreeRecord(
                time = "", dbhCm = dbh, fitRmsCm = fit.rmsCm, distanceM = dist, places = fit.used,
                spanDeg = fit.spanDeg, quickDbhCm = quickDbh, lat = null, lon = null, note = note, photo = "", log = "",
                capture = "", species = species, tapeCm = tapeCm, breastHeightM = settings.breastHeight,
                groundFound = !lastGroundY.isNaN(),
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
                val msg = String.format(Locale.US, "%s: DBH %.1f cm, %d photos", if (auto) "Auto-saved" else "Saved",
                    dbh, photos.size)
                runOnUiThread {
                    Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()
                    if (auto) state.autoSaved = msg
                }
                buzz(60)
            } catch (e: Exception) {
                runOnUiThread { Toast.makeText(this, "Save failed: ${e.message}", Toast.LENGTH_LONG).show() }
            }
            resetMeasurement()  // the next tree starts from nothing
        }
        return true
    }

    @Composable
    private fun App() {
        var showTrees by remember { mutableStateOf(false) }
        var detail by remember { mutableStateOf<TreeRecord?>(null) }
        var orbTest by remember { mutableStateOf(false) }
        when {
            orbTest -> OrbTestScreen(onBack = { orbTest = false })
            detail != null -> TreeDetail(detail!!, onBack = { detail = null })
            showTrees -> TreeList(onBack = { showTrees = false }, onOpen = { detail = it }, onOrbTest = { orbTest = true })
            else -> MeasureScreen(onTrees = { showTrees = true })
        }
    }

    /** One step of the guide at the top: done (green), now (yellow) or still to come (grey). */
    @Composable
    private fun Step(label: String, done: Boolean, now: Boolean) {
        val c = if (done) Color(0xFF00E676) else if (now) Color(0xFFFFD600) else Color(0xFF888888)
        Box(Modifier.background(c.copy(alpha = 0.22f), RoundedCornerShape(10.dp)).padding(horizontal = 8.dp, vertical = 3.dp)) {
            Text((if (done) "✓ " else "") + label, color = c, fontSize = 12.sp)
        }
    }

    @Composable
    private fun MeasureScreen(onTrees: () -> Unit) {
        var askNote by remember { mutableStateOf(false) }
        var help by remember { mutableStateOf(false) }
        var showSettings by remember { mutableStateOf(false) }
        Box(Modifier.fillMaxSize()) {
            AndroidView(factory = { glView }, modifier = Modifier.fillMaxSize())
            Canvas(Modifier.fillMaxSize()) {
                // aiming cross: the trunk goes through it, at chest height
                val c = Offset(size.width / 2, size.height / 2)
                drawLine(Color(0xCCFFFFFF), c.copy(x = c.x - 40f), c.copy(x = c.x + 40f), strokeWidth = 3f)
                drawLine(Color(0xCCFFFFFF), c.copy(y = c.y - 40f), c.copy(y = c.y + 40f), strokeWidth = 3f)
                val map = state.walkMap
                if (map != null && !state.walkRadius.isNaN()) {
                    // top-down map: the fitted trunk (green circle) and where the phone was (dots), 1.5 m across
                    val box = 260f
                    val o = Offset(30f, size.height - box - 560f)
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
                    val c2 = if (state.locked) Color(0xFF00E676) else if (r.ok) Color(0xFFFFD600) else Color(0xFFFF5252)
                    val a = Offset(r.edges[0].first, r.edges[0].second)
                    val b = Offset(r.edges[1].first, r.edges[1].second)
                    drawLine(c2, a, b, strokeWidth = 6f)
                    drawCircle(c2, 14f, a)
                    drawCircle(c2, 14f, b)
                }
            }
            Column(
                Modifier.align(Alignment.TopCenter).safeDrawingPadding().padding(12.dp).fillMaxWidth()
                    .background(Color(0xAA000000), RoundedCornerShape(12.dp)).padding(14.dp)
            ) {
                // the guide: ground, trunk, walk, save
                val trunk = state.reading?.ok == true || state.walkViews > 0
                val span = state.walkSpanDeg
                Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    Step("Ground", state.groundFound, !state.groundFound)
                    Step("Trunk", trunk, state.groundFound && !trunk)
                    Step(String.format(Locale.US, "Walk %.0f°", span), span >= settings.targetSpan, trunk && span < settings.targetSpan)
                    Step("Save", false, state.locked)
                }
                Spacer(Modifier.height(8.dp))
                Text(state.status, color = Color.White, fontSize = 16.sp)
                Spacer(Modifier.height(6.dp))
                val dbh = state.dbhCm
                Text(
                    if (dbh.isNaN()) "DBH  --" else String.format(Locale.US, "DBH  %.1f cm", dbh) +
                        (if (state.spreadCm.isNaN()) "" else String.format(Locale.US, "  ± %.1f", state.spreadCm)),
                    color = if (state.locked) Color(0xFF00E676) else Color.White, fontSize = 30.sp,
                )
                Spacer(Modifier.height(6.dp))
                // how far around the trunk: the bar is full at the target, the white mark at 30 is the least for a DBH
                val full = maxOf(settings.targetSpan, 60.0).toFloat()
                val s = span.toFloat()
                Box(Modifier.fillMaxWidth().height(10.dp).background(Color(0x55FFFFFF), RoundedCornerShape(5.dp))) {
                    Box(Modifier.fillMaxWidth((s / full).coerceIn(0f, 1f)).height(10.dp).background(
                        when {
                            s >= settings.targetSpan -> Color(0xFF00E676)
                            s >= MIN_SPAN_DEG -> Color(0xFFFFD600)
                            else -> Color(0xFFFF8A65)
                        }, RoundedCornerShape(5.dp)))
                    Box(Modifier.fillMaxWidth((MIN_SPAN_DEG / full).toFloat()).height(10.dp)) {
                        Box(Modifier.align(Alignment.CenterEnd).size(2.dp, 10.dp).background(Color.White))
                    }
                }
                Text(
                    String.format(Locale.US, "Around the trunk %.0f° of %.0f    %d places    %d photos caught",
                        span, settings.targetSpan, state.walkViews, state.keyframes) +
                        "\n" + (if (state.distanceM.isNaN()) "Distance  --" else String.format(Locale.US, "Distance  %.2f m", state.distanceM)) +
                        "    model ${state.modelMs} ms" +
                        (if (state.groundFound) String.format(Locale.US, "\nBreast height: %.2f m above the ground", settings.breastHeight)
                         else "\nBreast height: photo centre until the ground is found"),
                    color = Color(0xFFDDDDDD), fontSize = 13.sp,
                )
                if (state.autoSaved.isNotBlank()) {
                    Text(state.autoSaved, color = Color(0xFF00E676), fontSize = 13.sp)
                    androidx.compose.runtime.LaunchedEffect(state.autoSaved) { kotlinx.coroutines.delay(5000); state.autoSaved = "" }
                }
                Row {
                    TextButton(onClick = { help = true }) { Text("Help", color = Color(0xFFBBDEFB)) }
                    TextButton(onClick = { showSettings = true }) { Text("Settings", color = Color(0xFFBBDEFB)) }
                }
            }
            Column(Modifier.align(Alignment.BottomCenter).safeDrawingPadding().fillMaxWidth()) {
                // the photos caught so far (a photo is kept every few cm walked while the trunk is seen)
                if (state.thumbs.isNotEmpty()) {
                    LazyRow(Modifier.padding(horizontal = 12.dp), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                        items(state.thumbs) { b ->
                            Image(b, null, Modifier.size(52.dp, 70.dp).background(Color.Black, RoundedCornerShape(6.dp)))
                        }
                    }
                }
                Row(Modifier.padding(16.dp).fillMaxWidth(), horizontalArrangement = Arrangement.SpaceEvenly) {
                    val pad = androidx.compose.foundation.layout.PaddingValues(horizontal = 12.dp, vertical = 6.dp)
                    val light = Modifier.background(Color(0xCCFFFFFF), RoundedCornerShape(24.dp))
                    OutlinedButton(onClick = onTrees, modifier = light, contentPadding = pad) { Text("Trees", fontSize = 14.sp) }
                    Button(onClick = { dialogFit = lastGoodFit; askNote = true; dialogOpen = true },
                        enabled = !state.dbhCm.isNaN() && !state.saving,
                        contentPadding = pad, colors = androidx.compose.material3.ButtonDefaults.buttonColors(
                            disabledContainerColor = Color(0xCC555555), disabledContentColor = Color(0xFFCCCCCC))) {
                        Text(if (state.locked) "Save tree" else "Save anyway", fontSize = 14.sp)
                    }
                    OutlinedButton(onClick = { resetMeasurement(); state.autoSaved = "" }, modifier = light, contentPadding = pad) {
                        Text("New tree", fontSize = 14.sp)
                    }
                }
            }
        }
        if (help) {
            AlertDialog(
                onDismissRequest = { help = false },
                title = { Text("How to measure") },
                text = {
                    Text(
                        "1. Ground: point the phone down at the ground by your feet for a moment. The app then knows " +
                        "where breast height is (1.3 m above the ground, see Settings).\n" +
                        "2. Trunk: hold the phone upright at chest height, about 1 m from the trunk, trunk through the " +
                        "cross. Good light helps the phone keep track of where it is.\n" +
                        "3. Walk: walk slowly sideways around the trunk, keeping it in the cross. The phone buzzes " +
                        "softly for every photo it catches. The bar fills up to the target (60 degrees, see Settings).\n" +
                        "4. Save: the app keeps 7 photos spread around the trunk with their camera positions, like " +
                        "Orb's trees, plus GPS. Add the tape value and species if you have them. Auto-save (Settings) " +
                        "saves by itself when the walk is long enough and the fit is good.\n\n" +
                        "No depth is used: the DBH comes from the trunk edges seen from many places. White box: the " +
                        "strip the model reads. Blue dots: trunk it found. Line: trunk edges (yellow measuring, green " +
                        "done, red problem). Map: where you stood and the trunk."
                    )
                },
                confirmButton = { TextButton(onClick = { help = false }) { Text("OK") } },
            )
        }
        if (showSettings) SettingsDialog(onClose = { showSettings = false })
        if (askNote) SaveDialog(onClose = { askNote = false; dialogOpen = false; dialogFit = null })
    }

    @Composable
    private fun SaveDialog(onClose: () -> Unit) {
        var tape by remember { mutableStateOf("") }
        var species by remember { mutableStateOf("") }
        var note by remember { mutableStateOf("") }
        AlertDialog(
            onDismissRequest = onClose,
            title = { Text(String.format(Locale.US, "Save tree: %.1f cm", 200 * (dialogFit?.r ?: state.dbhCm / 200))) },
            text = {
                Column {
                    OutlinedTextField(tape, { tape = it }, label = { Text("Tape DBH in cm (optional)") }, singleLine = true,
                        keyboardOptions = androidx.compose.foundation.text.KeyboardOptions(
                            keyboardType = androidx.compose.ui.text.input.KeyboardType.Decimal))
                    Spacer(Modifier.height(8.dp))
                    Text("Species", fontSize = 13.sp)
                    SpeciesPicker(species) { species = it }
                    OutlinedTextField(note, { note = it }, label = { Text("Note (optional)") })
                }
            },
            confirmButton = {
                TextButton(onClick = {
                    val tp = TreeStore.parseNumber(tape)
                    if (tape.isNotBlank() && tp.isNaN())
                        Toast.makeText(this@MainActivity, "The tape value is not a number", Toast.LENGTH_SHORT).show()
                    else if (saveTree(note, species, tp)) onClose()
                }) { Text("Save") }
            },
            dismissButton = { TextButton(onClick = onClose) { Text("Cancel") } },
        )
    }

    /** Quick buttons for the common Icelandic trees, plus free text. */
    @Composable
    private fun SpeciesPicker(value: String, onChange: (String) -> Unit) {
        val common = listOf("Birch", "Spruce", "Pine", "Larch", "Rowan", "Willow", "Aspen")
        Column {
            for (rowItems in common.chunked(4)) Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                for (sp in rowItems) {
                    val on = value.equals(sp, ignoreCase = true)
                    if (on) Button(onClick = { onChange("") }, contentPadding = androidx.compose.foundation.layout.PaddingValues(horizontal = 8.dp)) { Text(sp, fontSize = 12.sp) }
                    else OutlinedButton(onClick = { onChange(sp) }, contentPadding = androidx.compose.foundation.layout.PaddingValues(horizontal = 8.dp)) { Text(sp, fontSize = 12.sp) }
                }
            }
            OutlinedTextField(value, onChange, label = { Text("Other species") }, singleLine = true)
        }
    }

    @Composable
    private fun SettingsDialog(onClose: () -> Unit) {
        var breast by remember { mutableStateOf(settings.breastHeight) }
        var auto by remember { mutableStateOf(settings.autoSave) }
        var vib by remember { mutableStateOf(settings.vibrate) }
        var target by remember { mutableStateOf(settings.targetSpan) }
        AlertDialog(
            onDismissRequest = onClose,
            title = { Text("Settings") },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    Text("Breast height above the ground")
                    Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                        for ((v, label) in listOf(1.3 to "1.30 m (Europe)", 1.37 to "1.37 m (USA)")) {
                            if (breast == v) Button(onClick = {}) { Text(label, fontSize = 12.sp) }
                            else OutlinedButton(onClick = { breast = v }) { Text(label, fontSize = 12.sp) }
                        }
                    }
                    Text("Walk around the trunk before it counts as done")
                    Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                        for (v in listOf(45.0, 60.0, 90.0)) {
                            val label = String.format(Locale.US, "%.0f°", v)
                            if (target == v) Button(onClick = {}) { Text(label) } else OutlinedButton(onClick = { target = v }) { Text(label) }
                        }
                    }
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        androidx.compose.material3.Switch(auto, { auto = it }); Spacer(Modifier.size(8.dp))
                        Text("Auto-save when the walk is done and the fit is good")
                    }
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        androidx.compose.material3.Switch(vib, { vib = it }); Spacer(Modifier.size(8.dp))
                        Text("Buzz for every photo caught")
                    }
                }
            },
            confirmButton = {
                TextButton(onClick = {
                    settings.breastHeight = breast; settings.autoSave = auto; settings.vibrate = vib
                    settings.targetSpan = target; settings.store(); onClose()
                }) { Text("Save") }
            },
            dismissButton = { TextButton(onClick = onClose) { Text("Cancel") } },
        )
    }

    private fun qualityColor(q: String) = when (q) {
        "Good" -> Color(0xFF2E7D32); "OK" -> Color(0xFFF9A825); else -> Color(0xFFC62828)
    }

    @Composable
    private fun TreeList(onBack: () -> Unit, onOpen: (TreeRecord) -> Unit, onOrbTest: () -> Unit) {
        val trees = remember { store.all() }
        Column(Modifier.fillMaxSize().safeDrawingPadding().padding(16.dp)) {
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                OutlinedButton(onClick = onBack) { Text("Back") }
                Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    OutlinedButton(onClick = {
                        store.shareCsvIntent()?.let { startActivity(it) }
                            ?: Toast.makeText(this@MainActivity, "No trees saved yet", Toast.LENGTH_SHORT).show()
                    }) { Text("CSV") }
                    Button(onClick = {
                        worker.execute {
                            val i = try { store.shareZipIntent() } catch (e: Exception) { null }
                            runOnUiThread {
                                i?.let { startActivity(it) }
                                    ?: Toast.makeText(this@MainActivity, "Nothing to export", Toast.LENGTH_SHORT).show()
                            }
                        }
                    }) { Text("Export all") }
                }
            }
            Spacer(Modifier.height(12.dp))
            val good = trees.count { it.quality == "Good" }
            Text("${trees.size} trees saved" + if (trees.isNotEmpty()) "   ($good good)" else "", fontSize = 18.sp)
            Text("Tap a tree to see its photos, edit or delete it.", fontSize = 12.sp, color = Color.Gray)
            Spacer(Modifier.height(8.dp))
            OutlinedButton(onClick = onOrbTest, modifier = Modifier.fillMaxWidth()) {
                Text("Test on Orb's real trees (Haukadalur)")
            }
            Spacer(Modifier.height(8.dp))
            LazyColumn(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                items(trees) { t ->
                    Row(Modifier.fillMaxWidth().clickable { onOpen(t) }, verticalAlignment = Alignment.CenterVertically) {
                        val bmp by androidx.compose.runtime.produceState<ImageBitmap?>(null, t.photo) {
                            value = kotlinx.coroutines.withContext(kotlinx.coroutines.Dispatchers.IO) {
                                store.photoFile(t.photo)?.let { f ->
                                    BitmapFactory.decodeFile(f.path, BitmapFactory.Options().apply { inSampleSize = 8 })?.asImageBitmap()
                                }
                            }
                        }
                        bmp?.let { Image(it, null, Modifier.size(64.dp, 80.dp)) }
                        Spacer(Modifier.size(12.dp))
                        Column(Modifier.weight(1f)) {
                            Text(String.format(Locale.US, "DBH %.1f cm", t.dbhCm) +
                                (if (t.tapeCm.isNaN()) "" else String.format(Locale.US, "   tape %.1f", t.tapeCm)), fontSize = 18.sp)
                            Text((t.species.ifBlank { "species not set" }) + "   " + t.time, fontSize = 12.sp)
                            Text(String.format(Locale.US, "%.0f° around, %d places", t.spanDeg, t.places), fontSize = 12.sp)
                        }
                        Box(Modifier.background(qualityColor(t.quality), RoundedCornerShape(8.dp)).padding(horizontal = 8.dp, vertical = 2.dp)) {
                            Text(t.quality, color = Color.White, fontSize = 12.sp)
                        }
                    }
                }
            }
        }
    }

    /** Runs the app's own measuring on Orb's real Haukadalur trees and compares with Orb's measured DBH. */
    @Composable
    private fun OrbTestScreen(onBack: () -> Unit) {
        var results by remember { mutableStateOf<List<OrbReplay.TreeResult>>(emptyList()) }
        var progress by remember { mutableStateOf("") }
        var running by remember { mutableStateOf(false) }
        val replay = remember { OrbReplay(this@MainActivity, analyzer) }
        fun start() {
            running = true; results = emptyList()
            worker.execute {
                try {
                    replay.run(settings.breastHeight) { i, n, r ->
                        runOnUiThread { results = results + r; progress = "Tree $i of $n" }
                    }
                } catch (e: Exception) {
                    runOnUiThread { progress = "Failed: ${e.message}" }
                }
                runOnUiThread { running = false }
            }
        }
        Column(Modifier.fillMaxSize().safeDrawingPadding().padding(16.dp)) {
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                OutlinedButton(onClick = { if (!running) onBack() }) { Text("Back") }
                Button(onClick = { start() }, enabled = !running && replay.available()) {
                    Text(if (results.isEmpty()) "Run the test" else "Run again")
                }
            }
            Spacer(Modifier.height(10.dp))
            Text("Orb's real trees, Haukadalur", fontSize = 20.sp)
            Text("The app's own model and circle fit on Orb's photos and corrected camera positions (no depth), " +
                "compared with the DBH Orb measured.", fontSize = 12.sp, color = Color.Gray)
            if (!replay.available()) Text("Orb's test photos are not in this app.", color = Color(0xFFC62828))
            Spacer(Modifier.height(10.dp))
            val (n, med, within) = OrbReplay.summary(results)
            if (n > 0) {
                Box(Modifier.fillMaxWidth().background(Color(0xFF1B5E20), RoundedCornerShape(12.dp)).padding(14.dp)) {
                    Column {
                        Text(String.format(Locale.US, "Median error %.2f cm", med), color = Color.White, fontSize = 26.sp)
                        Text(String.format(Locale.US, "%.0f%% within 3 cm   ·   %d of %d trees measured", within, n,
                            results.size), color = Color(0xFFC8E6C9), fontSize = 14.sp)
                    }
                }
            }
            if (progress.isNotBlank()) Text(progress, fontSize = 13.sp, color = Color.Gray)
            Spacer(Modifier.height(8.dp))
            LazyColumn(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                items(results.reversed()) { r ->
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        r.thumb?.let { Image(it.asImageBitmap(), null, Modifier.size(54.dp, 72.dp)) }
                        Spacer(Modifier.size(10.dp))
                        Column(Modifier.weight(1f)) {
                            Text(if (r.appCm.isNaN()) "App: no DBH" else String.format(Locale.US, "App %.1f cm", r.appCm),
                                fontSize = 18.sp)
                            Text(String.format(Locale.US, "Orb measured %.1f cm", r.orbCm) +
                                (if (r.species.isNotBlank()) "   ${r.species}" else ""), fontSize = 13.sp)
                            if (r.why.isNotBlank()) Text(r.why, fontSize = 11.sp, color = Color.Gray)
                        }
                        if (!r.appCm.isNaN()) {
                            val ok = abs(r.errorCm) <= 3.0
                            Box(Modifier.background(if (ok) Color(0xFF2E7D32) else Color(0xFFF9A825), RoundedCornerShape(8.dp))
                                .padding(horizontal = 8.dp, vertical = 3.dp)) {
                                Text(String.format(Locale.US, "%+.1f", r.errorCm), color = Color.White)
                            }
                        }
                    }
                }
            }
        }
    }

    @Composable
    private fun TreeDetail(t0: TreeRecord, onBack: () -> Unit) {
        var t by remember { mutableStateOf(t0) }
        var tape by remember { mutableStateOf(if (t0.tapeCm.isNaN()) "" else String.format(Locale.US, "%.1f", t0.tapeCm)) }
        var species by remember { mutableStateOf(t0.species) }
        var note by remember { mutableStateOf(t0.note) }
        var confirmDelete by remember { mutableStateOf(false) }
        val photos by androidx.compose.runtime.produceState(emptyList<ImageBitmap>(), t0.log) {
            value = kotlinx.coroutines.withContext(kotlinx.coroutines.Dispatchers.IO) {
                store.capturePhotos(t0).mapNotNull { f ->
                    try {
                        val b = BitmapFactory.decodeFile(f.path, BitmapFactory.Options().apply { inSampleSize = 2 }) ?: return@mapNotNull null
                        // the capture photos are stored as the camera gives them (sideways): turn them upright to show
                        Bitmap.createBitmap(b, 0, 0, b.width, b.height, android.graphics.Matrix().apply { postRotate(90f) }, true).asImageBitmap()
                    } catch (e: Exception) { null }
                }
            }
        }
        LazyColumn(Modifier.fillMaxSize().safeDrawingPadding().padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            item {
                Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                    OutlinedButton(onClick = { worker.execute { runOnUiThread(onBack) } }) { Text("Back") }
                    Button(onClick = {
                        worker.execute {
                            val i = try { store.shareZipIntent(t) } catch (e: Exception) { null }
                            runOnUiThread { i?.let { startActivity(it) } }
                        }
                    }) { Text("Share tree") }
                }
            }
            item {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text(String.format(Locale.US, "DBH %.1f cm", t.dbhCm), fontSize = 30.sp)
                    Spacer(Modifier.size(12.dp))
                    Box(Modifier.background(qualityColor(t.quality), RoundedCornerShape(8.dp)).padding(horizontal = 8.dp, vertical = 2.dp)) {
                        Text(t.quality, color = Color.White)
                    }
                }
                Text(String.format(Locale.US, "Walked %.0f° around the trunk, %d places, fit ± %.1f cm, distance %.2f m",
                    t.spanDeg, t.places, t.fitRmsCm, t.distanceM), fontSize = 13.sp)
                Text(String.format(Locale.US, "Breast height %.2f m%s", t.breastHeightM,
                    if (t.groundFound) " above the ground" else " (ground not found: photo centre)"), fontSize = 13.sp)
                Text(t.time + (if (t.lat != null && t.lon != null) String.format(Locale.US, "   GPS %.5f, %.5f", t.lat, t.lon) else ""),
                    fontSize = 13.sp)
                if (!t.tapeCm.isNaN()) Text(String.format(Locale.US, "App minus tape: %+.1f cm", t.dbhCm - t.tapeCm), fontSize = 13.sp)
            }
            item {
                if (photos.isEmpty()) Text("No photos kept for this tree.", color = Color.Gray)
                else {
                    Text("${photos.size} photos around the trunk (with their camera positions in Trees.json)", fontSize = 13.sp)
                    LazyRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                        items(photos) { b -> Image(b, null, Modifier.size(120.dp, 160.dp)) }
                    }
                }
            }
            item {
                OutlinedTextField(tape, { tape = it }, label = { Text("Tape DBH in cm") }, singleLine = true,
                    keyboardOptions = androidx.compose.foundation.text.KeyboardOptions(
                        keyboardType = androidx.compose.ui.text.input.KeyboardType.Decimal))
                Spacer(Modifier.height(6.dp))
                SpeciesPicker(species) { species = it }
                OutlinedTextField(note, { note = it }, label = { Text("Note") })
                Spacer(Modifier.height(8.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Button(onClick = {
                        val tp = TreeStore.parseNumber(tape)
                        if (tape.isNotBlank() && tp.isNaN()) {
                            Toast.makeText(this@MainActivity, "The tape value is not a number", Toast.LENGTH_SHORT).show()
                            return@Button
                        }
                        worker.execute { store.update(t.log, note, species, tp) }
                        t = t.copy(note = TreeStore.safe(note), species = TreeStore.safe(species), tapeCm = tp)
                        Toast.makeText(this@MainActivity, "Saved", Toast.LENGTH_SHORT).show()
                    }) { Text("Save changes") }
                    OutlinedButton(onClick = { confirmDelete = true }) { Text("Delete", color = Color(0xFFC62828)) }
                }
            }
        }
        if (confirmDelete) {
            AlertDialog(
                onDismissRequest = { confirmDelete = false },
                title = { Text("Delete this tree?") },
                text = { Text("Its line, photo, log and the 7 photos are removed from the phone. This cannot be undone.") },
                confirmButton = {
                    TextButton(onClick = {
                        confirmDelete = false
                        worker.execute { store.delete(t.log); runOnUiThread(onBack) }
                    }) { Text("Delete", color = Color(0xFFC62828)) }
                },
                dismissButton = { TextButton(onClick = { confirmDelete = false }) { Text("Cancel") } },
            )
        }
    }

    companion object {
        const val MIN_SPAN_DEG = 30.0     // least walked around the trunk for a DBH (Haukadalur: 6 degrees is too little)
        const val GOOD_SPAN_DEG = 60.0
        const val FULL_SPAN_DEG = 90f
        const val KEY_STEP_M = 0.05       // kept photos at least 5 cm apart
        const val MAX_KEYFRAMES = 60
        const val TAG = "TreeDBH"
        // the one-photo quick estimate: off (rejected for real trees, and its two big models took processor time
        // from ARCore's tracking); the code stays for the record
        const val QUICK_ON = false
        const val CAPTURE_PHOTOS = 7      // like Orb's 7 photos per tree
        const val QUICK_EVERY_NS = 1_500_000_000L  // the quick estimate at most every 1.5 s
    }
}
