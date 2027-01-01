package com.seraph.leaguemax

import android.app.Activity
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.PixelFormat
import android.graphics.RectF
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
import android.media.Image
import android.media.ImageReader
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.Bundle
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.provider.Settings
import android.view.View
import android.view.WindowManager
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.NotificationCompat
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.support.common.FileUtil
import rikka.shizuku.Shizuku
import java.nio.ByteBuffer
import java.nio.ByteOrder

class MainActivity : AppCompatActivity() {

    private lateinit var mpm: MediaProjectionManager

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        mpm = getSystemService(MEDIA_PROJECTION_SERVICE) as MediaProjectionManager

        if (!Settings.canDrawOverlays(this)) {
            startActivity(Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
                android.net.Uri.parse("package:$packageName")))
            return
        }

        if (!Shizuku.pingBinder()) {
            Shizuku.requestPermission(1)
            Shizuku.addRequestPermissionResultListener(
                object : Shizuku.OnRequestPermissionResultListener {
                    override fun onRequestPermissionResult(requestCode: Int, grantResult: Int) {
                        if (grantResult == 0) startCapture()
                    }
                })
            return
        }
        startCapture()
    }

    private fun startCapture() {
        startActivityForResult(mpm.createScreenCaptureIntent(), 100)
    }

    @Deprecated("Deprecated in Java")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode == 100 && resultCode == Activity.RESULT_OK && data != null) {
            val i = Intent(this, CaptureService::class.java).apply {
                putExtra("code", resultCode)
                putExtra("data", data)
            }
            startForegroundService(i)
            finish()
        }
    }
}

class CaptureService : Service() {

    private var projection: MediaProjection? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var imageReader: ImageReader? = null
    private lateinit var overlay: OverlayView
    private lateinit var detector: Detector
    private val aim = Aim()
    private val scope = CoroutineScope(Dispatchers.Default + SupervisorJob())

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        startForeground(1, buildNotification())

        val code = intent?.getIntExtra("code", 0) ?: return START_NOT_STICKY
        val data = intent.getParcelableExtra<Intent>("data") ?: return START_NOT_STICKY

        val mpm = getSystemService(MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
        projection = mpm.getMediaProjection(code, data)

        val dm = resources.displayMetrics
        val w = 1280
        val h = 720

        imageReader = ImageReader.newInstance(w, h, PixelFormat.RGBA_8888, 3)
        virtualDisplay = projection?.createVirtualDisplay(
            "esp", w, h, dm.densityDpi,
            DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
            imageReader!!.surface, null, null
        )

        detector = Detector(this)
        setupOverlay(dm.widthPixels, dm.heightPixels)

        imageReader!!.setOnImageAvailableListener({ reader ->
            val image = reader.acquireLatestImage() ?: return@setOnImageAvailableListener
            val bmp = Images.toBitmap(image, w, h)
            image.close()
            scope.launch {
                val boxes = detector.detect(bmp)
                val scaled = boxes.map { it.scale(w, h, dm.widthPixels, dm.heightPixels) }
                overlay.setBoxes(scaled)
                aim.onFrame(scaled, dm.widthPixels, dm.heightPixels)
            }
        }, Handler(Looper.getMainLooper()))

        return START_STICKY
    }

    private fun setupOverlay(w: Int, h: Int) {
        overlay = OverlayView(this)
        val lp = WindowManager.LayoutParams(
            w, h,
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE or
                WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS,
            PixelFormat.TRANSLUCENT
        )
        (getSystemService(WINDOW_SERVICE) as WindowManager).addView(overlay, lp)
    }

    private fun buildNotification(): Notification {
        val ch = NotificationChannel("esp", "ESP", NotificationManager.IMPORTANCE_LOW)
        (getSystemService(NOTIFICATION_SERVICE) as NotificationManager)
            .createNotificationChannel(ch)
        return NotificationCompat.Builder(this, "esp")
            .setContentTitle("LeagueMax ESP ativo")
            .setSmallIcon(android.R.drawable.ic_menu_camera)
            .build()
    }

    override fun onDestroy() {
        scope.cancel()
        virtualDisplay?.release()
        imageReader?.close()
        projection?.stop()
        super.onDestroy()
    }
}

data class Box(val rect: RectF, val conf: Float) {
    fun scale(srcW: Int, srcH: Int, dstW: Int, dstH: Int): Box {
        val sx = dstW.toFloat() / srcW
        val sy = dstH.toFloat() / srcH
        return Box(
            RectF(rect.left * sx, rect.top * sy, rect.right * sx, rect.bottom * sy),
            conf
        )
    }
}

class Detector(context: Context) {

    private val tflite: Interpreter

    init {
        val model = FileUtil.loadMappedFile(context, "yolov8n_int8.tflite")
        val opts = Interpreter.Options().apply { setNumThreads(4) }
        tflite = Interpreter(model, opts)
    }

    fun detect(bmp: Bitmap): List<Box> {
        val size = 640
        val scaled = Bitmap.createScaledBitmap(bmp, size, size, true)
        val input = ByteBuffer.allocateDirect(1 * size * size * 3)
            .order(ByteOrder.nativeOrder())
        val pixels = IntArray(size * size)
        scaled.getPixels(pixels, 0, size, 0, 0, size, size)
        for (p in pixels) {
            input.putFloat((p shr 16 and 0xFF) / 255f)
            input.putFloat((p shr 8 and 0xFF) / 255f)
            input.putFloat((p and 0xFF) / 255f)
        }
        input.rewind()

        val out = Array(1) { Array(84) { FloatArray(8400) } }
        tflite.run(input, out)
        return postProcess(out[0], bmp.width, bmp.height, size)
    }

    private fun postProcess(out: Array<FloatArray>, origW: Int, origH: Int, size: Int): List<Box> {
        val boxes = mutableListOf<Box>()
        val confThresh = 0.45f
        val n = out[0].size
        for (i in 0 until n) {
            var maxConf = 0f
            for (c in 4 until out.size) {
                if (out[c][i] > maxConf) maxConf = out[c][i]
            }
            if (maxConf < confThresh) continue
            val cx = out[0][i] * origW / size
            val cy = out[1][i] * origH / size
            val w = out[2][i] * origW / size
            val h = out[3][i] * origH / size
            boxes.add(Box(RectF(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), maxConf))
        }
        return nms(boxes, 0.5f)
    }

    private fun nms(boxes: List<Box>, iouThresh: Float): List<Box> {
        val sorted = boxes.sortedByDescending { it.conf }.toMutableList()
        val keep = mutableListOf<Box>()
        while (sorted.isNotEmpty()) {
            val best = sorted.removeAt(0)
            keep.add(best)
            sorted.removeAll { iou(best.rect, it.rect) > iouThresh }
        }
        return keep
    }

    private fun iou(a: RectF, b: RectF): Float {
        val l = maxOf(a.left, b.left)
        val t = maxOf(a.top, b.top)
        val r = minOf(a.right, b.right)
        val btm = minOf(a.bottom, b.bottom)
        val inter = maxOf(0f, r - l) * maxOf(0f, btm - t)
        val union = a.width() * a.height() + b.width() * b.height() - inter
        return if (union <= 0f) 0f else inter / union
    }
}

class OverlayView(context: Context) : View(context) {

    private var boxes: List<Box> = emptyList()

    private val paint = Paint().apply {
        color = Color.RED
        style = Paint.Style.STROKE
        strokeWidth = 4f
        isAntiAlias = true
    }

    private val textPaint = Paint().apply {
        color = Color.WHITE
        textSize = 28f
        isAntiAlias = true
    }

    fun setBoxes(b: List<Box>) {
        boxes = b
        postInvalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        for (b in boxes) {
            canvas.drawRect(b.rect, paint)
            canvas.drawText("%.2f".format(b.conf), b.rect.left, b.rect.top - 6, textPaint)
        }
    }
}

class Aim {

    var enabled = true
    var fovPx = 400f
    private val injector = Injector()

    fun onFrame(boxes: List<Box>, w: Int, h: Int) {
        if (!enabled || boxes.isEmpty()) return
        val cx = w / 2f
        val cy = h / 2f
        val target = boxes
            .filter { it.conf > 0.55f }
            .minByOrNull {
                Math.hypot((it.rect.centerX() - cx).toDouble(),
                           (it.rect.centerY() - cy).toDouble())
            } ?: return

        val tx = target.rect.centerX()
        val ty = target.rect.centerY()
        val dist = Math.hypot((tx - cx).toDouble(), (ty - cy).toDouble())
        if (dist > fovPx) return

        val nx = cx + (tx - cx) * 0.25f
        val ny = cy + (ty - cy) * 0.25f
        injector.moveTouch(nx, ny, w, h)
    }
}

class Injector {

    private var lastX = 0f
    private var lastY = 0f

    fun moveTouch(x: Float, y: Float, screenW: Int, screenH: Int) {
        val dx = (x - lastX).toInt()
        val dy = (y - lastY).toInt()
        if (dx == 0 && dy == 0) return
        lastX = x
        lastY = y

        try {
            Shizuku.newProcess(
                arrayOf("sh", "-c", "input motionevent MOVE $x $y"),
                null, null
            )
        } catch (_: Throwable) { }
    }
}

object Images {

    fun toBitmap(image: Image, w: Int, h: Int): Bitmap {
        val plane = image.planes[0]
        val buffer: ByteBuffer = plane.buffer
        val pixelStride = plane.pixelStride
        val rowStride = plane.rowStride
        val rowPadding = rowStride - pixelStride * w

        val bmp = Bitmap.createBitmap(
            w + rowPadding / pixelStride, h, Bitmap.Config.ARGB_8888
        )
        bmp.copyPixelsFromBuffer(buffer)
        return Bitmap.createBitmap(bmp, 0, 0, w, h)
    }
}
