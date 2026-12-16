package com.orailnoor.privatelm

import android.app.AlarmManager
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import android.os.SystemClock
import android.provider.Settings
import android.util.Log
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Re-applies app-accessible device settings. Secure/global settings may require
 * ADB-granted privileges; shell-only controls must be provisioned separately.
 */
class ClusterLockdownService : Service() {
    private val executor = Executors.newSingleThreadExecutor()
    private val running = AtomicBoolean(false)

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        ensureNotificationChannel()
        startForegroundWithStatus("Checking device settings")
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (running.compareAndSet(false, true)) {
            executor.execute {
                try {
                    val result = applyLockdown(this)
                    if (result.failures.isEmpty()) {
                        updateStatus("App settings checked; shell controls need ADB")
                    } else {
                        Log.w(TAG, "Lockdown incomplete: ${result.failures.joinToString()}")
                        updateStatus(
                            "Lockdown incomplete: ${result.failures.size} settings blocked; check log"
                        )
                    }
                } catch (e: SecurityException) {
                    Log.w(TAG, "Lockdown pass denied by Android", e)
                    updateStatus("Lockdown incomplete: Android denied access; check log")
                } catch (e: IllegalArgumentException) {
                    Log.w(TAG, "Lockdown pass rejected a setting", e)
                    updateStatus("Lockdown incomplete: invalid setting; check log")
                } finally {
                    running.set(false)
                    scheduleNext(this)
                }
            }
        } else {
            scheduleNext(this)
        }
        return START_STICKY
    }

    override fun onDestroy() {
        scheduleNext(this)
        super.onDestroy()
    }

    private fun ensureNotificationChannel() {
        if (Build.VERSION.SDK_INT < 26) return
        val nm = getSystemService(NotificationManager::class.java)
        nm.createNotificationChannel(
            NotificationChannel(CHANNEL_ID, "Cluster lockdown", NotificationManager.IMPORTANCE_MIN)
        )
    }

    private fun notification(text: String): Notification =
        Notification.Builder(this, CHANNEL_ID)
            .setContentTitle("Cluster node")
            .setContentText(text)
            .setSmallIcon(android.R.drawable.ic_lock_lock)
            .setOngoing(true)
            .build()

    private fun startForegroundWithStatus(text: String) {
        val notification = notification(text)
        if (Build.VERSION.SDK_INT >= 34) {
            startForeground(NOTIF_ID, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
        } else {
            startForeground(NOTIF_ID, notification)
        }
    }

    private fun updateStatus(text: String) {
        getSystemService(NotificationManager::class.java).notify(NOTIF_ID, notification(text))
    }

    companion object {
        private const val TAG = "ClusterLockdown"
        private const val CHANNEL_ID = "cluster_lockdown"
        private const val NOTIF_ID = 47201
        private const val INTERVAL_MS = 60_000L
        private const val REQ = 47201

        fun start(context: Context) {
            val i = Intent(context, ClusterLockdownService::class.java)
            if (Build.VERSION.SDK_INT >= 26) context.startForegroundService(i)
            else context.startService(i)
        }

        fun scheduleNext(context: Context) {
            val am = context.getSystemService(AlarmManager::class.java) ?: return
            val pi = PendingIntent.getService(
                context,
                REQ,
                Intent(context, ClusterLockdownService::class.java),
                PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
            )
            val at = SystemClock.elapsedRealtime() + INTERVAL_MS
            if (Build.VERSION.SDK_INT >= 23) {
                am.setAndAllowWhileIdle(AlarmManager.ELAPSED_REALTIME_WAKEUP, at, pi)
            } else {
                am.set(AlarmManager.ELAPSED_REALTIME_WAKEUP, at, pi)
            }
        }

        fun applyLockdown(context: Context): LockdownPassResult {
            val cr = context.contentResolver
            val failures = mutableListOf<String>()
            fun attempt(name: String, requiredPermission: String, write: () -> Boolean) {
                try {
                    if (!write()) {
                        failures.add("$name (write rejected)")
                    }
                } catch (e: SecurityException) {
                    failures.add("$name ($requiredPermission required)")
                    Log.w(TAG, "Cannot apply setting $name", e)
                }
            }
            fun putGlobal(name: String, value: String) {
                attempt(name, "WRITE_SECURE_SETTINGS") {
                    Settings.Global.putString(cr, name, value)
                }
            }
            fun putGlobalInt(name: String, value: Int) {
                attempt(name, "WRITE_SECURE_SETTINGS") {
                    Settings.Global.putInt(cr, name, value)
                }
            }
            fun putSecure(name: String, value: String) {
                attempt(name, "WRITE_SECURE_SETTINGS") {
                    Settings.Secure.putString(cr, name, value)
                }
            }
            fun putSystem(name: String, value: String) {
                if (Build.VERSION.SDK_INT >= 23 && !Settings.System.canWrite(context)) {
                    failures.add("$name (WRITE_SETTINGS authorization required)")
                    return
                }
                attempt(name, "WRITE_SETTINGS") {
                    Settings.System.putString(cr, name, value)
                }
            }

            putGlobalInt(Settings.Global.ADB_ENABLED, 1)
            putGlobal("ram_expand_size", "0")
            putGlobal("restricted_device_performance", "0,0")
            putGlobal("stay_on_while_plugged_in", "15")
            putGlobal("wifi_power_save", "0")
            putGlobal("wifi_sleep_policy", "2")
            putGlobal("low_power", "0")
            putGlobal("low_power_sticky", "0")
            putGlobal("app_auto_restriction_enabled", "0")
            putGlobal("adaptive_battery_management_enabled", "0")
            putGlobal("rampart_main_switch_enabled", "0")
            putGlobal("rampart_auto_enabled_switch_enabled", "0")
            putGlobal("rampart_strict_protection_switch_enabled", "0")
            putGlobal("rampart_enabled_message_guard", "0")
            putGlobal("rampart_blocked_unknown_apps", "0")
            putGlobal("protect_battery", "0")
            putSecure("adaptive_sleep", "0")
            putSystem("intelligent_sleep_mode", "0")
            // These values can require WRITE_SECURE_SETTINGS via ADB.
            putSecure("usb_screen_unlocked_functions", "mtp")
            putGlobal("usb_screen_unlocked_functions", "mtp")

            return LockdownPassResult(failures)
        }
    }
}

data class LockdownPassResult(val failures: List<String>)
