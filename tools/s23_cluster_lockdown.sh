#!/system/bin/sh
# S23 cluster lockdown — runs ON the phone (shell), not on Windows.
# Apply once:  sh /data/local/tmp/s23_cluster_lockdown.sh
# Daemon:     sh /data/local/tmp/s23_cluster_daemon.sh

LOG="${LOG:-/data/local/tmp/s23_cluster_lockdown.log}"
echo "$(date): lockdown apply" >> "$LOG"

# --- packages (disable-user survives reboot; re-apply if Samsung/OTA flips) ---
for pkg in \
  com.samsung.android.rampart \
  com.samsung.android.rubin.app \
  com.sec.android.diagmonagent \
  com.samsung.android.knox.analytics.uploader \
  com.google.mainline.telemetry \
  com.samsung.android.lool \
  com.samsung.cmh \
  com.samsung.android.bixby.agent \
  com.samsung.android.bixby.wakeup \
  com.samsung.android.forest \
  com.samsung.android.game.gos \
  com.samsung.android.game.gametools \
  com.samsung.android.game.gamehome \
  com.facebook.katana \
  com.facebook.services \
  com.facebook.appmanager \
  com.facebook.system \
  com.samsung.android.scloud \
  com.samsung.android.smartsuggestions \
  com.mygalaxy.service \
  com.wssyncmldm \
  com.samsung.aasaservice \
  com.samsung.android.dqagent \
  com.samsung.android.sm.devicesecurity
 do
  pm disable-user --user 0 "$pkg" >/dev/null 2>&1
done

# Full snapshot list (prefer /data/local/tmp — survives better than Download)
for LIST in \
  /data/local/tmp/cluster_lockdown.packages.txt \
  /data/local/tmp/s23_cluster_lockdown.packages.txt \
  /sdcard/Download/s23_cluster_lockdown.packages.txt \
  /sdcard/Download/s10_cluster_lockdown.packages.txt
do
  if [ -f "$LIST" ]; then
    echo "$(date): applying package list $LIST" >> "$LOG"
    while IFS= read -r pkg || [ -n "$pkg" ]; do
      [ -z "$pkg" ] && continue
      case "$pkg" in \#*) continue ;; esac
      pm disable-user --user 0 "$pkg" >/dev/null 2>&1
    done < "$LIST"
    break
  fi
done

# --- settings (persist across reboot) ---
settings put global ram_expand_size 0
settings put global restricted_device_performance 0,0
settings put global stay_on_while_plugged_in 15
settings put global wifi_power_save 0
settings put global wifi_sleep_policy 2
settings put global low_power 0
settings put global low_power_sticky 0
settings put global app_auto_restriction_enabled 0
settings put global adaptive_battery_management_enabled 0
settings put global rampart_main_switch_enabled 0
settings put global rampart_auto_enabled_switch_enabled 0
settings put global rampart_strict_protection_switch_enabled 0
settings put global rampart_enabled_message_guard 0
settings put global rampart_blocked_unknown_apps 0
settings put global protect_battery 0
settings put global adb_enabled 1
settings put secure adaptive_sleep 0
settings put system intelligent_sleep_mode 0

# --- worker apps ---
dumpsys deviceidle whitelist +com.orailnoor.privatelm >/dev/null 2>&1
dumpsys deviceidle whitelist +com.tailscale.ipn >/dev/null 2>&1
cmd deviceidle whitelist +com.orailnoor.privatelm >/dev/null 2>&1
cmd deviceidle whitelist +com.tailscale.ipn >/dev/null 2>&1
cmd appops set com.orailnoor.privatelm RUN_ANY_IN_BACKGROUND allow >/dev/null 2>&1
cmd appops set com.tailscale.ipn RUN_ANY_IN_BACKGROUND allow >/dev/null 2>&1
cmd appops set com.orailnoor.privatelm WAKE_LOCK allow >/dev/null 2>&1
cmd appops set com.tailscale.ipn WAKE_LOCK allow >/dev/null 2>&1
cmd appops set com.orailnoor.privatelm AUTO_REVOKE_PERMISSIONS_IF_UNUSED ignore >/dev/null 2>&1
cmd appops set com.tailscale.ipn AUTO_REVOKE_PERMISSIONS_IF_UNUSED ignore >/dev/null 2>&1

# --- USB: always file transfer (MTP). Samsung persist.sys.usb.config needs root. ---
svc usb setFunctions mtp >/dev/null 2>&1
svc usb setScreenUnlockedFunctions mtp >/dev/null 2>&1
svc usb enableUsbDataSignal true >/dev/null 2>&1

svc power stayon true >/dev/null 2>&1
cmd power set-adaptive-power-saver-enabled false >/dev/null 2>&1
cmd power set-mode 0 >/dev/null 2>&1

echo "$(date): lockdown done usb=$(svc usb getFunctions 2>/dev/null)" >> "$LOG"
