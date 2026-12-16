#!/system/bin/sh
# On-device daemon — runs entirely on the phone (shell UID).
LOG=/data/local/tmp/s23_cluster_daemon.log
SCRIPT=/data/local/tmp/s23_cluster_lockdown.sh
PIDFILE=/data/local/tmp/s23_cluster_daemon.pid

# Drop stale pid file if process is gone
if [ -f "$PIDFILE" ]; then
  old=$(cat "$PIDFILE" 2>/dev/null)
  if [ -n "$old" ] && [ -d "/proc/$old" ]; then
    cmd=$(tr '\0' ' ' < "/proc/$old/cmdline" 2>/dev/null)
    case "$cmd" in
      *s23_cluster_daemon*) echo "$(date): already running pid=$old" >> "$LOG"; exit 0 ;;
    esac
  fi
  rm -f "$PIDFILE"
fi

echo $$ > "$PIDFILE"
echo "$(date): daemon start pid=$$" >> "$LOG"

while true; do
  if [ -f "$SCRIPT" ]; then
    sh "$SCRIPT" >> "$LOG" 2>&1
  else
    settings put global adb_enabled 1
    svc usb setFunctions mtp >/dev/null 2>&1
    svc usb setScreenUnlockedFunctions mtp >/dev/null 2>&1
    svc usb enableUsbDataSignal true >/dev/null 2>&1
  fi
  sleep 60
done
