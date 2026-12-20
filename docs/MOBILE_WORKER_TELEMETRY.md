# Mobile worker telemetry

Android and iOS workers report memory to the dashboard only after the worker
is started and the app has been built with an explicit HTTPS telemetry URL.
Tailscale presence alone is not a memory measurement.

Build the app with the dashboard address reachable from the phone:

```bash
flutter build apk \
  --dart-define=COMPUTE_KOMBINAT_TELEMETRY_URL=https://andruser.example:8787
```

If the dashboard is not configured to trust the LAN client automatically, add
the dashboard bearer token at build time as
`COMPUTE_KOMBINAT_DASHBOARD_TOKEN=...`. Never disable certificate validation.
The dashboard certificate must have a SAN matching the hostname used by the
phone and be trusted by Android/iOS.

The worker registers at `/api/v1/workers/register`, receives a per-device
registration token, and sends authenticated metrics every ~12 seconds to
`/api/v1/workers/<device_id>/metrics`. It reports `memory_total_mib` and
`memory_available_mib`; the dashboard marks the source as `worker_telemetry`.

For an already-installed development build, the same URL can be supplied by
the app's `ClusterService.configureDashboardTelemetry` setting. An empty URL
disables telemetry. The URL validator accepts HTTPS only, so an HTTP endpoint
cannot silently downgrade the connection.

Until a worker registers and sends metrics, the dashboard must show RAM as
unknown (`—`) rather than estimating it from a Tailscale connection or an open
RPC port.
