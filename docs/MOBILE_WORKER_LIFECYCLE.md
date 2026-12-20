# Mobile worker lifecycle

Android and iOS workers report lifecycle and resource observations to the
server. These observations control scheduling eligibility, while the existing
qualification gates still decide inference membership.

The mobile policy recognizes network reachability, foreground state, screen
state, thermal limit, memory pressure, battery level and charging state.

Android may remain a candidate while the app is foregrounded and the resource
checks are clear. iOS is placed into standby when the app is backgrounded or
the screen is off because continuous RPC execution requires device-specific
validation. A worker at its thermal limit, below its memory requirement or
without network reachability is excluded from the current candidate set.

The policy is implemented in `cluster-dashboard/mobile_worker.py`. It is pure
and does not alter device settings, launch RPC processes or claim that a
mobile device has passed live inference qualification.


## Dynamic per-device backend placement

Backend mobile placement is dynamic per device (no blanket global exclusion by
default). The coordinator maintains a per-device memory telemetry contract
(`measured|estimated|stale|unavailable`), persistent overhead profiles and
runtime policy controls; stale/unavailable telemetry yields zero scheduling
capacity and failed mobile allocations quarantine/drain the device and replan
automatically when `automatic_fallback` is enabled. See
`deploy/systemd/README.md` for the formula and `/api/mobile/policy`,
`/api/mobile/status`, `/api/workers/mobile-profiles` APIs.
