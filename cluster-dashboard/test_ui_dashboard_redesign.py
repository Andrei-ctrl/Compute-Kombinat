import re
import unittest
from pathlib import Path


class UiDashboardRedesignContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = (Path(__file__).resolve().parent / "index.html").read_text(
            encoding="utf-8"
        )

    def _function_body(self, name):
        start = self.html.index(f"function {name}(")
        paren = self.html.index("(", start)
        depth = 0
        cursor = paren
        while cursor < len(self.html):
            if self.html[cursor] == "(":
                depth += 1
            elif self.html[cursor] == ")":
                depth -= 1
                if depth == 0:
                    break
            cursor += 1
        brace = self.html.index("{", cursor)
        depth = 0
        for index in range(brace, len(self.html)):
            char = self.html[index]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return self.html[start : index + 1]
        self.fail(f"unterminated function {name}")

    def _handler_body(self, anchor):
        start = self.html.index(anchor)
        brace = self.html.index("{", start)
        depth = 0
        for index in range(brace, len(self.html)):
            char = self.html[index]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return self.html[start : index + 1]
        self.fail(f"unterminated handler {anchor}")

    def _view_html(self, start_id, end_id):
        start = self.html.index(f'id="{start_id}"')
        end = self.html.index(f'id="{end_id}"', start)
        return self.html[start:end]

    def _css(self):
        start = self.html.index("/* —— Dashboard redesign:")
        end = self.html.index("</style></head><body>", start)
        return self.html[start:end]

    def test_operations_worker_row_layout_restores_machine_table_and_keeps_diagnostics_out(self):
        operations = self._view_html("view-operations", "view-factory")
        order = [
            "operationsSummary",
            "activeModelPanel",
            "workerRowsPanel",
            "layerAllocationPanel",
            "operationalAlertsPanel",
        ]
        positions = [operations.index(f'id="{item}"') for item in order]
        self.assertEqual(positions, sorted(positions))
        for element_id in (
            "opsClusterSummary",
            "activeModelName",
            "activeModelStatus",
            "activeModelServing",
            "activeModelLoadBadge",
            "workerRowsPanel",
            "operationsMachineTable",
            "operationsMachineRows",
            "layerAllocation",
            "operationalAlerts",
            "operationsDiagnosticsOpen",
            "workerCount",
        ):
            self.assertIn(f'id="{element_id}"', operations)
        self.assertIn("CLUSTER SUMMARY", operations)
        self.assertIn("ACTIVE MODEL &amp; SERVING STATUS", operations)
        self.assertIn("MACHINES OF THE COLLECTIVE", operations)
        self.assertIn("LAYER ALLOCATION", operations)
        self.assertIn("RECENT OPERATIONAL ALERTS", operations)
        self.assertIn('class="machine-table worker-table"', operations)
        for header in (
            "<th>MACHINE</th>",
            "<th>MEMORY / RAM</th>",
            "<th>ACCELERATOR</th>",
            "<th>ALLOCATION</th>",
            "<th>STATUS</th>",
            "<th>NETWORK</th>",
            "<th>DETAILS</th>",
        ):
            self.assertIn(header, operations)
        self.assertIn("ONE ROW PER PHYSICAL DEVICE", operations)
        self.assertIn('<tbody id="operationsMachineRows"', operations)
        # The card grid is gone from Operations and the dashboard markup.
        self.assertNotIn('id="workerCards"', operations)
        self.assertNotIn("workerCardsPanel", operations)
        self.assertNotIn("worker-cards", self.html)
        self.assertNotIn('class="worker-card"', self.html)
        self.assertNotIn("renderCompactWorkerCard", self.html)
        # Large diagnostic blocks are no longer part of the default Operations view.
        for moved_id in (
            "availableWorkers",
            "coordinatorStatus",
            "allocationCompare",
            "snapshotAge",
            "machineRows",
            "dutyBoard",
        ):
            self.assertNotIn(f'id="{moved_id}"', operations)
        diagnostics = self.html[self.html.index('id="view-diag"') : self.html.index("<footer>")]
        for diagnostic_id in (
            "availableWorkers",
            "coordinatorStatus",
            "allocationCompare",
            "snapshotAge",
            "machineRows",
            "dutyBoard",
            "operationsDiagnosticsPanel",
            "operationsDiagnosticsBody",
            "operationsDetailsRaw",
        ):
            self.assertIn(f'id="{diagnostic_id}"', diagnostics)
        render_ops = self._function_body("renderOperations")
        for fn in (
            "renderOperationsSummary",
            "renderActiveModel",
            "renderOperationsWorkerRows",
            "renderCompactAllocations",
            "renderOperationalAlerts",
            "renderOperationsDiagnostics",
        ):
            self.assertIn(f"{fn}(data)", render_ops)
        self.assertNotIn("renderCompactWorkerCard", render_ops)
        refresh = self._function_body("refresh")
        self.assertIn("renderOperations(data);", refresh)
        diagnostics_render = self._function_body("renderOperationsDiagnostics")
        self.assertIn("ops.diagnostics", diagnostics_render)
        self.assertIn("ops.details", diagnostics_render)
        self.assertIn("esc(diagText)", diagnostics_render)
        self.assertIn("esc(detailsText)", diagnostics_render)
        self.assertIn("setView('diag')", self._handler_body("$('operationsDiagnosticsOpen').onclick="))

    def test_worker_rows_render_one_physical_machine_per_row_dedupe_and_canonical_accelerator(self):
        rows_fn = self._function_body("operationsWorkerRows")
        summary_list = self._function_body("operationsSummaryWorkerList")
        slot_fn = self._function_body("isRpcSlotRecord")
        identity = self._function_body("workerRowIdentityKeys")
        row_fn = self._function_body("renderOperationsWorkerRowHtml")
        render_rows = self._function_body("renderOperationsWorkerRows")
        alloc_fn = self._function_body("workerAllocationCellHtml")
        canonical = self._function_body("canonicalAcceleratorName")
        acc_text = self._function_body("workerRowAcceleratorText")
        ram = self._function_body("workerRowRamText")
        subtitle = self._function_body("workerRowSubtitle")
        status = self._function_body("workerRowStatusInfo")

        for needle in (
            "summary.workers",
            "summary.machines",
            "summary.physical_machines",
            "data.machines",
            "findRawMachineForWorker",
            "byKey",
            "isRpcSlotRecord",
            "mergeWorkerRecordValue",
        ):
            self.assertIn(needle, rows_fn + summary_list)
        for needle in (
            "is_rpc_slot",
            "rpc_slot",
            "physical===false",
            "is_physical===false",
            "rpc_slot",
        ):
            self.assertIn(needle, slot_fn)
        for needle in ("endpoint", "addEndpoint", "addKey('pm'", "addKey('id'", "keys.push"):
            self.assertIn(needle, identity)
        # RPC slots are never enumerated as physical machine rows.
        self.assertNotIn("summary.rpc_slots", rows_fn)
        self.assertNotIn("operation.summary.rpc_slots", rows_fn)
        self.assertNotIn("data.rpc_slots", rows_fn)
        self.assertNotIn("data.rpc", rows_fn)
        # Worker row structure uses machine-table rows with columns and a Details action.
        for needle in (
            '<tr class="worker-row',
            'data-physical-device=',
            'data-worker-id=',
            'data-worker-details=',
            '>Details</button>',
            'worker-row-ram',
            'worker-row-accelerator',
            'worker-row-status',
            'worker-row-network',
            'compactWorkerBadges(w,m,data)',
            'renderCompactBadgeHtml',
        ):
            self.assertIn(needle, row_fn)
        self.assertIn("workerAllocationCellHtml(row,data,mobile)", row_fn)
        for needle in ("operationsWorkerRows(data)", "operationsMachineRows", "workerCount", "physical"):
            self.assertIn(needle, render_rows)
        self.assertNotIn("worker-card", row_fn + render_rows)
        self.assertNotIn("renderCompactWorkerCard", self.html)
        # One canonical accelerator per row and compact aligned RAM.
        self.assertIn("replace(/^(nvidia\\s+)?geforce\\s+/i,'')", canonical)
        self.assertIn("replace(/^nvidia\\s+/i,'')", canonical)
        self.assertIn("compactAccelerator(row.worker||{},row.machine||null)", acc_text)
        self.assertIn("compactMemory(row.worker||{},row.machine||null)", ram)
        for needle in ("w.device_type", "w.os", "m.role", "compactWorkerStateLabel", "m.serving", "w.serving"):
            self.assertIn(needle, subtitle + status)
        # The compact main row omits verbose evidence; it lives in details/diagnostics.
        compact_body = row_fn + alloc_fn + subtitle + ram + acc_text + status
        for forbidden in (
            "memory_source",
            "observed_at",
            "last_seen",
            "rpc_protocol",
            "protocol_version",
            "qualification_gates",
            "exclusion_code",
            "exclusion_reason",
            "workerTelemetryHtml",
            "hardwareBreakdownHtml",
            "endpoint",
        ):
            self.assertNotIn(forbidden, compact_body)
        for raw in ("${name}", "${id}", "${subtitle}", "${ramText}", "${accText}"):
            self.assertNotIn(raw, row_fn)
        css = self._css()
        for rule in (
            ".worker-table{min-width:900px;table-layout:fixed}",
            ".worker-row-ram{",
            ".worker-row-accelerator{",
            ".worker-row-allocation{",
            ".worker-row-status{",
            ".worker-row-network{",
            ".worker-row-network .ops-badge{",
        ):
            self.assertIn(rule, css)

    def test_compact_badges_use_relevant_transport_states_with_tones_and_reasons(self):
        badges = self._function_body("compactWorkerBadges")
        tone = self._function_body("badgeTone")
        render = self._function_body("renderCompactBadgeHtml")
        for needle in (
            "LAN online",
            "LAN offline",
            "Tailscale online",
            "Tailscale offline",
            "RPC ready",
            "RPC unavailable",
            "reason:",
            "seen.has(dedupe)",
            "seen.has(labelKey)",
            "if(seen.has(dedupe)||seen.has(labelKey)) continue;",
        ):
            self.assertIn(needle, badges)
        self.assertIn("if(out.length) return out;", badges)
        self.assertIn("red", tone)
        self.assertIn("amber", tone)
        self.assertIn("green", tone)
        self.assertIn("badgeTone(b.state,label)", render)
        self.assertIn("esc(reason)", render)
        css = self._css()
        for rule in (
            ".ops-badge.red{",
            ".ops-badge.amber{",
            ".ops-badge.green{",
            ".worker-row-network{",
            ".worker-row-network .ops-badge{",
            ".worker-row-status{",
            ".worker-row-allocation{",
            ".worker-row-ram{",
        ):
            self.assertIn(rule, css)

    def test_compact_allocations_render_one_row_per_physical_device_and_merge_backends(self):
        normalize = self._function_body("compactNormalizeAllocationRow")
        fallback = self._function_body("compactAllocationsFromMachines")
        rows = self._function_body("compactAllocationRows")
        render = self._function_body("renderCompactAllocations")
        self.assertIn("Array.isArray(summary.allocations)", rows)
        self.assertIn("compactNormalizeAllocationRow", rows)
        self.assertIn("merged.get(key)", rows)
        self.assertIn("merged.set(key", rows)
        self.assertIn("backends", normalize)
        self.assertIn("Array.isArray(r.backends)", normalize)
        self.assertIn("compactBackendLabel(b)", normalize)
        backend_label = self._function_body("compactBackendLabel")
        self.assertIn("canonicalAcceleratorName", backend_label)
        self.assertIn("machineHardwareEntries(machine)", fallback)
        self.assertIn("const key=(rowId||name).toLowerCase()", fallback)
        self.assertIn("existing.backends.push(backend)", fallback)
        self.assertIn("existing.total=", fallback)
        self.assertIn("[...merged.values()]", fallback)
        for needle in (
            'class="allocation-physical-row"',
            'class="allocation-backends"',
            "row.name",
            "row.total",
            "layers unknown",
            "not selected",
            "unknown",
            "backend.label",
            "esc(backend.label)",
        ):
            self.assertIn(needle, render)
        self.assertNotIn("hardwareBreakdownHtml", render)
        self.assertNotIn("workerTelemetryHtml", render)
        self.assertNotIn("device-row", render)
        self.assertIn("Allocation not reported.", render)
        self.assertIn("summary.allocations", rows)
        css = self._css()
        self.assertIn(".allocation-physical-row{display:grid;grid-template-columns:minmax(120px,.7fr) minmax(0,1.3fr)", css)

    def test_operational_alerts_are_structured_escaped_and_never_invented(self):
        render = self._function_body("renderOperationalAlerts")
        self.assertIn("ops.summary.alerts", render)
        self.assertIn("Array.isArray", render)
        self.assertIn("No operational alerts reported.", render)
        self.assertIn("severity", render)
        self.assertIn("alert.message", render)
        self.assertIn("esc(message)", render)
        self.assertIn("class=\"ops-alert ${tone}\"", render)
        self.assertIn("alert-badge ${tone}", render)
        css = self._css()
        for rule in (".ops-alert.red{", ".ops-alert.amber{", ".ops-alert.green{", ".alert-badge.red{", ".alert-badge.amber{", ".alert-badge.green{"):
            self.assertIn(rule, css)

    def test_worker_details_drawer_content_keyboard_focus_and_escaping(self):
        html = self.html
        for element_id in (
            "workerDetailsDrawer",
            "workerDetailsBackdrop",
            "workerDetailsTitle",
            "workerDetailsBody",
            "workerDetailsClose",
        ):
            self.assertIn(f'id="{element_id}"', html)
        drawer_markup = html[html.index('id="workerDetailsDrawer"') : html.index('id="authDialog"')]
        self.assertIn('role="dialog"', drawer_markup)
        self.assertIn('aria-modal="true"', drawer_markup)
        self.assertIn("hidden", drawer_markup)
        self.assertIn("Close", drawer_markup)

        render = self._function_body("renderWorkerDetailsHtml")
        for needle in (
            "Endpoints &amp; addresses",
            "LAN endpoint",
            "Tailscale address",
            "RPC endpoint",
            "Endpoint aliases",
            "RPC / protocol version",
            "RPC slots &amp; layer ranges",
            "details.rpc_slots",
            "details.raw_rpc_rows",
            "Layer ranges",
            "Telemetry freshness",
            "Telemetry age",
            "details.telemetry_age_s",
            "Allocatable memory",
            "Qualification gates",
            "Exclusion category",
            "details.exclusion_category",
            "Exclusion reason",
            "Raw GPU / CPU metrics",
            "Raw GPU / CPU metrics",
            "Recent worker events",
            "Backend breakdown",
            "All worker telemetry",
            "workerTelemetryHtml(machine,data,role)",
            "machineQualificationInfo",
            "machineMemoryInfo",
            "machineProtocolInfo",
            "details.recent_worker_events",
            "details.allocatable_mib",
            "details.qualification_gates",
            "details.exclusion_reason",
            "details.qualification_gates",
            "esc(rawMetricsText)",
            "esc(rawDetailsText)",
            "esc(detailValueText(value))",
            "esc(detailValueText(event))",
            "esc(line)",
        ):
            self.assertIn(needle, render)
        details_data = self._function_body("workerDetailsData")
        self.assertIn("operationsWorkerRows(data||{})", details_data)
        self.assertIn("identityKeys", details_data)
        open_fn = self._function_body("openWorkerDetails")
        close_fn = self._function_body("closeWorkerDetails")
        for needle in (
            "workerDetailsState.lastFocus=document.activeElement",
            "workerDetailsState.id=key",
            "body.innerHTML=renderWorkerDetailsHtml(lastState||{},key)",
            "drawer.hidden=false",
            "backdrop.hidden=false",
            "drawer.setAttribute('aria-hidden','false')",
            "document.body.classList.add('drawer-open')",
            "closeBtn.focus()",
        ):
            self.assertIn(needle, open_fn)
        for needle in (
            "drawer.hidden=true",
            "backdrop.hidden=true",
            "drawer.setAttribute('aria-hidden','true')",
            "document.body.classList.remove('drawer-open')",
            "workerDetailsState.lastFocus",
            "focusTarget.focus()",
        ):
            self.assertIn(needle, close_fn)
        self.assertIn("$('workerDetailsClose').onclick=()=>{closeWorkerDetails();};", self.html)
        self.assertIn("$('workerDetailsBackdrop').onclick=()=>{closeWorkerDetails();};", self.html)
        keyboard = self._handler_body("document.addEventListener('keydown',ev=>{\n  const drawer=$('workerDetailsDrawer');")
        self.assertIn("ev.key==='Escape'", keyboard)
        self.assertIn("closeWorkerDetails()", keyboard)
        self.assertIn("ev.key==='Tab'", keyboard)
        self.assertIn("first.focus()", keyboard)
        self.assertIn("last.focus()", keyboard)
        self.assertIn("[data-worker-details]", self.html)
        self.assertIn("openWorkerDetails(trigger.getAttribute('data-worker-details'))", self.html)
        css = self._css()
        for rule in (
            ".details-drawer{position:fixed;top:0;right:0;bottom:0;",
            ".details-drawer[hidden]{display:none}",
            ".drawer-backdrop[hidden]{display:none}",
            "body.drawer-open{overflow:hidden}",
            ".drawer-body{",
        ):
            self.assertIn(rule, css)

    def test_deployment_history_fixed_height_scroll_latest_25_pagination_and_newest_first(self):
        factory = self._view_html("view-factory", "view-bench")
        for element_id in (
            "deploymentHistoryPanel",
            "deploymentHistoryCount",
            "deploymentHistoryTable",
            "deploymentHistory",
            "deploymentHistoryScroller",
            "historyLoadMore",
        ):
            self.assertIn(f'id="{element_id}"', factory)
        self.assertIn("LATEST 25 DEFAULT", factory)
        self.assertIn("NEWEST FIRST", factory)
        css = self._css()
        self.assertIn(".deployment-history-panel .history-scroll{height:400px;min-height:360px;max-height:440px;overflow-y:auto", css)
        self.assertIn(".deployment-history-panel .history-table thead th{position:sticky;top:0", css)
        self.assertIn(".deployment-history-panel .history-table tr.history-row td{height:44px;max-height:52px", css)
        self.assertIn(".history-message{display:block;max-width:260px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap", css)

        self.assertIn("const HISTORY_PAGE_LIMIT=25;", self.html)
        fetch_history = self._function_body("fetchDeploymentHistory")
        for needle in (
            "/api/deployment-history?limit=25&offset='+offset",
            "&model='+encodeURIComponent(filters.model||'')",
            "&status='+encodeURIComponent(filters.status||'')",
            "&date_from='+encodeURIComponent(filters.date_from||'')",
            "&date_to='+encodeURIComponent(filters.date_to||'')",
            "credentials:'same-origin'",
            "res.status===401||res.status===403",
            "res.status===404||res.status===405||res.status===501",
            "fetchLegacyDeploymentHistory",
            "Array.isArray(data.items)",
            "data.has_more===true",
            "deploymentHistoryState.items.concat(items)",
            "deploymentHistoryState.has_more",
            "updateDeploymentHistoryControls()",
        ):
            self.assertIn(needle, fetch_history)
        legacy = self._function_body("fetchLegacyDeploymentHistory")
        self.assertIn("/api/deployments/history?limit=50", legacy)
        self.assertIn("Array.isArray(data.deployments)", legacy)
        self.assertIn("slice(0,25)", legacy)
        self.assertIn("max 25", legacy)
        render_history = self._function_body("renderDeploymentHistory")
        self.assertIn("listOverride.slice(0,25)", render_history)
        self.assertIn("data.deployment_history", render_history)
        self.assertIn("sortHistoryNewestFirst", render_history)
        self.assertIn("historyTimestampMs", self._function_body("sortHistoryNewestFirst"))
        self.assertIn("deploymentHistoryState.has_more", self._function_body("updateDeploymentHistoryControls"))
        self.assertIn("historyLoadMore", self._function_body("updateDeploymentHistoryControls"))
        self.assertIn("fetchDeploymentHistory({append:true})", self._handler_body("$('historyLoadMore').onclick="))
        self.assertIn("deploymentHistoryScroller", self._handler_body("$('deploymentHistoryScroller').addEventListener('scroll'"))
        scroll_handler = self._handler_body("$('deploymentHistoryScroller').addEventListener('scroll'")
        self.assertIn("scrollHeight-el.scrollTop-el.clientHeight<=48", scroll_handler)
        self.assertIn("deploymentHistoryState.has_more", scroll_handler)
        self.assertIn("fetchDeploymentHistory({append:true})", scroll_handler)

    def test_history_filters_model_status_and_date_controls(self):
        factory = self._view_html("view-factory", "view-bench")
        for element_id in (
            "historyFilterModel",
            "historyFilterStatus",
            "historyDateFrom",
            "historyDateTo",
            "historyApplyFilters",
            "historyResetFilters",
        ):
            self.assertIn(f'id="{element_id}"', factory)
        self.assertIn('id="historyFilterModel" type="search"', factory)
        self.assertIn('id="historyDateFrom" type="date"', factory)
        self.assertIn('id="historyDateTo" type="date"', factory)
        read_filters = self._function_body("deploymentHistoryFiltersFromDom")
        for needle in ("historyFilterModel", "historyFilterStatus", "historyDateFrom", "historyDateTo", "model:", "status:", "date_from:", "date_to:"):
            self.assertIn(needle, read_filters)
        apply_handler = self._handler_body("$('historyApplyFilters').onclick=")
        self.assertIn("fetchDeploymentHistory({force:true})", apply_handler)
        reset_handler = self._handler_body("$('historyResetFilters').onclick=")
        self.assertIn("historyFilterModel", reset_handler)
        self.assertIn("historyFilterStatus", reset_handler)
        self.assertIn("historyDateFrom", reset_handler)
        self.assertIn("historyDateTo", reset_handler)
        self.assertIn("fetchDeploymentHistory({force:true})", reset_handler)
        legacy_match = self._function_body("legacyDeploymentMatches")
        for needle in ("filters", "f.model", "f.status", "f.date_from", "f.date_to", "historyTimestampMs"):
            self.assertIn(needle, legacy_match)
        self.assertIn("$('historyFilterModel').addEventListener('keydown'", self.html)

    def test_history_clear_export_confirmation_auth_and_error_handling(self):
        factory = self._view_html("view-factory", "view-bench")
        self.assertIn('id="historyClear"', factory)
        self.assertIn('id="historyExport"', factory)
        self.assertIn("Clear history", factory)
        self.assertIn("Export diagnostics", factory)
        clear_fn = self._function_body("clearDeploymentHistory")
        for needle in (
            "window.confirm(",
            "fetch('/api/deployment-history/clear'",
            "method:'POST'",
            "credentials:'same-origin'",
            "res.status===401||res.status===403",
            "res.status===404||res.status===405||res.status===501",
            "data.ok===false",
            "Clear history failed:",
            "deploymentHistoryState.items=[]",
            "Deployment history cleared.",
        ):
            self.assertIn(needle, clear_fn)
        export_fn = self._function_body("exportDeploymentHistory")
        for needle in (
            "fetch('/api/deployment-history/export'",
            "credentials:'same-origin'",
            "res.status===401||res.status===403",
            "res.status===404||res.status===405||res.status===501",
            "res.blob()",
            "URL.createObjectURL(blob)",
            "link.download=",
            "link.click()",
            "Export diagnostics failed:",
        ):
            self.assertIn(needle, export_fn)
        self.assertIn("clearDeploymentHistory()", self._handler_body("$('historyClear').onclick="))
        self.assertIn("exportDeploymentHistory()", self._handler_body("$('historyExport').onclick="))

    def test_deployment_history_row_expansion_fetches_full_logs_on_demand_with_escaping(self):
        render_history = self._function_body("renderDeploymentHistory")
        self.assertIn('class="history-expand"', render_history)
        self.assertIn("data-history-expand=", render_history)
        self.assertIn("aria-expanded=", render_history)
        self.assertIn('class="history-message"', render_history)
        self.assertIn('title="${esc(fullMessage)}"', render_history)
        self.assertIn("esc(fullMessage)", render_history)
        self.assertIn("row('Error',rec.error)", self._function_body("renderDeploymentHistoryDetailRow"))
        self.assertIn("rec.finished_at||rec.updated_at||rec.started_at||rec.created_at", render_history)
        self.assertIn("verificationText(rec.placement_verification)", render_history)
        self.assertIn("rec.request_id", render_history)
        self.assertIn("renderDeploymentHistoryDetailRow(rec,key)", render_history)
        detail_row = self._function_body("renderDeploymentHistoryDetailRow")
        for needle in (
            'class="history-details-row"',
            "FULL LOGS",
            "Loading full logs…",
            "No logs reported for this deployment.",
            "esc(fallbackLogs)",
            "esc(messageParts.join('\\n'))",
            "esc(rawJson)",
            "historyEmbeddedLogs",
            "esc(error)",
        ):
            self.assertIn(needle, detail_row)
        toggle = self._function_body("toggleDeploymentHistoryDetail")
        self.assertIn("fetchDeploymentHistoryDetail(cacheKey,found.rec)", toggle)
        self.assertIn("deploymentHistoryState.expandedKey", toggle)
        detail_fetch = self._function_body("fetchDeploymentHistoryDetail")
        for needle in (
            "deploymentHistoryDetailCache",
            "firstPresentValue([rec&&rec.id,rec&&rec.deployment_id,rec&&rec.request_id])",
            "fetch('/api/deployment-history/'+encodeURIComponent(String(id))",
            "credentials:'same-origin'",
            "res.status===401||res.status===403",
            "res.status===404||res.status===405||res.status===501",
            "Administrator sign-in required to load full deployment logs.",
            "Full deployment logs are unavailable",
            "deploymentHistoryState.logsError",
            "renderDeploymentHistory(lastState||{})",
        ):
            self.assertIn(needle, detail_fetch)
        self.assertIn("$('deploymentHistory').addEventListener('click'", self.html)
        history_click = self._handler_body("$('deploymentHistory').addEventListener('click'")
        self.assertIn("[data-history-expand],[data-history-row]", history_click)
        self.assertIn("toggleDeploymentHistoryDetail(key)", history_click)

    def test_radio_room_focused_chat_controls_copy_actions_timestamps_and_generation_status(self):
        radio = self._view_html("view-radio", "view-diag")
        for element_id in (
            "radioRoom",
            "radioModel",
            "chatStatus",
            "radioServingStatus",
            "radioDevices",
            "transcript",
            "chatForm",
            "chatInput",
            "chatSend",
            "chatClear",
            "chatCopyAll",
            "chatGenerating",
        ):
            self.assertIn(f'id="{element_id}"', radio)
        self.assertIn("Copy all", radio)
        self.assertIn("Clear", radio)
        self.assertIn("Send", radio)
        self.assertNotIn("scheduleProfiles", radio)
        self.assertNotIn("workerCards", radio)

        render_chat = self._function_body("renderChat")
        for needle in (
            "data-copy-msg=",
            "data-copy-markdown=",
            "data-regenerate=",
            "Copy markdown",
            "Regenerate",
            "assistant-actions",
            "chatMessageTimestamp(msg)",
            "class=\"bubble-time\"",
            "Response timestamp",
            "chatGenerating",
            "Generating response…",
            "Generating response… ▮",
            "box.setAttribute('aria-busy'",
            "GENERATING",
            "chatBusy",
        ):
            self.assertIn(needle, render_chat)
        # Every assistant bubble action row carries all three actions.
        self.assertIn("title=\"Copy response\">Copy</button>", render_chat)
        self.assertIn("title=\"Copy response as markdown\">Copy markdown</button>", render_chat)
        self.assertIn("title=\"Regenerate response\">Regenerate</button>", render_chat)
        self.assertNotIn("${msg.content}", render_chat)

        timestamp = self._function_body("chatMessageTimestamp")
        self.assertIn("toLocaleTimeString('en-GB'", timestamp)
        self.assertIn("toISOString()", timestamp)
        self.assertIn("finishedAt", timestamp)
        self.assertIn("createdAt", timestamp)
        copy_all = self._handler_body("$('chatCopyAll').onclick=")
        self.assertIn("conversationCopyText()", copy_all)
        self.assertIn("copyToClipboard(text)", copy_all)
        self.assertIn("flashButtonLabel($('chatCopyAll'),'Copied all')", copy_all)
        self.assertIn("Copied all", copy_all)
        copy_text = self._function_body("conversationCopyText")
        self.assertIn("Operator", copy_text)
        self.assertIn("Radio", copy_text)
        self.assertIn("msg.content", copy_text)
        clear_handler = self._handler_body("$('chatClear').onclick=")
        self.assertIn("chat.length=0", clear_handler)
        self.assertIn("renderChat(true)", clear_handler)
        self.assertIn("renderConversationHistory()", clear_handler)

        copy = self._function_body("copyToClipboard")
        self.assertIn("navigator.clipboard.writeText", copy)
        self.assertIn("document.execCommand('copy')", copy)
        self.assertIn("typeof navigator!=='undefined'", copy)
        self.assertIn("Copy failed. Select the text manually.", self.html)
        self.assertIn("flashButtonLabel(target,'Copied')", self.html)
        self.assertIn("flashButtonLabel(target,'Copied markdown')", self.html)
        self.assertIn("Copied all", self.html)
        self.assertIn("$('chatCopyAll').onclick=", self.html)
        self.assertIn("$('chatClear').onclick=", self.html)

        render_radio = self._function_body("renderRadio")
        self.assertIn("radioServingStatus", render_radio)
        self.assertIn("Serving", render_radio)
        self.assertIn("Not serving", render_radio)
        save_history = self._function_body("saveRadioHistory")
        self.assertIn("createdAt:m.createdAt", save_history)
        self.assertIn("finishedAt:m.finishedAt", save_history)
        load_conversation = self._function_body("loadConversation")
        self.assertIn("createdAt:Number.isFinite", load_conversation)
        stream = self._function_body("streamChatReply")
        self.assertIn("reply.createdAt=reply.createdAt||reply.startedAt;", stream)
        self.assertIn("reply.finishedAt=Date.now();", stream)

    def test_new_ui_escapes_untrusted_values_and_has_no_external_dependencies(self):
        for name in (
            "renderOperationsWorkerRowHtml",
            "workerAllocationCellHtml",
            "renderCompactBadgeHtml",
            "renderCompactAllocations",
            "renderOperationalAlerts",
            "renderWorkerDetailsHtml",
            "renderDeploymentHistory",
            "renderDeploymentHistoryDetailRow",
            "renderLoadDiagnostics",
            "historyFailureDiagnosticsHtml",
            "renderRadio",
            "renderChat",
        ):
            body = self._function_body(name)
            if name in ("renderRadio",):
                continue
            self.assertIn("esc(", body, f"{name} must escape dynamic values")
        row = self._function_body("renderOperationsWorkerRowHtml")
        for raw in ("${name}", "${id}", "${subtitle}", "${ramText}", "${accText}"):
            self.assertNotIn(raw, row)
        for needle in ("esc(name)", "esc(id)", "esc(subtitle)", "esc(ramText)", "esc(accText)"):
            self.assertIn(needle, row)
        alloc = self._function_body("workerAllocationCellHtml")
        for raw in ("${plannedText}", "${actualText}"):
            self.assertNotIn(raw, alloc)
        self.assertIn("esc(plannedText)", alloc)
        self.assertIn("esc(actualText)", alloc)
        alerts = self._function_body("renderOperationalAlerts")
        self.assertNotIn("${message}", alerts)
        self.assertNotIn("${alert.message}", alerts)
        history = self._function_body("renderDeploymentHistory")
        self.assertNotIn("${fullMessage}", history)
        self.assertNotIn("${model}", history)
        self.assertNotIn("${failureSummary}", history)
        self.assertIn("esc(failureSummary)", history)
        detail = self._function_body("renderDeploymentHistoryDetailRow")
        self.assertNotIn("${fallbackLogs}", detail)
        self.assertNotIn("${rawJson}", detail)
        self.assertIn("historyFailureDiagnosticsHtml(failure)", detail)
        drawer = self._function_body("renderWorkerDetailsHtml")
        self.assertNotIn("${rawMetricsText}", drawer)
        self.assertNotIn("${rawDetailsText}", drawer)
        self.assertIn("esc(rawMetricsText)", drawer)
        self.assertIn("esc(rawDetailsText)", drawer)
        self.assertIn("events.map(event=>`<li>${esc(detailValueText(event))}</li>`)", drawer)
        load_render = self._function_body("renderLoadDiagnostics")
        for raw in ("${ep.endpoint}", "${ep.connectionState}", "${cls.reason}", "${line}", "${rawText}"):
            self.assertNotIn(raw, load_render)
        self.assertIn("esc(ep.endpoint||'Endpoint unavailable')", load_render)
        self.assertIn("esc(line)", load_render)
        self.assertIn("esc(rawText)", load_render)
        self.assertIsNone(re.search(r"https?://", self.html))
        self.assertIsNone(re.search(r"<script[^>]+src=", self.html))
        self.assertIsNone(re.search(r"<link[^>]+href=", self.html))

    def test_responsive_css_and_tooltips_for_worker_rows_drawer_history_and_radio(self):
        css = self._css()
        for token in (
            ".worker-table{min-width:900px;table-layout:fixed}",
            "@media(max-width:900px){.worker-table{min-width:840px}",
            ".details-drawer{width:min(92vw,560px)}",
            "@media(max-width:550px){.worker-table{min-width:760px}",
            ".details-drawer{width:100vw;border-left:0}",
            ".allocation-physical-row{grid-template-columns:1fr;gap:5px}",
            ".history-filter input,.history-filter select{max-width:none;width:100%}",
            ".deployment-history-panel .history-scroll{height:360px;min-height:360px;max-height:440px}",
            ".radio-actions .btn{min-width:calc(50% - 4px)}",
            "@media(max-width:550px){.deployment-history-panel .history-scroll{height:360px",
            ".load-diag-grid{grid-template-columns:1fr 1fr}",
        ):
            self.assertIn(token, css)
        row = self._function_body("renderOperationsWorkerRowHtml")
        for title in (
            "Operating system and device role",
            "System RAM used / total",
            "Canonical accelerator and memory usage",
            "Worker transport badges",
        ):
            self.assertIn(f'title="{title}"', row)
        self.assertIn("overflow-wrap:anywhere", css)
        self.assertIn(".worker-row-network{display:flex;flex-wrap:wrap;gap:3px", css)
        self.assertNotIn(".worker-card{", css)

if __name__ == "__main__":
    unittest.main()
