import unittest
from pathlib import Path


class UiOperationsLoadHistoryContractTests(unittest.TestCase):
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

    def _view_html(self, start_id, end_id):
        start = self.html.index(f'id="{start_id}"')
        end = self.html.index(f'id="{end_id}"', start)
        return self.html[start:end]

    def test_worker_rows_table_restored_no_cards_rpc_slots_deduped_and_compact(self):
        operations = self._view_html("view-operations", "view-factory")
        self.assertIn('id="workerRowsPanel"', operations)
        self.assertIn('<table class="machine-table worker-table" id="operationsMachineTable"', operations)
        self.assertIn('<tbody id="operationsMachineRows"', operations)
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
        for forbidden in ("workerCards", "worker-cards", "worker-card"):
            self.assertNotIn(forbidden, operations)
            self.assertNotIn(f'class="{forbidden}"', self.html)
        self.assertNotIn("renderCompactWorkerCard", self.html)

        rows = self._function_body("operationsWorkerRows")
        summary_list = self._function_body("operationsSummaryWorkerList")
        slot_guard = self._function_body("isRpcSlotRecord")
        identity = self._function_body("workerRowIdentityKeys")
        row = self._function_body("renderOperationsWorkerRowHtml")
        for needle in ("summary.workers", "summary.machines", "summary.physical_machines", "data.machines"):
            self.assertIn(needle, rows + summary_list)
        self.assertIn("isRpcSlotRecord(w)||isRpcSlotRecord(m)", rows)
        for needle in ("is_rpc_slot", "rpc_slot", "slot_only", "physical===false", "is_physical===false"):
            self.assertIn(needle, slot_guard)
        for needle in (
            "physical_machine_id",
            "machine_id",
            "device_id",
            "endpoint",
            "endpoint_aliases",
            "aliases",
            "host",
            "byKey",
            "identityKeys",
        ):
            self.assertIn(needle, rows + identity)
        self.assertIn("findRawMachineForWorker(data,worker,index)", rows)
        self.assertIn("mergeWorkerRecordValue", rows)
        self.assertNotIn("summary.rpc_slots", rows)
        self.assertNotIn("data.rpc", rows)
        self.assertIn("operationsWorkerRows(data)", self._function_body("renderOperationsWorkerRows"))
        self.assertIn("operationsMachineRows", self._function_body("renderOperationsWorkerRows"))
        for needle in (
            '<tr class="worker-row',
            'data-worker-id=',
            'data-physical-device=',
            'data-worker-details=',
            '>Details</button>',
            'worker-row-ram',
            'worker-row-accelerator',
            'workerAllocationCellHtml(row,data,mobile)',
            'worker-row-status',
            'worker-row-network',
            'compactWorkerBadges(w,m,data)',
            'renderCompactBadgeHtml',
        ):
            self.assertIn(needle, row)
        compact = (
            row
            + self._function_body("workerRowSubtitle")
            + self._function_body("workerRowRamText")
            + self._function_body("workerRowAcceleratorText")
            + self._function_body("workerRowStatusInfo")
            + self._function_body("workerAllocationCellHtml")
        )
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
            self.assertNotIn(forbidden, compact)
        self.assertIn("compactAccelerator(row.worker||{},row.machine||null)", self._function_body("workerRowAcceleratorText"))
        self.assertIn("compactMemory(row.worker||{},row.machine||null)", self._function_body("workerRowRamText"))

    def test_summary_counts_physical_machines_and_rpc_slots_separately(self):
        summary = self._function_body("renderOperationsSummary")
        derived = self._function_body("operationsDerivedRpcSlotCount")
        for needle in (
            "cluster&&cluster.physical_machine_count",
            "cluster&&cluster.rpc_slot_count",
            "summary.physical_machine_count",
            "summary.rpc_slot_count",
            "physical",
            "RPC",
            "slot",
        ):
            self.assertIn(needle, summary)
        for needle in ("d.rpc_slots", "d.raw_rpc_rows", "d.rpc_rows", "hardware.rpc_rows", "seen"):
            self.assertIn(needle, derived)
        self.assertIn("operationsWorkerRows(data)", summary)
        self.assertIn("operationsDerivedRpcSlotCount(rows)", summary)

    def test_planned_and_actual_allocations_are_separated_and_never_copied(self):
        alloc_cell = self._function_body("workerAllocationCellHtml")
        planned = self._function_body("workerPlannedAllocation")
        actual = self._function_body("workerActualAllocation")
        verification = self._function_body("workerActualVerification")
        for needle in (
            "Planned not reported",
            "Planned '+planned.text",
            "'Actual unverified'",
            "verification.verified===true",
            "'Actual '+actual.text",
            "Actual unavailable",
            "esc(plannedText)",
            "esc(actualText)",
        ):
            self.assertIn(needle, alloc_cell)
        self.assertIn("workerPlannedAllocation(row,data)", alloc_cell)
        self.assertIn("workerActualAllocation(row,data)", alloc_cell)
        self.assertIn("workerActualVerification(row,data)", alloc_cell)
        for needle in ("planned_layers", "predicted_layers", "d.backends", "layer_parts", "normalizeAllocationParts(source,'planned')"):
            self.assertIn(needle, planned)
        for needle in ("actual_layers", "layer_actual_parts", "actual_allocation", "runtime_actual", "normalizeAllocationParts(source,'actual'"):
            self.assertIn(needle, actual)
        self.assertIn("planned_layers", planned)
        self.assertNotIn("planned_layers", actual)
        self.assertNotIn("predicted_layers", actual)
        self.assertNotIn("assigned_layers", actual)
        self.assertIn("normalizeAllocationParts", self._function_body("normalizeAllocationParts"))
        part_layers = self._function_body("allocationPartLayers")
        self.assertIn("if(mode==='actual')", part_layers)
        self.assertIn("hasActualField", part_layers)
        for needle in (
            "runtime_verified",
            "runtime_memory_observed",
            "placement_match",
            "unverified",
            "verified:false",
            "verified:true",
        ):
            self.assertIn(needle, verification)

    def test_excluded_phones_show_excluded_and_exact_category_never_zero_planned(self):
        category = self._function_body("workerMobileExclusionCategory")
        mobile = self._function_body("workerMobilePlacementInfo")
        status = self._function_body("workerRowStatusInfo")
        row = self._function_body("renderOperationsWorkerRowHtml")
        alloc_cell = self._function_body("workerAllocationCellHtml")
        for reason in (
            "mobile placement disabled",
            "unavailable telemetry",
            "stale telemetry",
            "min reserve",
            "memory limited",
            "not qualified",
        ):
            self.assertIn(reason, category)
        for needle in (
            "policyDisabled",
            "explicitExcluded",
            "unavailableTelemetry",
            "genuinelyPlanned",
            "excluded:excluded",
            "planned:genuinelyPlanned&&!excluded",
            "previewStatusInfo(candidate",
            "workerPlannedAllocation(row,data)",
        ):
            self.assertIn(needle, mobile)
        self.assertIn("stateLabel:'Excluded'", status)
        self.assertIn("mobileInfo.mobile&&mobileInfo.excluded", status)
        self.assertIn(">Excluded</span>", row)
        self.assertIn("esc(status.category)", row)
        excluded_branch = alloc_cell.index("if(mobile.mobile&&mobile.excluded)")
        planned_branch = alloc_cell.index("const planned=workerPlannedAllocation(row,data)")
        self.assertLess(excluded_branch, planned_branch)
        self.assertIn("No allocation · excluded", alloc_cell[excluded_branch:planned_branch])
        self.assertNotIn("0 L planned", self.html)

    def test_details_drawer_shows_rpc_slots_layer_ranges_aliases_allocatable_qualification_exclusion_telemetry_age_and_diagnostics(self):
        drawer = self.html[self.html.index('id="workerDetailsDrawer"') : self.html.index('id="authDialog"')]
        for element_id in ("workerDetailsDrawer", "workerDetailsTitle", "workerDetailsBody", "workerDetailsClose"):
            self.assertIn(f'id="{element_id}"', drawer)
        self.assertIn('id="workerDetailsBackdrop"', self.html)
        render = self._function_body("renderWorkerDetailsHtml")
        for needle in (
            "Endpoint aliases",
            "details.endpoint_aliases",
            "details.endpoints",
            "RPC slots &amp; layer ranges",
            "details.rpc_slots",
            "details.raw_rpc_rows",
            "details.rpc_rows",
            "Layer ranges",
            "layer_range",
            "Telemetry age",
            "details.telemetry_age_s",
            "Allocatable memory",
            "details.allocatable_mib",
            "Qualification gates",
            "details.qualification_gates",
            "Exclusion category",
            "details.exclusion_category",
            "Exclusion reason",
            "details.exclusion_reason",
            "Recent worker events",
            "details.recent_worker_events",
            "Raw GPU / CPU metrics",
            "Raw worker details",
            "esc(rawMetricsText)",
            "esc(rawDetailsText)",
            "esc(line)",
        ):
            self.assertIn(needle, render)
        details_data = self._function_body("workerDetailsData")
        self.assertIn("operationsWorkerRows(data||{})", details_data)
        self.assertIn("operationsSummaryWorkerList(data||{})", details_data)
        self.assertIn("identityKeys", details_data)
        for needle in (
            "workerDetailsState.lastFocus=document.activeElement",
            "body.innerHTML=renderWorkerDetailsHtml(lastState||{},key)",
            "drawer.setAttribute('aria-hidden','false')",
        ):
            self.assertIn(needle, self._function_body("openWorkerDetails"))
        self.assertIn("$('workerDetailsClose').onclick=()=>{closeWorkerDetails();};", self.html)
        keyboard = self.html[self.html.index("document.addEventListener('keydown',ev=>{\n  const drawer=$('workerDetailsDrawer');"):]
        self.assertIn("ev.key==='Escape'", keyboard)
        self.assertIn("closeWorkerDetails()", keyboard)

    def test_load_diagnostics_section_fields_honest_unavailable_classification_and_escaping(self):
        factory = self._view_html("view-factory", "view-bench")
        radio = self._view_html("view-radio", "view-diag")
        self.assertIn('id="loadDiagnosticsBox"', factory)
        self.assertNotIn('id="loadDiagnosticsBox"', radio)
        for element_id in (
            "loadDiagnosticsState",
            "loadDiagnosticsSummary",
            "loadDiagnosticsPhase",
            "loadDiagnosticsProgress",
            "loadDiagnosticsProgressSource",
            "loadDiagnosticsBytes",
            "loadDiagnosticsBuffers",
            "loadDiagnosticsLastProgress",
            "loadDiagnosticsProgressAge",
            "loadDiagnosticsMemoryPressure",
            "loadDiagnosticsFailedEndpoint",
            "loadDiagnosticsLastLog",
            "loadDiagnosticsRetryResult",
            "loadDiagnosticsFinalPlacement",
            "loadDiagnosticsClassification",
            "loadDiagnosticsEndpoints",
            "loadDiagnosticsCoordinator",
            "loadDiagnosticsLogs",
            "loadDiagnosticsMeta",
            "loadDiagnosticsRaw",
        ):
            self.assertIn(f'id="{element_id}"', factory)
        for label in (
            "LOAD DIAGNOSTICS",
            "CURRENT PHASE",
            "PROGRESS SOURCE",
            "BYTES COMPLETED",
            "BUFFERS COMPLETED",
            "LAST PROGRESS",
            "MEMORY PRESSURE",
            "FAILED ENDPOINT",
            "RETRY RESULT",
            "FINAL PLACEMENT",
            "PER-ENDPOINT DIAGNOSTICS",
            "COORDINATOR PROCESS",
            "RECENT LOAD LOG EVENTS",
        ):
            self.assertIn(label, factory)

        source = self._function_body("loadDiagnosticsSource")
        for needle in (
            "data.load_progress",
            "job.load_progress",
            "job.load_diagnostics",
            "llama.load_diagnostics",
            "llama.load_progress",
            "load_diagnostics",
            "lifecycle",
        ):
            self.assertIn(needle, source)
        info = self._function_body("loadDiagnosticsInfo")
        raw_classification = self._function_body("loadDiagnosticsClassification")
        for needle in (
            "raw.active",
            "raw.phase",
            "raw.stage",
            "raw.progress_pct",
            "raw.progress_source",
            "raw.bytes_completed",
            "raw.bytes_total",
            "raw.buffers_completed",
            "raw.buffers_total",
            "raw.last_progress_at",
            "raw.last_progress_age_s",
            "raw.last_log_event",
            "raw.recent_logs",
            "raw.endpoints",
            "e.connection_state",
            "e.send_queue_bytes",
            "e.recv_queue_bytes",
            "e.send_queue_stuck",
            "e.worker_rss_mib",
            "e.memory_pressure",
            "e.reachable",
            "raw.coordinator",
            "coord.pid",
            "coord.alive",
            "coord.state",
            "coord.rss_mib",
            "coord.hwm_mib",
            "coord.read_bytes",
            "coord.write_bytes",
            "coord.last_health",
            "coord.health_status_code",
            "raw.failed_endpoint",
            "raw.retry_result",
            "raw.final_placement",
            "src.structured",
        ):
            self.assertIn(needle, info)
        for needle in (
            "r.classification",
            "nested.category",
            "nested.label",
            "nested.reason",
            "nested.stalled_endpoint",
            "nested.evidence",
        ):
            self.assertIn(needle, raw_classification)
        classification = self._function_body("loadClassificationDisplay")
        for needle in (
            "stalled_rpc_endpoint",
            "Stalled RPC endpoint",
            "Active slow transfer",
            "memory_pressure",
            "Memory pressure",
            "disk_io_bottleneck",
            "Disk I/O bottleneck",
            "stale_dashboard_progress",
            "Stale dashboard progress",
            "coordinator_failure",
            "Coordinator failure",
            "stalledEndpoint",
        ):
            self.assertIn(needle, classification)
        render = self._function_body("renderLoadDiagnostics")
        for needle in (
            "loadDiagnosticsPhase",
            "loadDiagnosticsProgress",
            "loadDiagnosticsProgressSource",
            "loadDiagnosticsBytes",
            "loadDiagnosticsBuffers",
            "loadDiagnosticsLastProgress",
            "loadDiagnosticsProgressAge",
            "loadDiagnosticsMemoryPressure",
            "loadDiagnosticsFailedEndpoint",
            "loadDiagnosticsLastLog",
            "loadDiagnosticsRetryResult",
            "loadDiagnosticsFinalPlacement",
            "loadDiagnosticsClassification",
            "loadDiagnosticsEndpoints",
            "loadDiagnosticsCoordinator",
            "loadDiagnosticsLogs",
            "loadDiagnosticsMeta",
            "loadDiagnosticsRaw",
            "Not observed",
            "Unavailable",
            "Connection state",
            "Send queue bytes",
            "Recv queue bytes",
            "Send queue stuck",
            "Worker RSS",
            "Memory pressure",
            "Reachable",
            "Last progress",
            "Process state",
            "Alive",
            "Health status code",
            "Read bytes",
            "Write bytes",
            "Last health",
            "loadClassificationDisplay",
            "esc(",
        ):
            self.assertIn(needle, render)
        bytes_text = self._function_body("loadDiagnosticsBytesProgressText")
        buffers_text = self._function_body("loadDiagnosticsBuffersProgressText")
        self.assertIn("Not observed", bytes_text)
        self.assertIn("Not observed", buffers_text)
        active = self._function_body("renderActiveModel")
        for needle in ("activeModelLoadBadge", "loadDiagnosticsInfo", "Active load · ", "Stalled load · ", "loadClassificationDisplay"):
            self.assertIn(needle, active)
        refresh = self._function_body("refresh")
        self.assertIn("renderLoadDiagnostics(data);", refresh)
        self.assertIn("renderLoadDiagnostics({});", refresh)

    def test_failed_35b_history_rows_and_expanded_detail_show_required_fields_on_demand(self):
        factory = self._view_html("view-factory", "view-bench")
        for element_id in (
            "deploymentHistoryPanel",
            "deploymentHistory",
            "deploymentHistoryCount",
            "deploymentHistoryTable",
            "deploymentHistoryScroller",
            "historyLoadMore",
            "historyFilterModel",
            "historyFilterStatus",
            "historyDateFrom",
            "historyDateTo",
            "historyApplyFilters",
            "historyResetFilters",
            "historyExport",
            "historyClear",
        ):
            self.assertIn(f'id="{element_id}"', factory)
        failure_info = self._function_body("historyFailureInfo")
        for needle in (
            "failed_phase",
            "failed_stage",
            "elapsed_s",
            "elapsed_seconds",
            "duration_s",
            "duration",
            "last_progress",
            "last_progress_at",
            "failed_endpoint",
            "stalled_endpoint",
            "failure_category",
            "failure_kind",
            "retry_result",
            "retry_outcome",
            "recovery_result",
            "final_placement",
            "placement_result",
            "extra",
            "stall_diagnostics",
            "load_diagnostics",
            "endpoint_evidence",
            "retry_attempts",
            "attempts",
            "classification",
            "failed:failed",
        ):
            self.assertIn(needle, failure_info)
        for fn_name in ("historyDisplayValue", "historyElapsedText", "historyLastProgressText"):
            self.assertIn("Unavailable", self._function_body(fn_name))
        summary = self._function_body("historyFailureSummary")
        for label in (
            "Failed phase",
            "Elapsed time",
            "Last progress",
            "Failed endpoint",
            "Failure category",
            "Retry result",
            "Final placement",
        ):
            self.assertIn(label, summary)
        detail = self._function_body("renderDeploymentHistoryDetailRow")
        for needle in (
            "historyFailureInfo(rec,detail,directFailure)",
            "directFailure",
            "failed_phase:rec.failed_phase",
            "elapsed_s:rec.elapsed_s",
            "duration:rec.duration",
            "last_progress:rec.last_progress",
            "failed_endpoint:rec.failed_endpoint",
            "failure_category:rec.failure_category",
            "retry_result:rec.retry_result",
            "final_placement:rec.final_placement",
            "row('Failed phase',failure.failed_phase)",
            "row('Elapsed time',failure.elapsed)",
            "row('Last progress',failure.last_progress)",
            "row('Failed endpoint',failure.failed_endpoint)",
            "row('Failure category',failure.failure_category)",
            "row('Retry result',failure.retry_result)",
            "row('Final placement',failure.final_placement)",
            "historyFailureDiagnosticsHtml(failure)",
            "row('Error',rec.error)",
            "FULL LOGS",
            "Raw deployment record",
        ):
            self.assertIn(needle, detail)
        diagnostics = self._function_body("historyFailureDiagnosticsHtml")
        for needle in (
            "STALL DIAGNOSTICS",
            "LOAD DIAGNOSTICS",
            "ENDPOINT EVIDENCE",
            "RETRY ATTEMPTS",
            "Not reported.",
            "esc(label)",
            "esc(text)",
            "historyJsonText",
        ):
            self.assertIn(needle, diagnostics)
        render_history = self._function_body("renderDeploymentHistory")
        for needle in (
            "historyFailureInfo(rec,cachedDetail,directFailure)",
            "rec.failed_phase",
            "rec.elapsed_s",
            "rec.duration",
            "rec.last_progress",
            "rec.failed_endpoint",
            "rec.failure_category",
            "rec.retry_result",
            "rec.final_placement",
            "'Failed phase '",
            "'Elapsed time '",
            "'Last progress '",
            "'Failed endpoint '",
            "'Failure category '",
            "'Retry result '",
            "'Final placement '",
            "history-row-failure-line",
            "data-history-failure=",
            "esc(failureSummary)",
            "rec.message_summary",
            "rec.error_summary",
            "listOverride.slice(0,25)",
            "data.deployment_history",
            "sortHistoryNewestFirst",
            "renderDeploymentHistoryDetailRow(rec,key)",
            "verificationText(rec.placement_verification)",
        ):
            self.assertIn(needle, render_history)
        css_start = self.html.index("/* —— Dashboard redesign:")
        css = self.html[css_start : self.html.index("</style></head><body>", css_start)]
        for needle in (
            ".deployment-history-panel .history-scroll{height:400px;min-height:360px;max-height:440px;overflow-y:auto",
            ".deployment-history-panel .history-table thead th{position:sticky;top:0",
            ".deployment-history-panel .history-table tr.history-row td{height:44px;max-height:52px",
            ".history-row-failure-line{",
        ):
            self.assertIn(needle, css)
        for handler in ("historyClear", "historyExport", "historyLoadMore", "historyApplyFilters", "historyResetFilters"):
            self.assertIn(f"$('{handler}').onclick=", self.html)
        self.assertIn("$('deploymentHistoryScroller').addEventListener('scroll'", self.html)
        self.assertIn("$('deploymentHistory').addEventListener('click'", self.html)


if __name__ == "__main__":
    unittest.main()
