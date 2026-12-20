import re
import unittest
from pathlib import Path


class UiP0DashboardContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = (Path(__file__).resolve().parent / "index.html").read_text(
            encoding="utf-8"
        )

    def _function_body(self, name):
        start = self.html.index(f"function {name}(")
        paren = self.html.index("(", start)
        paren_depth = 0
        cursor = paren
        while cursor < len(self.html):
            if self.html[cursor] == "(":
                paren_depth += 1
            elif self.html[cursor] == ")":
                paren_depth -= 1
                if paren_depth == 0:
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

    def test_backend_release_fetches_endpoint_validates_schema_stale_and_identity_and_gates_deploy(self):
        fetch_info = self._function_body("fetchBackendInfo")
        validate = self._function_body("validateBackendRelease")
        refresh_release = self._function_body("refreshBackendRelease")
        render_release = self._function_body("renderBackendRelease")
        ready = self._function_body("backendReleaseReady")
        preview_ready = self._function_body("previewDeployReady")
        sync = self._function_body("syncFactoryButtons")
        refresh = self._function_body("refresh")
        deploy = self._handler_body("$('deploy').onclick=")

        self.assertIn("fetch('/api/backend_info'", fetch_info)
        self.assertIn("credentials:'same-origin'", fetch_info)
        self.assertIn("res.status===404", fetch_info)
        self.assertIn("res.status===401||res.status===403", fetch_info)
        self.assertIn("fetchBackendInfo()", refresh_release)
        self.assertIn("validateBackendRelease(info,stateInfo)", refresh_release)
        self.assertIn("stateData&&stateData.backend_info", refresh_release)
        self.assertIn("await refreshBackendRelease(data);", refresh)

        for needle in (
            "api_schema_version",
            "schema_version",
            "Number(schema)!==2",
            "Number(apiSchema)!==Number(schemaVersion)",
            "info.source_stale===true",
            "BACKEND_IDENTITY_FIELDS",
            "stateInfo.api_schema_version",
            "endpointValue&&stateValue&&backendNormalizeIdentity(endpointValue)!==backendNormalizeIdentity(stateValue)",
        ):
            self.assertIn(needle, validate)
        for field in (
            "git_commit",
            "git_revision",
            "release_version",
            "build_timestamp",
            "source_build_timestamp",
        ):
            self.assertIn(field, self.html)

        self.assertIn("BACKEND RELEASE FAILED", render_release)
        self.assertIn("BACKEND RELEASE VERIFIED", render_release)
        for field_label in ("Release", "Commit", "Build", "Started", "Transport"):
            self.assertIn(field_label, render_release)
        self.assertIn("dataset.releaseState='failed'", render_release)
        self.assertIn("dataset.releaseState='ok'", render_release)

        self.assertIn("backendReleaseState.status==='ok'", ready)
        self.assertIn("if(!backendReleaseReady()) return false;", preview_ready)
        self.assertIn("$('deploy').disabled=busy||!deployReady", sync)
        self.assertIn("!backendReleaseReady()", sync)
        self.assertIn("if(!backendReleaseReady()){", deploy)
        self.assertIn("Deployment blocked: BACKEND RELEASE FAILED.", deploy)

        # Every render branch escapes untrusted server/message data.
        self.assertIn("esc(detail)", render_release)
        self.assertIn("esc(releaseVersion)", render_release)
        self.assertIn("esc(commit)", render_release)
        self.assertIn("esc(build)", render_release)

    def test_worker_cards_show_fresh_mdns_protocol_priority_runtime_memory_qualification_and_transport(self):
        candidate = self._function_body("protocolCandidate")
        freshness = self._function_body("protocolFreshnessFlag")
        protocol_info = self._function_body("machineProtocolInfo")
        mismatch = self._function_body("rpcMismatchReason")
        memory = self._function_body("machineMemoryInfo")
        alloc_mib = self._function_body("explicitAllocatableMib")
        runtime = self._function_body("machineRuntimeLabel")
        qualification = self._function_body("machineQualificationInfo")
        telemetry = self._function_body("workerTelemetryHtml")
        render = self._function_body("renderMachines")

        for needle in (
            "protocol_source",
            "protocol_status",
            "protocolFreshnessFlag",
            "source.rpc_protocol",
            "source.expected_protocol",
            "source.protocol_error",
            "observed_at",
            "freshness",
            "priority",
        ):
            self.assertIn(needle, candidate)
        self.assertIn("freshness", freshness)
        self.assertIn("stale", freshness)
        self.assertIn("add(mdns,'mdns',mdns,35)", protocol_info)
        self.assertIn("add(mdns.txt,'mdns',mdns,25)", protocol_info)
        self.assertIn("if(bonus&&candidate.stale!==true) candidate.priority+=bonus", protocol_info)
        self.assertIn("candidate.priority>best.priority", protocol_info)
        self.assertIn("best.mismatch===true&&candidate.compatible===true", protocol_info)
        self.assertIn("${d} detected · RPC ${r} required", mismatch)
        self.assertIn("RPC 7 detected · RPC 12 required", mismatch)
        self.assertIn("statusLabel='MISMATCH'", protocol_info)
        self.assertIn("statusLabel='COMPATIBLE'", protocol_info)

        self.assertIn("allocatable_mib", alloc_mib)
        self.assertIn("allocatable_mib_source", alloc_mib)
        for needle in (
            "memory_source",
            "observed_at",
            "last_seen",
            "ram_free",
            "ram_total",
            "Not measured",
            "STALE",
            "freshness unknown",
        ):
            self.assertIn(needle, memory)
        self.assertIn("runtime_version", runtime)
        self.assertIn("engine_version", runtime)
        self.assertIn("Unknown", runtime)

        for needle in (
            "qualification_gates",
            "exclusion_reason",
            "exclusion_code",
            "lifecycle_stage",
            "passed",
            "Not reported",
        ):
            self.assertIn(needle, qualification)

        for label in (
            "RPC",
            "Runtime",
            "Raw RAM",
            "Allocatable",
            "Memory source",
            "Transport",
            "Qualification",
            "Gates",
            "Exclusion",
        ):
            self.assertIn(f"label:'{label}'", telemetry)
        self.assertIn("esc(row.label)", telemetry)
        self.assertIn("esc(row.value)", telemetry)
        self.assertIn("workerTelemetryHtml(m,data,role)", render)
        self.assertIn("hardwareBreakdownHtml(m,data,role,hwEntries)", render)
        self.assertIn("LAN: ${lanState}", render)
        self.assertIn("TAILSCALE: ${tailscaleState}", render)

    def test_placement_preview_lists_all_devices_separates_predicted_actual_and_reports_policy(self):
        collect = self._function_body("previewCollectDevices")
        actual = self._function_body("runtimeActualDevices")
        actual_row = self._function_body("previewActualRow")
        percent = self._function_body("previewPercentText")
        status = self._function_body("previewStatusInfo")
        row = self._function_body("previewDeviceRow")
        summary = self._function_body("previewSplitSummaryText")
        policy = self._function_body("previewMobilePolicyInfo")
        render = self._function_body("renderModelFactory")

        for key in (
            "preview.available_devices",
            "preview.all_devices",
            "preview.devices_all",
            "preview.candidates",
            "preview.unselected",
            "preview.excluded",
            "preview.excluded_devices",
            "plan.devices",
            "plan.excluded",
            "data&&data.excluded_devices",
        ):
            self.assertIn(key, collect)

        self.assertIn("llama.actual_allocation", actual)
        self.assertIn("llama.placement_match===false", actual)
        self.assertIn("verification==='runtime_mismatch'", actual)
        self.assertIn("observed===false", actual)
        self.assertIn("rowKeys.some(key=>keys.includes(key))", actual_row)
        self.assertIn("actualRow.actual_layers", row)
        self.assertIn("shareValue*100", percent)
        self.assertIn("(layerValue/total)*100", percent)
        self.assertIn("Not measured", percent)

        for label in ("not compatible", "not selected", "memory limited", "not qualified", "excluded"):
            self.assertIn(f"label='{label}'", status)
        self.assertIn("rpcMismatchReason(detected,requiredRaw||DEFAULT_RPC_REQUIRED_PROTOCOL(),reason)", status)
        self.assertIn("protocolMismatch", status)
        self.assertIn("mobile_rpc_disabled", status)
        self.assertIn("RPC qualification required", row)
        self.assertIn("Not measured (unverified)", row)
        self.assertIn("previewPercentText(predictedLayers,predictedShare,nLayers)", row)
        self.assertIn("previewStatusInfo(d,excluded,mobile)", row)
        for needle in (
            "esc(label)",
            "esc(predictedCell)",
            "esc(actualCell)",
            "esc(range)",
            "esc(weight)",
            "esc(remainingText)",
            "esc(statusInfo.label)",
            "esc(statusInfo.reason)",
        ):
            self.assertIn(needle, row)

        self.assertIn("Predicted split:", summary)
        self.assertIn("Actual split:", summary)
        self.assertIn("Not measured", summary)
        for key in (
            "preview.mobile_policy",
            "preview.mobile_rpc_policy",
            "mobile_worker_overhead_mib",
            "worker_overhead_mib",
            "overhead_source",
            "disabled_reason",
        ):
            self.assertIn(key, policy)

        self.assertIn("previewCollectDevices(preview,plan,data)", render)
        self.assertIn("runtimeActualDevices(data)", render)
        self.assertIn("previewSplitSummaryText(previewEntries,actualInfo,placementNLayers)", render)
        self.assertIn("previewMobilePolicyInfo(data,preview,plan)", render)
        self.assertIn("placementSplitSummary", render)
        self.assertIn("placementMobilePolicy", render)
        self.assertIn('colspan="9"', render)
        self.assertIn("legacyPlan", render)
        self.assertIn("previewDeviceRow(entry.device,entry.excluded,index,rowCtx)", render)

        for element_id in (
            "placementSplitSummary",
            "placementMobilePolicy",
        ):
            self.assertIn(f'id="{element_id}"', self.html)
        self.assertIn("PREDICTED SPLIT", self.html)
        self.assertIn("ACTUAL SPLIT", self.html)
        self.assertIn("MODEL %", self.html)
        self.assertIn("STATUS / REASON", self.html)

    def test_load_lifecycle_progress_logs_and_failure_classification(self):
        strip = self._function_body("stripNormalLoadTensorLines")
        classify_text = self._function_body("classifyLoadFailureText")
        classify = self._function_body("classifyLoadFailure")
        logs = self._function_body("runtimeLogLines")
        infer = self._function_body("inferLifecycleState")
        render = self._function_body("renderLifecycle")
        elapsed = self._function_body("lifecycleElapsedSeconds")

        self.assertIn("load_tensors", strip)
        self.assertIn("stripNormalLoadTensorLines(text)", classify_text)
        self.assertIn("return 'timeout'", classify_text)
        self.assertIn("return 'memory_allocation'", classify_text)
        self.assertIn("return 'rpc_disconnect'", classify_text)
        self.assertIn("return 'generic'", classify_text)
        self.assertNotIn("'placement_failure'", classify_text)

        for label in (
            "LOAD TIMEOUT",
            "MEMORY / ALLOCATION FAILURE",
            "RPC DISCONNECT / WORKER CONNECTION",
            "LOAD FAILURE",
        ):
            self.assertIn(label, self.html)
        self.assertIn("failure.category", classify)
        self.assertIn("failure.code", classify)
        self.assertIn("details.timed_out", classify)
        self.assertIn("classifyLoadFailureText(joined)", classify)
        self.assertIn("LOAD_FAILURE_LABELS", classify)

        self.assertIn("allocation_log", logs)
        self.assertIn("log_tail", logs)
        self.assertIn("llama.allocation_log", logs)
        self.assertIn("llama.log_tail", logs)
        self.assertIn("job.allocation_log", logs)
        self.assertIn("lifecycle.allocation_log", logs)

        self.assertIn("classifyLoadFailure(data,{stage,error,cancelled})", infer)
        self.assertIn("runtimeLogLines(data)", infer)
        self.assertIn("lifecycle.progress_pct", infer)
        self.assertIn("job.progress_unit==='ratio'", infer)
        self.assertIn("progressText:pct!=null", infer)
        self.assertIn("$('lifecycleProgress')", render)
        self.assertIn("$('lifecycleFailure')", render)
        self.assertIn("$('lifecycleLogs')", render)
        self.assertIn("esc(line)", render)
        self.assertIn("failureLabel", render)
        # Elapsed timer must still freeze for terminal states.
        self.assertIn("if(terminal===true) return null;", elapsed)
        for element_id in (
            "lifecycleProgress",
            "lifecycleFailure",
            "lifecycleLogs",
        ):
            factory = self.html[
                self.html.index('id="view-factory"') : self.html.index('id="view-bench"')
            ]
            self.assertIn(f'id="{element_id}"', factory)

    def test_benchmark_history_missing_values_and_certification_evidence(self):
        metric = self._function_body("benchmarkMetricCell")
        evidence = self._function_body("benchmarkEvidence")
        history = self._function_body("renderBenchmarkHistory")
        status = self._function_body("renderBenchmarkRun")
        fill = self._function_body("fillBenchDl")
        poll = self._function_body("pollBenchmarkStatus")

        self.assertIn('<span class="pending">Not measured</span>', metric)
        self.assertNotIn("Unknown", metric)
        self.assertIn("Not measured", fill)
        self.assertIn("benchmarkEvidence(run)", history)
        self.assertIn("measured.map(item=>", history)
        self.assertIn("0 measured · ${unmeasured} load-only", history)
        self.assertIn("evidence.rankingEligible?'Eligible':'Not eligible'", history)
        self.assertIn("benchmarkMetricCell(run.ttft_ms)", history)
        self.assertIn("benchmarkMetricCell(run.prefill_tok_s)", history)
        self.assertIn("benchmarkMetricCell(run.decode_tok_s)", history)
        self.assertIn("benchmarkMetricCell(run.e2e_s)", history)
        self.assertIn('colspan="8"', history)
        self.assertIn("esc(evidence.label)", history)
        self.assertIn("esc(evidence.detail)", history)
        for header in ("<th>Evidence</th>", "<th>Ranking</th>"):
            self.assertIn(header, self.html)

        for needle in (
            "placement_verification",
            "verification==='runtime_verified'",
            "benchmark_level",
            "diagnosticFlag",
            "certifiedFlag",
            "ranking_eligible",
            "profile_eligible",
            "levelRaw==='diagnostic'",
            "levelRaw==='certified'",
            "Certification claimed without runtime_verified placement evidence.",
            "label='DIAGNOSTIC'",
            "label='UNCERTIFIED'",
            "label='CERTIFIED'",
            "rankingEligible",
        ):
            self.assertIn(needle, evidence)
        self.assertIn("CERTIFIED", evidence)
        self.assertIn("DIAGNOSTIC", evidence)
        self.assertIn("UNCERTIFIED", evidence)

        self.assertIn("benchmarkEvidence(st)", status)
        self.assertIn("certifiedDone", status)
        self.assertIn("not certified", status)
        self.assertNotIn("done?' good':''", status)
        self.assertIn("evidence.code==='certified'", poll)
        self.assertIn("not certified", poll)

    def test_radio_room_is_top_level_full_screen_view_not_operations_section(self):
        html = self.html
        operations = html.index('id="view-operations"')
        factory = html.index('id="view-factory"')
        bench = html.index('id="view-bench"')
        radio = html.index('id="view-radio"')
        diag = html.index('id="view-diag"')
        self.assertLess(operations, factory)
        self.assertLess(factory, bench)
        self.assertLess(bench, radio)
        self.assertLess(radio, diag)
        self.assertIn('<button type="button" data-view="radio"', html)
        self.assertIn('data-view-panel="radio"', html)
        radio_html = html[radio:diag]
        self.assertIn('id="radioRoom"', radio_html)
        self.assertIn("body.radio-mode .view:not(#view-radio){display:none!important}", html)
        self.assertIn(".view#view-radio{width:100%;max-width:none}", html)
        self.assertIn(".view#view-radio.active{display:flex;flex-direction:column;flex:1;min-height:0}", html)
        set_view = self._function_body("setView")
        self.assertIn("document.body.classList.toggle('radio-mode', name==='radio');", set_view)
        self.assertIn("el.setAttribute('aria-hidden','true')", set_view)
        self.assertIn("renderRadio(lastState||{});", set_view)

    def test_escape_and_no_external_dependencies(self):
        telemetry = self._function_body("workerTelemetryHtml")
        row = self._function_body("previewDeviceRow")
        history = self._function_body("renderBenchmarkHistory")
        release = self._function_body("renderBackendRelease")
        lifecycle = self._function_body("renderLifecycle")
        for body in (telemetry, row, history, release, lifecycle):
            self.assertIn("esc(", body)
        self.assertNotIn("<script src=", self.html)
        self.assertIsNone(re.search(r"https?://", self.html))
        self.assertIsNone(re.search(r"<link[^>]+href=", self.html))


if __name__ == "__main__":
    unittest.main()
