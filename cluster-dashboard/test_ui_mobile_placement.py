import unittest
from pathlib import Path


class UiMobilePlacementContractTests(unittest.TestCase):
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

    def _factory_html(self):
        start = self.html.index('id="view-factory"')
        end = self.html.index('id="view-bench"')
        return self.html[start:end]

    def _radio_html(self):
        start = self.html.index('id="view-radio"')
        end = self.html.index('id="view-diag"')
        return self.html[start:end]

    def test_mobile_placement_panel_controls_are_visible_in_factory_not_radio(self):
        factory = self._factory_html()
        radio = self._radio_html()
        for element_id in (
            "mobilePlacementPanel",
            "mobilePolicyControls",
            "mobileAllow",
            "mobileMinReserve",
            "mobileMaxShare",
            "mobileCanarySize",
            "mobileCanaryUnit",
            "mobileFallback",
            "mobilePolicySave",
            "mobilePolicyFeedback",
            "mobilePolicyStatus",
            "mobilePolicyLegacy",
            "mobileAllocationSummary",
            "mobilePlacementCards",
            "mobileCanaryStatus",
            "mobileFallbackStatus",
            "mobileRuntimeMonitor",
        ):
            self.assertIn(f'id="{element_id}"', factory)
            self.assertNotIn(f'id="{element_id}"', radio)
        for label in (
            "MOBILE PLACEMENT",
            "Allow mobile placement",
            "Mobile minimum reserve (MiB)",
            "Maximum mobile share (%)",
            "Canary size",
            "Canary unit",
            "Automatic fallback",
            "LAYER ALLOCATION",
            "MOBILE CANARY",
            "FALLBACK / RE-PLAN",
            "RUNTIME MONITOR",
        ):
            self.assertIn(label, factory)
        self.assertNotIn("ALLOCATED LAYERS", self.html.upper())
        self.assertNotIn("<script src=", self.html.lower())
        self.assertNotIn("cdn.jsdelivr", self.html.lower())
        self.assertNotIn("cdnjs", self.html.lower())
        # Initial controls stay disabled until an authorized policy load succeeds.
        for element_id in (
            "mobileAllow",
            "mobileMinReserve",
            "mobileMaxShare",
            "mobileCanarySize",
            "mobileCanaryUnit",
            "mobileFallback",
            "mobilePolicySave",
        ):
            start = factory.index(f'id="{element_id}"')
            tag_end = factory.index(">", start)
            tag = factory[start:tag_end]
            self.assertIn("disabled", tag, element_id)
        self.assertIn('id="mobileMinReserve" type="number" min="0" max="65536"', factory)
        self.assertIn('id="mobileMaxShare" type="number" min="0" max="100"', factory)
        self.assertIn('<option value="">Not reported</option>', factory)

    def test_policy_get_post_validation_auth_viewer_and_legacy_fallback_contract(self):
        refresh_policy = self._function_body("refreshMobilePolicy")
        save_policy = self._function_body("saveMobilePolicy")
        validate = self._function_body("mobileValidatePolicyControls")
        validate_num = self._function_body("mobileValidateControlNumber")
        from_objects = self._function_body("mobilePolicyFromObjects")
        fallback = self._function_body("mobilePolicyFallbackFromState")
        apply_controls = self._function_body("mobileApplyPolicyToControls")
        can_edit = self._function_body("mobilePolicyCanEdit")
        update_state = self._function_body("updateMobilePolicyControlState")
        feedback = self._function_body("renderMobilePolicyFeedback")
        status = self._function_body("renderMobilePolicyStatus")
        mount = self._function_body("renderMobilePlacement")

        self.assertIn("fetch('/api/mobile/policy',{credentials:'same-origin',cache:'no-store'})", refresh_policy)
        self.assertIn("res.status===404||res.status===405||res.status===501", refresh_policy)
        self.assertIn("mobilePolicyFallbackFromState(data||{})", refresh_policy)
        self.assertIn("res.status===401||res.status===403", refresh_policy)
        self.assertIn("mobilePolicyFromObjects(mobilePolicyObjectList(payload))", refresh_policy)
        self.assertIn("Administrator authorization required", refresh_policy)
        self.assertIn("applyFallback(", refresh_policy)
        self.assertIn("mobileApplyPolicyToControls", refresh_policy)

        self.assertIn("fetch('/api/mobile/policy',{", save_policy)
        self.assertIn("method:'POST'", save_policy)
        self.assertIn("credentials:'same-origin'", save_policy)
        self.assertIn("'Content-Type':'application/json'", save_policy)
        self.assertIn("body:JSON.stringify(validation.body)", save_policy)
        self.assertIn("mobileValidatePolicyControls()", save_policy)
        self.assertIn("res.status===401||res.status===403", save_policy)
        self.assertIn("Administrator sign-in required to save mobile placement policy", save_policy)
        self.assertIn("res.status===404||res.status===405||res.status===501", save_policy)
        self.assertIn("no policy was changed", save_policy)
        self.assertIn("Mobile placement policy saved.", save_policy)
        self.assertIn("Unable to save mobile placement policy:", save_policy)
        self.assertIn("schedulePreview(0)", save_policy)

        for needle in (
            "allow_mobile_placement",
            "mobile_min_reserve_mib",
            "mobile_max_share_pct",
            "automatic_fallback",
            "canary_unit",
            "canary_size",
            "canary_layers",
            "canary_tokens",
            "mobileValidateControlNumber('mobileMinReserve'",
            "mobileValidateControlNumber('mobileMaxShare'",
            "mobileValidateControlNumber('mobileCanarySize'",
            "MOBILE_MIN_RESERVE_MAX_MIB",
            "MOBILE_MAX_SHARE_MAX_PCT",
            "MOBILE_CANARY_MAX_LAYERS",
            "MOBILE_CANARY_MAX_TOKENS",
            "unit!=='layers'&&unit!=='tokens'",
        ):
            self.assertIn(needle, validate)
        for needle in ("Number.isFinite(value)", "if(value<0)", "options.integer&&Math.floor(value)!==value", "options.max"):
            self.assertIn(needle, validate_num)

        for alias in (
            "allow_mobile_placement",
            "mobile_placement_allowed",
            "mobile_placement_enabled",
            "mobile_rpc_enabled",
            "mobile_min_reserve_mib",
            "min_reserve_mib",
            "mobile_max_share_pct",
            "max_mobile_share_pct",
            "mobile_max_share_fraction",
            "automatic_fallback",
            "fallback_enabled",
            "canary_layers",
            "canary_tokens",
            "canary_unit",
            "disabled_reason",
        ):
            self.assertIn(alias, from_objects)
        self.assertIn("maxShareRaw<=1?maxShareRaw*100:maxShareRaw", from_objects)
        self.assertIn("mobilePolicyFallbackFromState(data||{})", refresh_policy)
        self.assertIn("mobilePolicyObjectList(payload)", fallback)
        self.assertIn("previewMobilePolicyInfo(data||{},preview,preview&&preview.plan)", fallback)
        self.assertIn("state_fallback", refresh_policy)
        self.assertIn("legacy policy reported read-only", refresh_policy)
        self.assertIn("policy fields are not reported", refresh_policy)

        self.assertIn("return !!(authState&&authState.admin===true);", can_edit)
        self.assertIn("const locked=!edit||mobilePolicyState.saving||mobilePolicyState.loading||!mobilePolicyState.available;", update_state)
        self.assertIn("if(el) el.disabled=locked;", update_state)
        self.assertIn("['mobileAllow','mobileMinReserve','mobileMaxShare','mobileCanarySize','mobileCanaryUnit','mobileFallback','mobilePolicySave']", update_state)
        self.assertIn("Viewer / read-only access", feedback)
        self.assertIn("box.textContent=text", feedback)
        self.assertIn("box.className='notice'+(kind?' '+kind:'')", feedback)
        self.assertIn("textContent", feedback)
        self.assertNotIn("box.innerHTML", feedback)
        self.assertIn("allow.checked=p.allow===true;", apply_controls)
        self.assertIn("fallback.checked=p.fallback===true;", apply_controls)
        self.assertIn("el.value=value===null||value===undefined?'':String(value);", apply_controls)
        self.assertIn("if(mobilePolicyState.dirty&&!force) return;", apply_controls)
        self.assertIn("Legacy mobile policy reported: '+reason", status)
        self.assertIn("per-device dynamic placement reported", status)
        self.assertIn("renderMobilePolicyStatus(data,preview,plan)", mount)
        self.assertIn("updateMobilePolicyControlState()", mount)
        self.assertIn("renderMobilePolicyFeedback()", mount)
        self.assertIn("if(res.status===401||res.status===403)", self._function_body("refresh"))

    def test_controls_mark_dirty_and_save_binding_and_refresh_integration(self):
        html = self.html
        for element_id in ("mobileAllow", "mobileMinReserve", "mobileMaxShare", "mobileCanarySize", "mobileCanaryUnit", "mobileFallback"):
            self.assertIn(f"'{element_id}'", html)
        self.assertIn("const markDirty=()=>{mobilePolicyState.dirty=true;updateMobilePolicyControlState();renderMobilePolicyFeedback();};", html)
        self.assertIn("el.addEventListener('input',markDirty);", html)
        self.assertIn("el.addEventListener('change',markDirty);", html)
        self.assertIn("if($('mobilePolicySave')) $('mobilePolicySave').onclick=()=>{saveMobilePolicy();};", html)
        refresh = self._function_body("refresh")
        render = self._function_body("renderModelFactory")
        auth = self._function_body("setAuthState")
        self.assertIn("await refreshMobilePolicy(data);", refresh)
        self.assertIn("renderMobilePlacement({});", refresh)
        self.assertIn("renderMobilePlacement(data);", render)
        self.assertIn("updateMobilePolicyControlState();", auth)
        self.assertIn("renderMobilePolicyFeedback();", auth)

    def test_memory_contract_fields_telemetry_age_quality_and_no_fabrication(self):
        card = self._function_body("mobileDeviceCardHtml")
        telemetry = self._function_body("mobileTelemetryInfo")
        profile = self._function_body("mobileOverheadProfile")
        overhead = self._function_body("mobileMemoryMib")
        actual = self._function_body("mobileActualInfo")
        gates = self._function_body("mobileNormalizeGates")
        stage = self._function_body("mobilePlacementStage")
        timestamp = self._function_body("mobileTimestampMs")
        age = self._function_body("mobileAgeText")

        self.assertIn("actual_layers", self._function_body("mobileActualInfo"))
        for needle in (
            "physical_total_mib",
            "system_available_mib",
            "allocatable_mib",
            "worker_rss_mib",
            "worker_native_mib",
            "worker_cache_mib",
            "kv_reserve_mib",
            "compute_buffers_mib",
            "rpc_overhead_mib",
            "safety_reserve_mib",
            "mobile_min_reserve_mib",
            "usable_budget_mib",
            "headroom_mib",
            "predicted_layers",
            "planned_layers",
            "assigned_layers",
            "exclusion_code",
            "exclusion_reason",
            "telemetry",
            "mobilePlacementStage",
            "mobileNormalizeGates",
            "mobileOverheadProfile",
            "mobileActualInfo",
            "mobileDeviceCardHtml",
        ):
            self.assertIn(needle, card + self._function_body("mobileIsMobileDevice"))
        for label in (
            "Physical memory",
            "System available",
            "Allocatable memory",
            "Usable layer budget",
            "Headroom",
            "Planned / assigned layers",
            "Actual layers (observed)",
            "Telemetry quality",
            "Worker memory",
            "Worker overhead profile",
            "Reserved breakdown",
            "Qualification / gates",
            "Exclusion / reason",
            "Not reported",
        ):
            self.assertIn(label, card)
        for needle in (
            "telemetry_observed_at",
            "last_telemetry_at",
            "telemetry_timestamp",
            "memory_observed_at",
            "telemetry_age_ms",
            "telemetry_age_s",
            "telemetry_quality",
            "memory_quality",
            "quality='measured'",
            "quality='estimated'",
            "quality='stale'",
            "quality='unavailable'",
            "quality='not reported'",
            "return {timestamp:timestampText,age:ageText,quality:quality}",
        ):
            self.assertIn(needle, telemetry)
        for needle in (
            "Peak ",
            "Used ",
            "Margin ",
            "Confidence ",
            "Samples ",
            "peak_mib",
            "used_mib",
            "margin_mib",
            "confidence",
            "samples",
            "Not reported",
        ):
            self.assertIn(needle, profile)
        self.assertNotIn("samples||0", profile)
        self.assertNotIn("confidence||0", profile)
        self.assertNotIn("samples:0", profile)
        self.assertIn("mobileStrictNumber(value)", self._function_body("mobileStrictNumber"))
        self.assertIn("if(value==null||value===''||typeof value==='boolean'", self._function_body("mobileStrictNumber"))
        self.assertIn("if(bytes!=null) return bytes/1048576;", overhead)
        self.assertIn("Not measured (unverified)", actual)
        self.assertIn("previewActualRow(d,actualInfo)", actual)
        self.assertIn("Not measured", actual)
        self.assertIn("if(!rows.length) return {reported:false,rows:[]};", gates)
        self.assertIn("Qualification gates: Not reported", card)
        for label in ("'serving'", "'failed'", "'planned'", "'rpc-qualified'", "'telemetry-ready'", "'discovered'"):
            self.assertIn(label, stage)
        self.assertIn("value>1e12?value:value*1000", timestamp)
        self.assertIn("Date.parse(text)", timestamp)
        self.assertIn("Math.max(0,Math.floor(ageMs/1000))", age)

    def test_per_device_overhead_gates_stage_exclusion_and_dynamic_policy_suppression(self):
        card = self._function_body("mobileDeviceCardHtml")
        gates = self._function_body("mobileNormalizeGates")
        stage = self._function_body("mobilePlacementStage")
        dynamic = self._function_body("mobileDynamicPlacementReported")
        status = self._function_body("renderMobilePolicyStatus")
        render = self._function_body("renderMobilePolicyFeedback")
        entries = self._function_body("mobileDeviceEntries")
        explicit = self._function_body("mobileExplicitDevicesFrom")

        for gate_id in (
            "direct_list_devices",
            "rpc_protocol",
            "memory_admission",
            "small_model_canary",
            "latency_bandwidth",
        ):
            self.assertIn(gate_id, self.html)
        for needle in (
            "qualification_gates",
            "gate_results",
            "small_model_canary_gate",
            "canary_gate",
            "latency_gate",
            "latency_bandwidth_gate",
            "missing_gates",
            "missing_qualification_gates",
            "state='passed'",
            "state='failed'",
            "state='missing'",
            "not reported",
        ):
            self.assertIn(needle, gates)
        for needle in (
            "placement_stage",
            "qualification_stage",
            "admission_stage",
            "lifecycle_stage",
            "mobile_placement_stage",
            "label:'serving'",
            "label:'failed'",
            "label:'planned'",
            "label:'rpc-qualified'",
            "label:'telemetry-ready'",
            "label:'discovered'",
        ):
            self.assertIn(needle, stage)
        for needle in (
            "mobile_policy",
            "mobile_placement",
            "mobile_admission",
            "per_device===true",
            "allow_mobile_placement",
            "telemetry_quality",
            "worker_overhead_profile",
            "overhead_profile",
            "budget_mib",
            "usable_budget_mib",
            "placement_stage",
        ):
            self.assertIn(needle, dynamic)
        self.assertIn("if(mobilePolicyState&&mobilePolicyState.available&&mobilePolicyState.source==='api') return true;", dynamic)
        self.assertIn("meta.disabledReason&&!dynamic", status)
        self.assertIn("if(reason&&!dynamic)", status)
        self.assertIn("if(meta.disabledReason&&!dynamic) bits.push(meta.disabledReason);", status)
        self.assertIn("if(dynamic) bits.push('per-device dynamic placement reported');", self._function_body("renderModelFactory"))
        self.assertIn("else if(policy.disabledReason) bits.push(policy.disabledReason);", self._function_body("renderModelFactory"))
        self.assertIn("legacy", render.lower())
        for needle in (
            "data&&data.mobile_devices",
            "data&&data.mobile_placement&&data.mobile_placement.devices",
            "data&&data.mobile_admission&&data.mobile_admission.devices",
            "data&&data.memory_accounting&&data.memory_accounting.mobile_candidates",
            "preview&&preview.mobile_placement&&preview.mobile_placement.devices",
            "plan&&plan.mobile_devices",
        ):
            self.assertIn(needle, explicit)
        self.assertIn("mobileIsMobileDevice(entry.device)", entries)
        self.assertIn("mobileExplicitDevicesFrom(data,preview,plan)", entries)
        self.assertIn("previewDeviceKey(entry.device,index)", entries)
        for needle in ("Exclusion / reason", "Code ${esc(exclusionCode)}", "Reason ${esc(exclusionReason)}", "Reserved breakdown", "mobile-gates"):
            self.assertIn(needle, card)

    def test_predicted_actual_and_distinct_status_reasons_are_preserved(self):
        status = self._function_body("previewStatusInfo")
        row = self._function_body("previewDeviceRow")
        summary = self._function_body("previewSplitSummaryText")
        allocation = self._function_body("renderMobileAllocationSummary")
        collect = self._function_body("previewCollectDevices")
        actual = self._function_body("runtimeActualDevices")

        for label in (
            "not compatible",
            "not selected",
            "not qualified",
            "memory limited",
            "stale telemetry",
            "handshake failed",
            "max share",
            "min reserve",
            "excluded",
        ):
            self.assertIn(f"label='{label}'", status)
        for code in (
            "insufficient_allocatable_memory",
            "no_usable_memory",
            "stale_telemetry",
            "handshake_failed",
            "max_mobile_share",
            "min_reserve",
        ):
            self.assertIn(code, status)
        self.assertIn("explicitHandshakeFailed", status)
        self.assertIn("const staleTelemetry=", status)
        self.assertIn("const maxShare=", status)
        self.assertIn("const minReserve=", status)
        self.assertIn("previewStatusInfo(d,excluded,mobile)", row)
        self.assertIn("mobilePlacementStage(d,statusInfo,excluded)", row)
        self.assertIn("statusInfo.reason", row)
        self.assertIn("Predicted split:", summary)
        self.assertIn("Actual split:", summary)
        self.assertIn("Not measured", summary)
        for needle in (
            "<b>Predicted split</b>",
            "<b>Actual split</b>",
            "<b>Device statuses</b>",
            "stage ",
            "budget ",
            "headroom ",
            "planned ",
            "actual ",
            "status ",
            "reason ",
            "Not measured",
            "Not reported",
            "esc(predictedParts.length?predictedParts.join(', '):'Not measured')",
            "esc(actualParts.length?actualParts.join(', '):'Not measured')",
            "esc(line)",
            "mobileActualInfo(d,{actualInfo:actualInfo,nLayers:nLayers})",
        ):
            self.assertIn(needle, allocation)
        for key in (
            "data&&data.memory_accounting&&data.memory_accounting.endpoints",
            "data&&data.memory_accounting&&data.memory_accounting.mobile_candidates",
            "data&&data.mobile_placement&&data.mobile_placement.devices",
            "preview&&preview.mobile_placement&&preview.mobile_placement.devices",
        ):
            self.assertIn(key, collect)
        # Physical machine inventory belongs to Operations, not the placement
        # preview; including it duplicates RPC slots and stale status rows.
        self.assertNotIn("data&&data.machines", collect)
        self.assertIn("llama.placement_match===false", actual)
        self.assertIn("actualUnverified?'Not measured (unverified)'", row + " ")
        self.assertIn("Not measured", self._function_body("mobileActualInfo"))

    def test_canary_fallback_drain_replan_and_runtime_monitor_contract(self):
        canary = self._function_body("mobileCanaryInfo")
        fallback = self._function_body("mobileFallbackInfo")
        monitor = self._function_body("mobileRuntimeMonitorInfo")
        snapshot = self._function_body("mobilePlacementSnapshotText")
        render = self._function_body("renderMobilePlacement")

        for needle in (
            "mobile_canary",
            "canary_result",
            "small_model_canary",
            "data.job",
            "data.lifecycle",
            "data.llama",
            "phase",
            "status",
            "ok",
            "reason",
            "detail",
            "model",
            "target",
            "latency_ms",
            "started_at",
            "completed_at",
        ):
            self.assertIn(needle, canary)
        for needle in (
            "mobile_fallback",
            "mobile_replan",
            "placement_replan",
            "fallback_events",
            "replan_events",
            "replan_history",
            "drained_phones",
            "drained_devices",
            "drained_endpoints",
            "recalculated_placement",
            "replacement_placement",
            "replan_placement",
            "mobile_fallback_events",
            "mobile_replan_events",
            "occurred",
            "reason",
        ):
            self.assertIn(needle, fallback)
        self.assertIn("sources.slice(0,-1)", fallback)
        for needle in (
            "predicted_layers",
            "planned_layers",
            "actual_layers",
            "share",
            "exclusion_reason",
            "actual ",
            "recalculated_placement",
        ):
            self.assertIn(needle, snapshot)
        for needle in (
            "mobile_runtime_monitor",
            "runtime_monitor",
            "mobile_monitor",
            "alerts",
            "pressure",
            "memory_pressure",
            "pressure_state",
            "disconnected",
            "disconnect_events",
            "disconnected_phones",
            "devices",
            "events",
        ):
            self.assertIn(needle, monitor)
        self.assertIn("Runtime monitor: Not reported.", render)
        for element_id in ("mobileCanaryStatus", "mobileFallbackStatus", "mobileRuntimeMonitor"):
            self.assertIn(f"$('{element_id}')", render)
        for label in (
            "Mobile canary: Not reported.",
            "No fallback events reported.",
            "Fallback state reported.",
            "Drained phones",
            "Fallback / re-plan events",
            "Recalculated placement",
            "Reason",
            "Pressure",
            "Disconnect",
            "Alerts / events",
            "Runtime monitor reported no alerts.",
        ):
            self.assertIn(label, render)
        self.assertIn("mobileCanaryInfo(data,preview,plan)", render)
        self.assertIn("mobileFallbackInfo(data,preview,plan)", render)
        self.assertIn("mobileRuntimeMonitorInfo(data,preview,plan)", render)
        self.assertIn("mobilePlacementSnapshotText(fallback.recalculated)", render)
        # Existing load failure classification stays intact for timeout/memory/RPC/logs/progress.
        for label in (
            "LOAD TIMEOUT",
            "MEMORY / ALLOCATION FAILURE",
            "RPC DISCONNECT / WORKER CONNECTION",
            "LOAD FAILURE",
        ):
            self.assertIn(label, self.html)

    def test_xss_escaping_for_device_cards_allocation_canary_fallback_and_monitor(self):
        card = self._function_body("mobileDeviceCardHtml")
        allocation = self._function_body("renderMobileAllocationSummary")
        render = self._function_body("renderMobilePlacement")
        snapshot = self._function_body("mobilePlacementSnapshotText")

        for needle in (
            "esc(label)",
            "esc(detail)",
            "esc(stage.cls)",
            "esc(stage.label)",
            "esc(statusInfo.cls)",
            "esc(statusInfo.label)",
            "esc(name)",
            "esc(value)",
            "esc(row.id)",
            "esc(row.state)",
            "esc(row.detail)",
            "esc(profileText)",
            "esc(workerMemText)",
            "esc(telemetry.timestamp)",
            "esc(telemetry.age)",
            "esc(telemetry.quality)",
            "esc(exclusionCode)",
            "esc(exclusionReason)",
            "esc(entry.key||previewDeviceKey(d,index))",
            "esc(mobileFormatMibValue(kv))",
        ):
            self.assertIn(needle, card)
        for raw in ("${label}", "${detail}", "${profileText}", "${workerMemText}", "${exclusionReason}"):
            self.assertNotIn(raw, card)
        for needle in (
            "esc(predictedParts.length?predictedParts.join(', '):'Not measured')",
            "esc(actualParts.length?actualParts.join(', '):'Not measured')",
            "esc(bucketLine||'Not reported')",
            "esc(line)",
        ):
            self.assertIn(needle, allocation)
        self.assertIn("deviceName(d)", allocation)
        for raw in ("${line}", "${bucketLine}", "${status.reason}"):
            self.assertNotIn(raw, allocation)
        for needle in (
            "esc(canary.phase!=null?mobileValueText(canary.phase):'Not reported')",
            "esc(mobileValueText(canary.reason))",
            "esc(mobileValueText(canary.detail))",
            "esc(mobileValueText(fallback.reason))",
            "esc(fallback.drained.map(item=>mobileValueText(item)).join(', '))",
            "esc(snapshot||'Reported (details unavailable)')",
            "esc(mobileValueText(monitor.status))",
            "esc(mobileValueText(monitor.pressure))",
            "esc(mobileValueText(monitor.disconnect))",
            "esc(mobileValueText(alert))",
        ):
            self.assertIn(needle, render)
        for raw in (
            "${mobileValueText(canary.reason)}",
            "${mobileValueText(fallback.reason)}",
            "${mobileValueText(monitor.reason)}",
            "${mobileValueText(alert)}",
            "${snapshot",
        ):
            self.assertNotIn(raw, render)
        self.assertIn("esc(text)", render)
        self.assertIn("esc(line)", render)
        self.assertIn("return parts.join('; ');", snapshot)
        self.assertNotIn("<", snapshot)

    def test_safe_unavailable_legacy_state_and_no_fabricated_mobile_layers_or_telemetry(self):
        refresh_policy = self._function_body("refreshMobilePolicy")
        feedback = self._function_body("renderMobilePolicyFeedback")
        status = self._function_body("renderMobilePolicyStatus")
        render = self._function_body("renderMobilePlacement")
        card = self._function_body("mobileDeviceCardHtml")
        telemetry = self._function_body("mobileTelemetryInfo")
        profile = self._function_body("mobileOverheadProfile")

        self.assertIn("legacy backend", feedback)
        self.assertIn("controls are disabled and no policy values were changed", feedback)
        self.assertIn("Legacy mobile placement state reported:", feedback)
        self.assertIn("Legacy mobile policy reported: '+reason", status)
        self.assertIn("Legacy/unavailable mobile placement state", status)
        self.assertIn("policy fields are not reported", refresh_policy)
        self.assertIn("legacy policy reported read-only", refresh_policy)
        self.assertIn("No mobile placement devices reported.", render)
        self.assertIn("Waiting for mobile placement telemetry.", self._factory_html())
        self.assertIn("Not reported", card)
        self.assertIn("Not measured", card)
        self.assertIn("if(!quality){", telemetry)
        self.assertIn("if(timestampRaw==null&&ageMs==null) quality='unavailable';", telemetry)
        self.assertIn("else quality='not reported';", telemetry)
        self.assertIn("Not reported", profile)
        self.assertIn("Actual layers (observed)", card)
        self.assertIn("mobileActualInfo", card)
        self.assertIn("mobileNormalizeGates", card)
        self.assertIn("if(!rows.length) return {reported:false,rows:[]};", self._function_body("mobileNormalizeGates"))


if __name__ == "__main__":
    unittest.main()
