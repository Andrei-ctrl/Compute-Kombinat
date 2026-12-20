import unittest
from pathlib import Path


class UiDeviceHardwareContractTests(unittest.TestCase):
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

    def test_gpu_label_falls_back_to_devices_and_layer_parts_without_old_gpu0_only_path(self):
        gpu_label = self._function_body("gpuLabel")
        entries = self._function_body("machineHardwareEntries")

        self.assertNotIn("m.gpus&&m.gpus[0]", self.html)
        self.assertIn("machineHardwareEntries(m)", gpu_label)
        self.assertIn("entry.category==='gpu'||entry.category==='unified-gpu'", gpu_label)
        self.assertIn("hardwareMemoryText(gpu,m)", gpu_label)

        self.assertIn("Array.isArray(m.gpus)", entries)
        self.assertIn("Array.isArray(m.devices)", entries)
        self.assertIn("Array.isArray(m.layer_parts)", entries)
        self.assertIn("Array.isArray(m.layer_actual_parts)", entries)
        self.assertIn("hardwareCategoryFor(raw,mobile,'devices')", entries)
        self.assertIn("hardwareCategoryFor(part,mobile,'parts')", entries)
        self.assertIn("hardwareNameFor(part,category,m,mobile)", entries)

    def test_mobile_android_and_ios_use_unified_gpu_labels_and_shared_memory(self):
        mobile_label = self._function_body("mobileHardwareLabel")
        category = self._function_body("hardwareCategoryFor")
        memory = self._function_body("hardwareMemoryText")
        name_for = self._function_body("hardwareNameFor")
        entries = self._function_body("machineHardwareEntries")

        self.assertIn("if(os.includes('ios')||os.includes('iphone')||os.includes('ipad')) return 'Apple GPU (Metal)';", mobile_label)
        self.assertIn("if(os.includes('android')) return 'GPU (Vulkan)';", mobile_label)
        self.assertIn("if(mobile&&(source==='gpus'||source==='devices')) return 'unified-gpu';", category)
        self.assertIn("if(hardwareIsGenericName(rawName)) return mobileHardwareLabel(m&&m.os);", name_for)
        self.assertIn("const prefix=entry.unified?'Unified memory ':'';", memory)
        self.assertIn("entry.unified?'<span class=\"device-tag\">UNIFIED</span>':''", self._function_body("hardwareBreakdownHtml"))
        self.assertIn("gpu.kind==='unified'?' <span class=\"gpu-tag\">UNIFIED</span>':''", self.html)
        self.assertIn("mobile&&hardwareHasKnownMobileOs(m)", entries)
        self.assertIn("newHardwareEntry({name:mobileHardwareLabel(m.os)},'unified-gpu',m,mobile)", entries)
        self.assertIn("gpu.unified?'unified':'gpu'", self._function_body("gpuLabel"))

    def test_desktop_gpu_reports_standby_not_selected_while_cpu_reports_serving(self):
        status = self._function_body("hardwareEntryStatus")
        breakdown = self._function_body("hardwareBreakdownHtml")
        render = self._function_body("renderMachines")
        apply_part = self._function_body("applyHardwarePart")

        self.assertIn("if(label==='SERVING'){", status)
        self.assertIn("if(actualSelected) return {label:'SERVING',cls:'serving',detail:''};", status)
        self.assertIn("if(machineHasActualLayerParts(m)) return {label:'STANDBY',cls:'standby',detail:'NOT SELECTED'};", status)
        self.assertIn("if(plannedSelected) return {label:'SERVING',cls:'serving',detail:''};", status)
        self.assertIn("return {label:'STANDBY',cls:'standby',detail:'NOT SELECTED'};", status)
        self.assertNotIn("return {label:'SERVING'", status.split("return {label:'STANDBY'")[-1])

        self.assertIn("const scheduled=String(entry.participation||'').trim().toLowerCase()==='scheduled';", status)
        self.assertIn("const plannedSelected=!entry.excluded&&", status)
        self.assertIn("entry.plannedLayers!=null&&Number(entry.plannedLayers)>0", status)
        self.assertIn("entry.plannedShare!=null&&Number(entry.plannedShare)>0", status)
        self.assertIn("entry.excluded=true", apply_part)
        self.assertIn("/^(excluded|not selected|unsched|standby)/i.test(participation)", apply_part)

        self.assertIn("const hwEntries=machineHardwareEntries(m);", render)
        self.assertIn("const gpu=gpuLabel(m,hwEntries);", render)
        self.assertIn("hardwareBreakdownHtml(m,data,role,hwEntries)", render)
        self.assertIn("const status=hardwareEntryStatus(entry,m,data,role,list);", breakdown)
        self.assertIn("const statusText=status.label+(status.detail?' · '+status.detail:'');", breakdown)
        self.assertIn("list.map(entry=>{", breakdown)
        self.assertIn("class=\"device-list\"", breakdown)
        self.assertIn("class=\"device-row\"", breakdown)
        self.assertIn("class=\"device-name\"", breakdown)
        self.assertIn("class=\"device-status ${esc(status.cls)}\"", breakdown)
        self.assertIn("class=\"device-meta\"", breakdown)

    def test_multi_device_payload_fields_are_escaped_in_rows_and_card(self):
        breakdown = self._function_body("hardwareBreakdownHtml")
        render = self._function_body("renderMachines")
        name_for = self._function_body("hardwareNameFor")
        memory = self._function_body("hardwareMemoryText")
        layers = self._function_body("hardwareLayersText")

        self.assertIn("`${prefix}${gb(free)} / ${gb(total)}`", memory)
        self.assertIn("`${actual} L actual`", layers)
        self.assertIn("`${planned} L planned`", layers)
        self.assertIn("String(entry.hardwareNote)", memory)

        # Every dynamic field in the device breakdown is escaped before HTML insertion.
        for needle in (
            "esc(entry.category)",
            "esc(title)",
            "esc(entry.name)",
            "esc(status.cls)",
            "esc(statusText)",
            "esc(meta)",
        ):
            self.assertIn(needle, breakdown)
        for raw_interpolation in (
            "${entry.name}",
            "${statusText}",
            "${status.cls}",
            "${entry.category}",
            "${title}",
            "${meta}",
        ):
            self.assertNotIn(raw_interpolation, breakdown)

        # The summary GPU cell is also escaped and the old single-note cell is intact.
        self.assertIn("<div class=\"gpu\">${esc(gpu.name)}", render)
        self.assertIn("<span class=\"detail\">${esc(gpu.note)}</span>", render)
        self.assertIn("String((raw&&(raw.name||raw.label||raw.device_name||raw.model))||'')", self.html)
        self.assertIn("String(raw.exclusion_reason||raw.excluded_reason||raw.selection_reason||raw.reason||raw.message||'')", self._function_body("hardwareReasonFor"))
        self.assertIn("const exclusion=hardwareReasonFor(part);", self._function_body("applyHardwarePart"))

        # Hardware helpers return plain text (never pre-built markup) for escaped rendering.
        self.assertNotIn("<", name_for)
        self.assertNotIn("<", memory)
        self.assertNotIn("<", layers)

    def test_missing_hardware_is_unknown_and_nonmobile_ram_is_never_fabricated_as_gpu_vram(self):
        gpu_label = self._function_body("gpuLabel")
        breakdown = self._function_body("hardwareBreakdownHtml")
        entries = self._function_body("machineHardwareEntries")
        memory = self._function_body("hardwareMemoryText")

        self.assertIn("return {name:'—',note:list.length?'No GPU reported':'Hardware telemetry unavailable',kind:'unknown'};", gpu_label)
        self.assertIn("if(!list.length) return '';", breakdown)
        self.assertIn("if(mobile&&hardwareHasKnownMobileOs(m)&&!entries.some(entry=>entry.category==='unified-gpu')){", entries)
        self.assertIn("if(!entry.unified) continue;", entries)
        self.assertLess(
            entries.index("if(!entry.unified) continue;"),
            entries.index("const ramTotal=positiveHardwareNumber(m.ram_total);"),
        )
        self.assertIn("if(!bits.length&&(used!=null||avail!=null)){", memory)
        self.assertNotIn("m.ram_total", memory)
        self.assertNotIn("m.ram_free", memory)
        self.assertIn("if(free!=null&&free>0) bits.push(`${prefix}${gb(free)} free`);", memory)

    def test_no_fabricated_actual_layers_and_planned_evidence_stays_planned(self):
        layers = self._function_body("hardwareLayersText")
        status = self._function_body("hardwareEntryStatus")
        apply_part = self._function_body("applyHardwarePart")
        breakdown = self._function_body("hardwareBreakdownHtml")
        entries = self._function_body("machineHardwareEntries")

        self.assertIn("const actual=finiteHardwareNumber(entry.actualLayers);", layers)
        self.assertIn("const planned=finiteHardwareNumber(entry.plannedLayers);", layers)
        self.assertIn("const observed=actual!=null&&entry.layersObserved!==false&&!(m&&m.layers_observed===false);", layers)
        self.assertIn("const bits=[`${actual} L actual`];", layers)
        self.assertIn("if(planned!=null&&planned!==actual) bits.push(`${planned} L planned`);", layers)
        self.assertIn("if(planned!=null) bits.push(`${planned} L planned`);", layers)
        self.assertIn("if(actual!=null||entry.layersObserved===false||planned!=null) bits.push('actual UNVERIFIED');", layers)
        self.assertIn("const memory=hardwareMemoryText(entry,m);", breakdown)
        self.assertIn("const layers=hardwareLayersText(entry,m);", breakdown)
        self.assertIn("const meta=[memory,layers].filter(Boolean).join(' · ');", breakdown)

        # Planned layer_parts only populate planned fields; they do not become actual evidence.
        planned_branch = apply_part[apply_part.index("}else{", apply_part.index("if(sourceActual)")) :]
        self.assertIn("entry.plannedKnown=true;", planned_branch)
        self.assertIn("entry.plannedLayers=layers;", planned_branch)
        self.assertNotIn("entry.actualLayers=layers;", planned_branch)
        self.assertIn("if(part.actual_layers!=null&&part.actual_layers!==''){", planned_branch)
        self.assertIn("entry.actualLayers=actual;", planned_branch)

        actual_branch = apply_part[apply_part.index("if(sourceActual)"): apply_part.index("}else{", apply_part.index("if(sourceActual)"))]
        self.assertIn("entry.actualPart=true;", actual_branch)
        self.assertIn("if(layers!=null) entry.actualLayers=layers;", actual_branch)
        self.assertIn("const layersObserved=entry.layersObserved!==false&&!(m&&m.layers_observed===false);", status)
        self.assertIn("const actualSelected=(layersObserved&&entry.actualLayers!=null&&Number(entry.actualLayers)>0)", status)
        self.assertIn("entry.actualPart===true&&entry.actualLayers==null&&entry.actualShare==null", status)

        # Hardware rendering never uses estimated/predicted machine shares to claim loaded layers.
        hardware_helpers = "".join(
            self._function_body(name)
            for name in (
                "machineHardwareEntries",
                "applyHardwarePart",
                "hardwareMemoryText",
                "hardwareLayersText",
                "hardwareEntryStatus",
                "gpuLabel",
                "hardwareBreakdownHtml",
            )
        )
        for invented in (
            "layer_predicted",
            "layer_share",
            "estimatedLayers",
            "layerCount(",
        ):
            self.assertNotIn(invented, hardware_helpers)

    def test_backend_device_selection_fields_drive_gpu_standby_and_cpu_serving(self):
        entries = self._function_body("machineHardwareEntries")
        device_fields = self._function_body("applyHardwareDeviceFields")
        status = self._function_body("hardwareEntryStatus")
        find = self._function_body("findHardwareEntry")

        # Complete backend rows carry device_key/kind/selected/serving/standby and byte totals.
        self.assertIn("return String(raw.device_key!=null?raw.device_key:(raw.key!=null?raw.key:'')).trim();", self._function_body("hardwareKeyFor"))
        self.assertIn("const targetKey=String(key||'').trim();", find)
        self.assertIn("if(!entry||!entry.key||entry.key!==targetKey) continue;", find)
        self.assertIn("const key=hardwareKeyFor(raw);", entries)
        self.assertIn("const key=hardwareKeyFor(part);", entries)
        self.assertIn("applyHardwareDeviceFields(entry,raw,m,false);", entries)
        self.assertIn("applyHardwareDeviceFields(created,raw,m,false);", entries)
        for field in (
            "const selected=hardwareBoolean(raw.selected);",
            "const serving=hardwareBoolean(raw.serving);",
            "const standby=hardwareBoolean(raw.standby);",
            "const observed=hardwareBoolean(raw.layers_observed);",
            "const plannedRaw=sourceActual?raw.planned_layers:(raw.planned_layers!=null?raw.planned_layers:raw.layers);",
            "const actualRaw=sourceActual?(raw.actual_layers!=null?raw.actual_layers:raw.layers):raw.actual_layers;",
            "const range=hardwareRangeFor(raw);",
        ):
            self.assertIn(field, device_fields)
        self.assertIn("if(raw.excluded===true||entry.selected===false", device_fields)
        self.assertIn("entry.excluded=true;", device_fields)

        # Explicit selected=false/standby/not-serving is never promoted to SERVING.
        self.assertIn("if(entry.excluded||explicitSelected===false||entry.standby===true) return {label:'STANDBY',cls:'standby',detail:'NOT SELECTED'};", status)
        self.assertIn("if(explicitServing===true) return {label:'SERVING',cls:'serving',detail:''};", status)
        self.assertIn("if(explicitServing===false) return {label:'STANDBY',cls:'standby',detail:explicitSelected===true?'':'NOT SELECTED'};", status)
        self.assertIn("const explicitServing=entry.serving===true||entry.serving===false?entry.serving:null;", status)
        self.assertIn("const explicitSelected=entry.selected===true||entry.selected===false?entry.selected:null;", status)

    def test_legacy_gpus_only_payload_keeps_hardware_fallback_and_single_device_status(self):
        entries = self._function_body("machineHardwareEntries")
        status = self._function_body("hardwareEntryStatus")
        list_render = self._function_body("hardwareBreakdownHtml")

        self.assertIn("const gpus=Array.isArray(m.gpus)?m.gpus:[];", entries)
        self.assertIn("entries.push(newHardwareEntry(raw,category,m,mobile));", entries)
        self.assertIn("if(rows.length===1&&!rows.some(hardwareEntryHasSelectionData)&&!machineHasLayerPartRows(m)) return {label:'SERVING',cls:'serving',detail:''};", status)
        self.assertIn("hardwareEntryStatus(entry,m,data,role,list)", list_render)
        self.assertIn("hardwareLayersText(entry,m)", list_render)
        self.assertNotIn("rows.length===1&&!rows.some(hardwareEntryHasSelectionData)&&!machineHasLayerPartRows(m)&&false", status)

    def test_collapsible_live_inference_and_device_cards_coexist(self):
        html = self.html
        live = html[html.index('id="liveInference"') : html.index('class="ops-strip"')]
        self.assertIn('id="liveInferenceDetails"', live)
        self.assertIn('<summary class="live-top">', live)
        self.assertIn('id="liveSummaryModel"', live)
        self.assertIn('id="liveStamp"', live)
        self.assertIn('id="workerRoles"', live)
        self.assertIn("$('liveSummaryModel').textContent=model;", self._function_body("renderLive"))
        self.assertIn("computeKombinat.liveInference.open", html)
        self.assertIn("details.open=localStorage.getItem(key)==='1'", html)
        self.assertIn("body.radio-mode .hero,body.radio-mode #liveInference", html)
        self.assertIn('id="machineRows"', html)
        self.assertIn("renderMachines(data);", self._function_body("refresh"))
        self.assertIn("renderLive(data);", self._function_body("refresh"))

    def test_device_breakdown_preserves_pixel_styling_and_responsive_layout(self):
        html = self.html
        for token in (
            ".gpu-tag{",
            ".device-list{",
            ".device-row{",
            ".device-line{display:flex;flex-wrap:wrap;",
            ".device-name{",
            ".device-status{",
            ".device-status.serving{",
            ".device-status.standby{",
            ".device-tag{",
            ".device-meta{",
            "overflow-wrap:anywhere",
            "@media(max-width:550px){.device-row{",
        ):
            self.assertIn(token, html)
        self.assertNotIn("http://", html.split("<script>")[0])
        self.assertNotIn("https://", html.split("<script>")[0])


if __name__ == "__main__":
    unittest.main()
