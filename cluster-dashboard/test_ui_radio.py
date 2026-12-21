import re
import unittest
from pathlib import Path


class UiRadioRoomContractTests(unittest.TestCase):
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

    def _radio_html(self):
        start = self.html.index('id="view-radio"')
        end = self.html.index('id="view-diag"')
        return self.html[start:end]

    def _css(self):
        start = self.html.index("/* —— Radio Room: dedicated full-viewport chat application —— */")
        end = self.html.index("</style></head><body>", start)
        return self.html[start:end]

    def test_radio_is_dedicated_full_viewport_view_with_clean_header(self):
        radio = self._radio_html()
        css = self._css()
        for element_id in (
            "radioRoom",
            "radioModel",
            "radioDevices",
            "chatStatus",
            "chatWith",
            "radioContext",
            "radioContextBar",
            "radioSpeed",
            "radioChannel",
            "transcript",
            "chatForm",
            "chatInput",
            "chatSend",
            "chatStop",
            "chatRegenerate",
            "chatNew",
            "chatHistoryToggle",
            "radioHistoryPane",
            "chatHistoryList",
        ):
            self.assertIn(f'id="{element_id}"', radio)
        self.assertIn('class="radio-topbar"', radio)
        self.assertIn("New conversation", radio)
        self.assertIn("History", radio)
        self.assertIn("Enter to send", radio)
        self.assertIn("Shift+Enter", radio)

        set_view = self._function_body("setView")
        self.assertIn("document.body.classList.toggle('radio-mode', name==='radio');", set_view)
        self.assertIn("renderRadio(lastState||{});", set_view)
        self.assertIn("body.radio-mode .hero,body.radio-mode #liveInference,body.radio-mode .ops-strip,body.radio-mode footer{display:none!important}", css)
        self.assertIn("body.radio-mode .poster{display:none}", css)
        self.assertIn("height:100dvh", css)
        self.assertIn("flex:1;min-height:0", css)
        self.assertIn(".radio-room .transcript{flex:1;min-height:0;max-height:none;overflow:auto", css)
        self.assertIn("font-size:15px;line-height:1.62", css)

    def test_enter_sends_and_shift_enter_inserts_newline_in_multiline_composer(self):
        radio = self._radio_html()
        self.assertIn('<textarea id="chatInput"', radio)
        self.assertNotIn('id="chatInput" type="text"', radio)
        self.assertIn('rows="1"', radio)
        handler = self._handler_body("$('chatInput').addEventListener('keydown'")
        self.assertIn("ev.key==='Enter'", handler)
        self.assertIn("!ev.shiftKey", handler)
        self.assertIn("!ev.isComposing", handler)
        self.assertIn("ev.preventDefault();", handler)
        self.assertIn("form.requestSubmit()", handler)

    def test_chat_streams_existing_api_supports_stop_regenerate_and_copy(self):
        stream = self._function_body("streamChatReply")
        self.assertIn("fetch('/api/chat'", stream)
        self.assertIn("method:'POST'", stream)
        self.assertIn("credentials:'same-origin'", stream)
        self.assertIn("new AbortController()", stream)
        self.assertIn("signal:chatController?chatController.signal:undefined", stream)
        self.assertIn("body:JSON.stringify({model:radioModelForSend(),messages:requestMessages.map", stream)
        self.assertIn("res.body.getReader()", stream)
        self.assertIn("JSON.parse(trimmed)", stream)
        self.assertIn("applyChatEvent(event,reply);", stream)
        self.assertIn("renderChat(false);", stream)
        self.assertIn("status===401||status===403", self._function_body("chatErrorFromResponse"))
        self.assertIn("Administrator sign-in required to chat:", self._function_body("chatErrorFromResponse"))
        self.assertIn("if(!loadedName){", self._handler_body("$('chatForm').onsubmit"))
        self.assertIn("Load a model in Model Factory before transmitting.", self.html)

        stop = self._function_body("stopChatGeneration")
        self.assertIn("chatController.abort()", stop)
        self.assertIn("chatStopped=true", stop)
        self.assertIn("$('chatStop').onclick", self.html)

        regen = self._function_body("regenerateChat")
        self.assertIn("chat.length=index;", regen)
        self.assertIn("chat.push(reply);", regen)
        self.assertIn("await streamChatReply(reply,history);", regen)
        self.assertIn("$('chatRegenerate').onclick", self.html)

        copy = self._function_body("copyToClipboard")
        self.assertIn("navigator.clipboard.writeText", copy)
        self.assertIn("document.execCommand('copy')", copy)
        self.assertIn("data-copy-msg", self.html)
        self.assertIn("data-copy-markdown", self.html)
        self.assertIn("data-copy-code", self.html)
        self.assertIn("data-regenerate", self.html)
        self.assertIn("flashButtonLabel(target,'Copied')", self.html)
        self.assertIn("flashButtonLabel(target,'Copied markdown')", self.html)
        self.assertIn("Copied all", self.html)

    def test_fenced_code_blocks_have_pure_js_syntax_highlighting_and_copy_hook(self):
        render = self._function_body("renderMessageContent")
        highlight = self._function_body("highlightCode")
        prose = self._function_body("renderProse")
        self.assertIn("fenceRe", render)
        self.assertIn("```", self.html)
        self.assertIn("code-block", render)
        self.assertIn("data-copy-code", render)
        self.assertIn("highlightCode(code,lang)", render)
        self.assertIn('class="language-', render)
        self.assertIn("CHAT_CODE_KEYWORDS.has(tok)", highlight)
        self.assertIn("tok-comment", highlight)
        self.assertIn("tok-string", highlight)
        self.assertIn("tok-number", highlight)
        self.assertIn("tok-keyword", highlight)
        self.assertIn("tok-fn", highlight)
        css = self._css()
        for token in ("tok-keyword", "tok-string", "tok-comment", "tok-number", "tok-fn"):
            self.assertIn(f".{token}{{", css)
        self.assertIn("esc(text).replace", prose)
        self.assertIn("esc(src.slice(last,match.index))", highlight)
        self.assertIn("out+=esc(src.slice(last));", highlight)

    def test_autoscroll_only_when_near_bottom_and_respects_manual_scroll(self):
        self.assertIn("const CHAT_SCROLL_THRESHOLD=80;", self.html)
        near = self._function_body("chatNearBottom")
        self.assertIn("box.scrollHeight-box.scrollTop-box.clientHeight<=CHAT_SCROLL_THRESHOLD", near)
        render = self._function_body("renderChat")
        self.assertIn("const previousTop=box.scrollTop;", render)
        self.assertIn("const shouldStick=chatPinned||forceScroll===true;", render)
        self.assertIn("if(shouldStick) box.scrollTop=box.scrollHeight;", render)
        self.assertIn("else box.scrollTop=previousTop;", render)
        self.assertIn("chatPinned=chatNearBottom(box);", render)
        self.assertNotIn("box.scrollTop=box.scrollHeight; $('chatWith')", render)
        self.assertIn("chatPinned=chatNearBottom(chatTranscriptEl);", self.html)
        self.assertIn("id=\"chatJump\"", self._radio_html())
        self.assertIn("chatPinned=true;", self._function_body("startNewConversation"))

    def test_render_escapes_messages_metadata_models_and_attachments(self):
        render = self._function_body("renderChat")
        self.assertIn("renderMessageContent(display)", render)
        self.assertIn("metaBits.push(String(msg.meta));", render)
        self.assertIn("esc(metaBits.join(' · '))", render)
        self.assertIn("esc(a&&a.name||'attachment')", render)
        self.assertNotIn("${msg.content}", render)
        self.assertIn("esc(o.value)", self._function_body("updateRadioModelSelect"))
        self.assertIn("esc(o.label)", self._function_body("updateRadioModelSelect"))
        self.assertIn("esc(item.name)", self._function_body("renderAttachments"))
        self.assertIn("esc(title)", self._function_body("renderConversationHistory"))
        self.assertIn("esc(text)", self._function_body("renderProse"))
        self.assertIn("esc(tok)", self._function_body("highlightCode"))
        self.assertIn("textContent=String(msg)", self._function_body("radioNoticeShow"))
        # Message actions are data-* hooks on delegated listeners, not inline JS.
        self.assertNotIn("onclick=\"", self._radio_html())
        self.assertIn("addEventListener('click'", self.html)

    def test_attachments_use_extract_api_and_guard_auth_unsupported_and_size(self):
        radio = self._radio_html()
        self.assertIn('id="chatFile"', radio)
        self.assertIn('type="file"', radio)
        handler = self._function_body("handleAttachmentFiles")
        self.assertIn("fetch('/api/extract'", handler)
        self.assertIn("method:'POST'", handler)
        self.assertIn("credentials:'same-origin'", handler)
        self.assertIn("JSON.stringify({name:file.name,data:base64})", handler)
        self.assertIn("res.status===401||res.status===403", handler)
        self.assertIn("administrator sign-in", handler)
        self.assertIn("res.status===404||res.status===405||res.status===501", handler)
        self.assertIn("not supported by this backend", handler)
        self.assertIn("file.size>6*1024*1024", handler)
        self.assertIn("total>CHAT_MAX_CHARS-2000", handler)
        self.assertIn("readFileBase64", self._function_body("handleAttachmentFiles") + self.html)
        self.assertIn("FileReader", self._function_body("readFileBase64"))

    def test_model_selection_context_stats_generation_speed_and_history(self):
        radio = self._radio_html()
        self.assertIn('<select id="radioModel"', radio)
        select = self._function_body("updateRadioModelSelect")
        self.assertIn("data.gguf_models", select)
        self.assertIn("llama.model", select)
        self.assertIn("sel.disabled=chatBusy;", select)
        self.assertIn("radioModelSignature", select)

        ctx = self._function_body("radioContextLimit")
        self.assertIn("info.ctx", ctx)
        self.assertIn("llama.ctx", ctx)
        self.assertIn("chosen.context_length", ctx)
        meters = self._function_body("updateRadioMeters")
        self.assertIn("estimateChatTokens(chat)", meters)
        self.assertIn("radioContext", meters)
        self.assertIn("radioContextBar", meters)
        self.assertIn("decodeTokS", meters)
        self.assertIn("tok/s", meters)
        event = self._function_body("applyChatEvent")
        self.assertIn("event.eval_count", event)
        self.assertIn("event.eval_duration", event)
        self.assertIn("event.prompt_eval_count", event)
        self.assertIn("prefill", event)
        self.assertIn("decode", event)
        radio_fn = self._function_body("renderRadio")
        self.assertIn("radioDevices", radio_fn)
        self.assertIn("machineIsOffline(m)", radio_fn)
        self.assertIn("RPC ready", radio_fn)

        history = self._function_body("saveRadioHistory")
        self.assertIn("CHAT_HISTORY_KEY", history)
        self.assertIn("localStorage.setItem", history)
        self.assertIn("CHAT_HISTORY_LIMIT", history)
        load = self._function_body("loadConversation")
        self.assertIn("chatPinned=true;", load)
        self.assertIn("renderChat(true);", load)
        new_chat = self._function_body("startNewConversation")
        self.assertIn("saveRadioHistory()", new_chat)
        self.assertIn("chat.length=0;", new_chat)
        self.assertIn("currentConversationId=''", new_chat)

    def test_reasoning_is_separate_collapsible_thought_disclosure(self):
        event = self._function_body("applyChatEvent")
        self.assertIn("message.thinking", event)
        self.assertIn("message.reasoning_content", event)
        self.assertIn("reply.thinking=String(reply.thinking||'')+thinking;", event)
        self.assertIn("reply.content+=piece;", event)
        render = self._function_body("renderChat")
        self.assertIn("chatThoughtText(msg)", render)
        self.assertIn("thought-disclosure", render)
        self.assertIn("data-thought-toggle=", render)
        self.assertIn("${esc(thinking.trim())}", render)
        live = self._function_body("chatThoughtIsLive")
        self.assertIn("!String(msg.content||'').trim()", live)
        label = self._function_body("chatThoughtLabel")
        self.assertIn("Thinking…", label)
        self.assertIn("Thought for ${seconds}s", label)
        stream = self._function_body("streamChatReply")
        self.assertIn("reply.thinking='';", stream)
        self.assertIn("reply.thoughtDurationSeconds=null;", stream)
        save = self._function_body("saveRadioHistory")
        self.assertIn("thinking:m.thinking", save)
        self.assertIn("thoughtDurationSeconds:m.thoughtDurationSeconds", save)
        load = self._function_body("loadConversation")
        self.assertIn("thinking:m.thinking!=null?String(m.thinking):''", load)
        self.assertIn(
            "thoughtDurationSeconds:Number.isFinite(Number(m.thoughtDurationSeconds))",
            load,
        )
        handler = self._handler_body(
            "chatTranscriptEl.addEventListener('click',async ev=>{"
        )
        self.assertIn("[data-thought-toggle]", handler)
        self.assertIn("msg.thoughtOpen=!chatThoughtOpen(msg", handler)
        self.assertIn("renderChat(false);", handler)
        css = self._css()
        self.assertIn(".thought-disclosure{", css)
        self.assertIn(".thought-disclosure .thought-body{", css)

    def test_responsive_mobile_layout_hooks_and_safe_areas(self):
        css = self._css()
        self.assertIn("viewport-fit=cover", self.html)
        self.assertIn("@media(max-width:900px)", css)
        self.assertIn("@media(max-width:550px)", css)
        self.assertIn("env(safe-area-inset-bottom)", css)
        self.assertIn("font-size:16px", css)
        self.assertIn(".radio-sidebar{position:absolute", css)
        self.assertIn(".composer-buttons .btn", css)
        self.assertIn("overscroll-behavior:contain", css)
        self.assertIn("@media(prefers-reduced-motion:reduce)", self.html)

    def test_no_external_cdn_dependencies_and_no_invented_chat_endpoints(self):
        self.assertIsNone(re.search(r"https?://", self.html))
        self.assertIsNone(re.search(r"<script[^>]+src=", self.html))
        self.assertIsNone(re.search(r"<link[^>]+href=", self.html))
        self.assertIsNone(re.search(r"@import", self.html))
        self.assertIsNone(re.search(r"//cdn\.", self.html))
        # Only the existing chat, extraction, and read-only state/model routes
        # are referenced by the Radio Room implementation.
        radio_js = self.html[
            self.html.index("function radioNoticeShow(") : self.html.index(
                "function renderTelemetry("
            )
        ] + self.html[
            self.html.index("$('chatForm').onsubmit=") : self.html.index(
                "loadRadioHistory();"
            )
        ]
        endpoints = set(re.findall(r"['\"](/api/[A-Za-z0-9_./-]+)", radio_js))
        self.assertTrue(endpoints.issubset({"/api/chat", "/api/extract"}))
        self.assertNotIn("/api/chat/cancel", self.html)
        self.assertNotIn("/api/chat/stop", self.html)

    def test_other_views_and_legacy_controls_remain_present(self):
        for element_id in (
            "view-operations",
            "view-factory",
            "view-bench",
            "view-radio",
            "view-diag",
            "liveInference",
            "deploymentHistoryPanel",
        ):
            self.assertIn(f'id="{element_id}"', self.html)
        self.assertIn("$('chatSend').disabled=chatBusy;", self.html)
        self.assertIn("$('chatInput').disabled=chatBusy;", self.html)
        self.assertNotIn("$('chatInput').disabled=!loadedName", self.html)


if __name__ == "__main__":
    unittest.main()
