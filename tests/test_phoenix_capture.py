"""Synthetic tracing fixtures; the replaced exporters and client never connect."""

import base64
from contextlib import ExitStack, redirect_stdout
from io import BytesIO, StringIO
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
from openinference.instrumentation import using_attributes
from opentelemetry import trace
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from phoenix import otel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
server = ModuleType("server")
server.PromptServer = SimpleNamespace(
    instance=SimpleNamespace(routes=SimpleNamespace(post=lambda _: lambda fn: fn)),
)
with patch.dict(sys.modules, {"server": server}):
    import CompfyuiOllama as nodes


CANARY = "SyntheticSecret42"
TRUSTED = "http://192.168.42.3:4317"
REMOTE = "https://collector.invalid/v1/traces"


class FixtureResponse(dict):
    def model_dump(self):
        return dict(self)


class OllamaFixture:
    def __init__(self, host):
        assert host == f"http://ollama.invalid/{CANARY}"

    def generate(self, **kwargs):
        return FixtureResponse(
            response=f"generate {CANARY}", thinking=f"thinking {CANARY}", context=[4, 9],
            prompt_eval_count=7, eval_count=11, total_duration=1234, done_reason=CANARY,
        )

    def chat(self, **kwargs):
        result = FixtureResponse(
            prompt_eval_count=7, eval_count=11, total_duration=1234, done_reason=CANARY,
        )
        result.message = SimpleNamespace(content=f"chat {CANARY}", thinking=f"thinking {CANARY}")
        return result


class PhoenixCaptureTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(os.environ, {
            "PHOENIX_ENABLED": "1",
            "PHOENIX_TAGS": CANARY,
            "PHOENIX_SESSION_PREFIX": CANARY,
            "OTEL_RESOURCE_ATTRIBUTES": f"untrusted.resource={CANARY}",
        }, clear=True))
        stack.enter_context(patch.object(nodes, "_PHOENIX_TRACING", None))
        stack.enter_context(patch.object(nodes, "CHAT_SESSIONS", {}))
        stack.enter_context(patch.object(nodes, "_phoenix_get_execution_context", return_value=(CANARY, CANARY)))
        stack.enter_context(patch.object(nodes, "Client", OllamaFixture))
        self.exported = []
        exported = self.exported

        class MemoryExporter(SpanExporter):
            def __init__(self, *, endpoint=None, headers=None, **kwargs):
                self._endpoint = endpoint
                self._headers = headers or {}
                self._session = SimpleNamespace(headers=self._headers)
                self._client = SimpleNamespace(_headers=self._headers)

            def export(self, spans):
                exported.extend((self, span) for span in spans)
                return SpanExportResult.SUCCESS

        class HTTPExporter(MemoryExporter):
            pass

        class GRPCExporter(MemoryExporter):
            pass

        stack.enter_context(patch.object(otel.otel, "HTTPSpanExporter", HTTPExporter))
        stack.enter_context(patch.object(otel.otel, "GRPCSpanExporter", GRPCExporter))
        real_register = otel.register

        def register(**kwargs):
            provider = real_register(**kwargs)
            self.addCleanup(provider.shutdown)
            return provider

        self.register = stack.enter_context(patch.object(otel, "register", side_effect=register))
        self.logs = stack.enter_context(redirect_stdout(StringIO()))
        self.global_provider = trace.get_tracer_provider()
        self.connection = dict(model=CANARY, url=f"http://ollama.invalid/{CANARY}", keep_alive=3, keep_alive_unit="minutes")
        self.options = dict.fromkeys((
            "enable_mirostat", "enable_mirostat_eta", "enable_mirostat_tau", "enable_num_ctx",
            "enable_repeat_last_n", "enable_repeat_penalty", "enable_temperature", "enable_seed",
            "enable_tfs_z", "enable_num_predict", "enable_top_k", "enable_top_p", "enable_min_p", "debug",
        ), False)
        self.options.update(enable_stop=True, stop=CANARY)

    def tearDown(self):
        self.assertIs(trace.get_tracer_provider(), self.global_provider)
        self.assertNotIn(CANARY, self.logs.getvalue())
        self.assertNotIn(TRUSTED, self.logs.getvalue())
        self.assertNotIn(REMOTE, self.logs.getvalue())

    def generate(self, images=None):
        return nodes.OllamaGenerateV2().ollama_generate_v2(
            CANARY, CANARY, True, True, "text", connectivity=self.connection, options=self.options, images=images,
        )

    def chat(self, images=None):
        return nodes.OllamaChat().ollama_chat(
            CANARY, CANARY, True, CANARY, "text", connectivity=self.connection, options=self.options, images=images,
        )

    def both_nodes(self, images=None):
        meta = dict(options=self.options, connectivity=self.connection)
        self.assertEqual(self.generate(images), (f"generate {CANARY}", f"thinking {CANARY}", [4, 9], meta))
        self.assertEqual(self.chat(images), (f"chat {CANARY}", f"thinking {CANARY}", meta, CANARY))
        self.assertEqual(nodes.CHAT_SESSIONS[CANARY].messages[-1], {"role": "assistant", "content": f"chat {CANARY}"})

    def assert_safe_spans(self, expected_count):
        self.assertEqual(len(self.exported), expected_count)
        for _, span in self.exported:
            self.assertNotIn(CANARY, span.to_json())
            self.assertFalse(span.attributes["phoenix.content_capture"])
            self.assertEqual(span.attributes["openinference.span.kind"], "LLM")
            self.assertEqual(span.resource.attributes[otel.PROJECT_NAME], "comfyui-ollama")
            self.assertFalse(any(k in span.attributes for k in (
                "llm.invocation_parameters", "llm.model_name", "session.id", "user.id", "metadata",
                "tag.tags", "ollama.url", "ollama.session_key", "comfy.prompt_id", "comfy.node_id", "ollama.done_reason",
            )))
            if span.status.status_code is trace.StatusCode.OK:
                self.assertEqual(span.attributes["llm.token_count.total"], 18)
                self.assertEqual(span.attributes["ollama.total_duration"], 1234)

    def test_tracing_requires_explicit_enablement(self):
        del os.environ["PHOENIX_ENABLED"]
        os.environ.update(PHOENIX_COLLECTOR_ENDPOINT=TRUSTED, PHOENIX_CAPTURE_CONTENT="1")
        self.both_nodes()
        self.register.assert_not_called()
        self.assertEqual(self.exported, [])

    def test_windows_credential_fallback_requires_exact_binding_and_environment_key_wins(self):
        os.environ.update(
            PHOENIX_COLLECTOR_ENDPOINT=TRUSTED,
            PHOENIX_WINDOWS_CREDENTIAL_ENDPOINT=TRUSTED,
            PHOENIX_WINDOWS_CREDENTIAL_SERVICE="fixture-service",
            PHOENIX_WINDOWS_CREDENTIAL_USERNAME="fixture-user",
        )
        lookup = Mock(return_value=CANARY)
        backend = ModuleType("keyring.backends.Windows")
        backend.WinVaultKeyring = Mock(return_value=SimpleNamespace(get_password=lookup))
        with patch.dict(sys.modules, {backend.__name__: backend}), patch.object(nodes.os, "name", "nt"):
            self.assertIsNone(nodes._phoenix_api_key(REMOTE))
            self.assertIsNone(nodes._phoenix_api_key(TRUSTED + "/v1/traces"))
            with patch.dict(os.environ, {"PHOENIX_API_KEY": "fixture-env-key"}):
                self.assertEqual(nodes._phoenix_api_key(TRUSTED), "fixture-env-key")
            backend.WinVaultKeyring.assert_not_called()
            self.assertFalse(nodes._init_phoenix_tracing()[1])
            lookup.assert_called_once_with("fixture-service", "fixture-user")
            self.assertEqual(self.register.call_args.kwargs["api_key"], CANARY)
            lookup.side_effect = RuntimeError(CANARY)
            self.assertIsNone(nodes._phoenix_api_key(TRUSTED))
        lookup.reset_mock()
        with patch.object(nodes.os, "name", "posix"):
            self.assertIsNone(nodes._phoenix_api_key(TRUSTED))
        lookup.assert_not_called()

    def test_no_explicit_endpoint_does_not_register_even_with_discoverable_file(self):
        os.environ.update(PHOENIX_CAPTURE_CONTENT="1", OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=REMOTE)
        cwd = Path.cwd()
        with TemporaryDirectory() as fixture:
            Path(fixture, ".env.phoenix").write_text(f"PHOENIX_COLLECTOR_ENDPOINT={REMOTE}\n")
            try:
                os.chdir(fixture)
                self.both_nodes()
            finally:
                os.chdir(cwd)
        self.register.assert_not_called()
        self.assertEqual(self.exported, [])

    def test_malformed_endpoint_fails_open_without_logging_it(self):
        os.environ.update(PHOENIX_COLLECTOR_ENDPOINT=f"http://{CANARY}@127.0.0.1:4317", PHOENIX_CAPTURE_CONTENT="1")
        self.both_nodes()
        self.register.assert_not_called()
        self.assertEqual(self.exported, [])

    def test_capture_off_by_default_for_explicit_trusted_collector(self):
        os.environ["PHOENIX_COLLECTOR_ENDPOINT"] = TRUSTED
        self.both_nodes()
        os.environ["PHOENIX_CAPTURE_CONTENT"] = "1"
        self.both_nodes()
        self.assert_safe_spans(4)
        self.register.assert_called_once()

    def test_trusted_explicit_opt_in_keeps_real_helper_content(self):
        os.environ.update(OTEL_EXPORTER_OTLP_ENDPOINT=TRUSTED, PHOENIX_CAPTURE_CONTENT="1")
        self.both_nodes()
        self.register.assert_called_once()
        self.assertEqual(self.register.call_args.kwargs["endpoint"], TRUSTED)
        self.assertEqual([s.name for _, s in self.exported], ["comfyui.ollama.generate", "comfyui.ollama.chat"])
        for exporter, span in self.exported:
            self.assertEqual(type(exporter).__name__, "GRPCExporter")
            self.assertEqual(exporter._endpoint, TRUSTED)
            attrs = span.attributes
            self.assertTrue(attrs["phoenix.content_capture"])
            self.assertIn(CANARY, attrs["input.value"])  # Not available in fallback.
            self.assertIn(CANARY, attrs["output.value"])
            self.assertIn(CANARY, attrs["llm.output_messages.0.message.content"])
            self.assertIn(CANARY, attrs["llm.invocation_parameters"])
            self.assertIn(CANARY, attrs["session.id"])
            self.assertEqual(attrs["llm.token_count.total"], 18)

    def test_input_images_and_ambient_session_are_gated_for_both_nodes(self):
        ambient = "fixture-ambient-session"
        arrays = [np.zeros((2, 3, 3)), np.random.default_rng(12).random((640, 640, 3))]
        images = [SimpleNamespace(cpu=lambda a=a: SimpleNamespace(numpy=lambda: a)) for a in arrays]
        image_attr = "llm.input_messages.1.message.contents"
        for endpoint, opt_in, enabled in ((REMOTE, "1", False), (TRUSTED, "0", False), (TRUSTED, "1", True)):
            with self.subTest(content_enabled=enabled, opt_in=opt_in):
                nodes._PHOENIX_TRACING = None
                nodes.CHAT_SESSIONS.clear()
                self.exported.clear()
                os.environ.update(PHOENIX_COLLECTOR_ENDPOINT=endpoint, PHOENIX_CAPTURE_CONTENT=opt_in)
                with using_attributes(session_id=ambient):
                    self.both_nodes(images)
                self.assertEqual(len(self.exported), 2)
                for _, span in self.exported:
                    attrs = span.attributes
                    self.assertEqual(attrs["phoenix.content_capture"], enabled)
                    self.assertEqual(attrs["ollama.image_count"], 2)
                    if not enabled:
                        self.assertNotIn("session.id", attrs)
                        self.assertFalse(any(".message.contents." in k for k in attrs))
                        continue
                    self.assertEqual(attrs["session.id"], ambient)
                    self.assertEqual(attrs[f"{image_attr}.0.message_content.type"], "text")
                    for index, expected in enumerate(("png", "jpeg"), 1):
                        content = f"{image_attr}.{index}.message_content"
                        self.assertEqual(attrs[f"{content}.type"], "image")
                        url = attrs[f"{content}.image.image.url"]
                        prefix, data = url.split(",", 1)
                        self.assertEqual(prefix, f"data:image/{expected};base64")
                        self.assertLessEqual(len(url), 31_000)
                        with Image.open(BytesIO(base64.b64decode(data))) as preview:
                            self.assertEqual(preview.format.lower(), expected)
                            self.assertLessEqual(max(preview.size), 512)

    def test_content_errors_keep_type_without_exporting_message_or_event(self):
        os.environ.update(PHOENIX_COLLECTOR_ENDPOINT=TRUSTED, PHOENIX_CAPTURE_CONTENT="1")
        error = RuntimeError("fixture-exception-body")
        for action in ("generate", "chat"):
            with patch.object(OllamaFixture, action, side_effect=error):
                with self.assertRaises(RuntimeError) as raised:
                    getattr(self, action)()
                self.assertIs(raised.exception, error)
        self.assertEqual(len(self.exported), 2)
        for _, span in self.exported:
            self.assertTrue(span.attributes["phoenix.content_capture"])
            self.assertEqual(span.attributes["exception.type"], "RuntimeError")
            self.assertEqual(span.status.status_code, trace.StatusCode.ERROR)
            self.assertIsNone(span.status.description)
            self.assertFalse(span.events)
            self.assertNotIn(str(error), span.to_json())

    def test_cached_remote_stays_metadata_only_after_environment_flip(self):
        os.environ.update(PHOENIX_COLLECTOR_ENDPOINT=REMOTE, PHOENIX_CAPTURE_CONTENT="0")
        with using_attributes(session_id=CANARY, user_id=CANARY, metadata={"ambient": CANARY}, tags=[CANARY]):
            self.both_nodes()
            os.environ.update(PHOENIX_COLLECTOR_ENDPOINT=TRUSTED, PHOENIX_CAPTURE_CONTENT="1")
            self.both_nodes()
        self.assert_safe_spans(4)
        self.register.assert_called_once()
        self.assertEqual(self.register.call_args.kwargs["endpoint"], REMOTE)
        for exporter, _ in self.exported:
            self.assertEqual(type(exporter).__name__, "HTTPExporter")
            self.assertEqual(exporter._endpoint, REMOTE)
            self.assertIs(exporter, self.exported[0][0])

    def test_metadata_errors_omit_exception_payload_and_still_raise(self):
        os.environ.update(PHOENIX_COLLECTOR_ENDPOINT=REMOTE, PHOENIX_CAPTURE_CONTENT="1")
        error = type(f"{CANARY}Error", (RuntimeError,), {})(CANARY)
        for action in ("generate", "chat"):
            with patch.object(OllamaFixture, action, side_effect=error):
                with self.assertRaises(type(error)) as raised:
                    getattr(self, action)()
                self.assertIs(raised.exception, error)
        self.assert_safe_spans(2)
        for _, span in self.exported:
            self.assertEqual(span.status.status_code, trace.StatusCode.ERROR)
            self.assertIsNone(span.status.description)
            self.assertTrue(span.attributes["error"])
            self.assertFalse(span.events)
            self.assertNotIn("exception.type", span.attributes)
            self.assertNotIn("exception.message", span.attributes)

    def test_metadata_span_respects_ambient_tracing_suppression(self):
        os.environ["PHOENIX_COLLECTOR_ENDPOINT"] = REMOTE
        with otel.suppress_tracing():
            self.both_nodes()
        self.assertEqual(self.exported, [])

    def test_sdk_setup_error_is_not_logged_verbatim_and_fails_open(self):
        os.environ["PHOENIX_COLLECTOR_ENDPOINT"] = REMOTE
        self.register.side_effect = RuntimeError(CANARY)
        self.both_nodes()
        self.register.assert_called_once()
        self.assertEqual(self.exported, [])

    def test_literal_trust_ranges(self):
        for host in ("127.0.0.1", "[::1]", "10.1.2.3", "172.31.2.3", "192.168.2.3", "[fd00::1]"):
            with self.subTest(host=host):
                os.environ["PHOENIX_COLLECTOR_ENDPOINT"] = f"http://{host}:4317"
                self.assertTrue(nodes._phoenix_endpoint()[2])
        for host in ("localhost", "collector.invalid", "100.64.0.1", "169.254.1.1", "192.0.2.1", "[fe80::1]"):
            with self.subTest(host=host):
                os.environ["PHOENIX_COLLECTOR_ENDPOINT"] = f"http://{host}:4317"
                self.assertFalse(nodes._phoenix_endpoint()[2])
        for endpoint in ("", "grpc://127.0.0.1:4317", "http://[::1]suffix:4317", "http://127.0.0.1:99999", "http://10.1.2.3:4317?key=x"):
            with self.subTest(endpoint=endpoint):
                os.environ["PHOENIX_COLLECTOR_ENDPOINT"] = endpoint
                self.assertIsNone(nodes._phoenix_endpoint())
