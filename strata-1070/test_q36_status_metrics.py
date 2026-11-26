import json
import threading
import time
import unittest
import urllib.request
from collections import deque
from types import SimpleNamespace
from http.server import ThreadingHTTPServer

import q36_openai_server as server


class StatusMetricsTest(unittest.TestCase):
    def setUp(self):
        self.old_engine, self.old_chat, self.old_cfg = server.ENGINE, server.CHAT, server.CFG
        server.CHAT = SimpleNamespace(name="qwen36", ctx=94208)
        server.CFG = SimpleNamespace(ctx=94208)
        engine = server.Engine.__new__(server.Engine)
        engine.model = "/model.gguf"
        engine.info = {"version": "0.1.69"}
        engine.started_at = time.time() - 12
        engine.metrics_lock = threading.Lock()
        engine.live = None
        engine.last_request_at = time.time() - 2
        engine.last_timings = {"prompt_ms": 125, "gen_ms": 900}
        engine.totals = {
            "requests": 1, "prompt_tokens": 12, "reused": 0, "output_tokens": 8,
            "prompt_ms": 125, "decode_ms": 900, "since": engine.started_at,
        }
        engine.requests = deque([{
            "id": "q36-1", "time": engine.last_request_at, "finish": "stop",
            "prompt_tokens": 12, "output_tokens": 8, "reused": None,
            "prompt_ms": 125, "decode_ms": 900, "decode_tok_s": 8.9, "duration_s": 1.1,
        }], maxlen=100)
        engine.generation = 1
        engine.p = SimpleNamespace(poll=lambda: None)
        server.ENGINE = engine
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join()
        server.ENGINE, server.CHAT, server.CFG = self.old_engine, self.old_chat, self.old_cfg

    def get_json(self, path):
        with urllib.request.urlopen("http://127.0.0.1:%d%s" % (self.httpd.server_port, path)) as response:
            return json.loads(response.read())

    def test_status_identifies_strata_and_reports_native_context(self):
        status = self.get_json("/v1/status")
        self.assertEqual(status["service"], "strata")
        self.assertEqual(status["model"], "qwen36")
        self.assertEqual(status["context"]["native"], 94208)
        self.assertEqual(status["engine"], "0.1.69")
        self.assertTrue(status["loaded"])

    def test_metrics_use_measured_request_data_and_leave_unavailable_hardware_empty(self):
        metrics = self.get_json("/metrics")
        self.assertEqual(metrics["engine"]["max_context"], 94208)
        self.assertEqual(metrics["live"]["state"], "idle")
        self.assertEqual(metrics["requests"][0]["output_tokens"], 8)
        self.assertEqual(metrics["totals"]["prompt_tokens"], 12)
        self.assertEqual(metrics["hardware"], {})
        self.assertEqual(metrics["history"], {})

    def test_completed_requests_are_counted_with_engine_timings(self):
        server.ENGINE._record_request(
            "q36-2", time.time(), time.perf_counter() - 1, [1, 2, 3], [4, 5],
            "stop", {"prompt_ms": "200", "gen_ms": "500"},
        )
        metrics = server.ENGINE.metrics_snapshot()
        self.assertEqual(metrics["totals"]["requests"], 2)
        self.assertEqual(metrics["totals"]["prompt_tokens"], 15)
        self.assertEqual(metrics["totals"]["output_tokens"], 10)
        self.assertEqual(metrics["requests"][0]["prompt_tokens"], 3)
        self.assertEqual(metrics["requests"][0]["decode_tok_s"], 4)


if __name__ == "__main__":
    unittest.main()
