import json
import tempfile
import unittest
from pathlib import Path

import windows_worker_agent as agent


class FakeResponse:
    def __init__(self, payload):
        self.payload = json.dumps(payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self):
        return self.payload


class WorkerAgentTests(unittest.TestCase):
    def config(self, pause_file=None):
        return agent.AgentConfig("http://linux:8787", "desktop", "192.168.250.3:50052", "100.120.221.9:50052", "192.168.250.3:50052", pause_file=pause_file)

    def test_register_heartbeat_metrics_use_token(self):
        requests = []
        responses = iter([{"registration_token": "secret"}, {"ok": True}, {"ok": True}])

        def opener(request, timeout):
            requests.append(json.loads(request.data.decode()))
            return FakeResponse(next(responses))

        client = agent.WorkerApiClient(self.config(), opener=opener)
        client.register()
        client.heartbeat("ready")
        client.metrics({"cpu_percent": 1})
        self.assertEqual(client.token, "secret")
        self.assertEqual(requests[1]["registration_token"], "secret")
        self.assertEqual(requests[2]["metrics"]["cpu_percent"], 1)

    def test_pause_file_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            pause = Path(directory) / "pause"
            pause.touch()
            metrics = agent.collect_metrics(self.config(pause))
        self.assertTrue(metrics["paused"])
        self.assertEqual(metrics["memory_reserve_mib"], 4096)

    def test_dry_run_has_no_network_dependency(self):
        config = self.config()
        payload = {"config": config.__dict__, "metrics": agent.collect_metrics(config)}
        self.assertEqual(payload["config"]["device_id"], "desktop")


if __name__ == "__main__":
    unittest.main()
