import unittest

import server
from worker_registry import WorkerRegistry


class WorkerApiTests(unittest.TestCase):
    def setUp(self):
        server.WORKER_REGISTRY = WorkerRegistry()

    def _handler(self, path):
        handler = object.__new__(server.Handler)
        handler.path = path
        handler.responses = []
        handler._send = lambda code, payload, content_type: handler.responses.append((code, payload, content_type))
        return handler

    def test_register_and_authenticated_heartbeat(self):
        register = self._handler("/api/v1/workers/register")
        register._worker_route({
            "device_id": "worker-1",
            "platform": "linux",
            "endpoints": {"lan": "192.168.250.14:50053"},
        })
        code, payload, _ = register.responses[0]
        self.assertEqual(code, 201)
        token = payload["registration_token"]

        heartbeat = self._handler("/api/v1/workers/worker-1/heartbeat")
        heartbeat._worker_route({"registration_token": token, "state": "ready"})
        self.assertEqual(heartbeat.responses[0][0], 200)

        denied = self._handler("/api/v1/workers/worker-1/heartbeat")
        denied._worker_route({"registration_token": "wrong"})
        self.assertEqual(denied.responses[0][0], 401)

    def test_metrics_and_unregister_require_token(self):
        register = self._handler("/api/v1/workers/register")
        register._worker_route({"device_id": "worker-2", "rpc_endpoint": "10.0.0.2:50052"})
        token = register.responses[0][1]["registration_token"]
        metrics = self._handler("/api/v1/workers/worker-2/metrics")
        metrics._worker_route({"registration_token": token, "metrics": {"cpu_percent": 12}})
        self.assertEqual(metrics.responses[0][0], 200)
        unregister = self._handler("/api/v1/workers/worker-2/unregister")
        unregister._worker_route({"registration_token": token})
        self.assertEqual(unregister.responses[0][0], 200)


if __name__ == "__main__":
    unittest.main()
