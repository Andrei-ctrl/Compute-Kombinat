#!/usr/bin/env python3
"""Operator-owned, explicitly configured benchmark preparation adapter.

This adapter deliberately implements no host discovery and supplies no launch
arguments or binary/device defaults.  Every lifecycle command must be supplied
as an argument array in the cell's ``settings`` object:

``snapshot_command``, ``prepare_command``, ``observe_command`` and
``restore_command``.

Each command may contain these placeholders: ``{host}``, ``{binary}``,
``{devices}`` (JSON array), ``{devices_csv}``, ``{matrix_id}``,
``{settings}`` (JSON object), ``{workload}``, ``{original_state}``, and
``{device_0}`` through ``{device_N}``.  Command dictionaries with ``argv`` or
``command`` keys are also accepted.  There is intentionally no shell or shell
interpolation.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Iterable, Mapping


class PreparationAdapterError(ValueError):
    """A lifecycle operation cannot be established or verified."""


def _required_string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PreparationAdapterError(f"{field} must be a non-empty string")
    if value != value.strip():
        raise PreparationAdapterError(f"{field} must not have leading or trailing whitespace")
    return value


def _ordered_devices(value: Any, field: str) -> list[str]:
    if not isinstance(value, list) or not value:
        raise PreparationAdapterError(f"{field} must be a non-empty array")
    result = [
        _required_string(device, f"{field}[{index}]")
        for index, device in enumerate(value)
    ]
    if len(set(result)) != len(result):
        raise PreparationAdapterError(f"{field} must not contain duplicates")
    return result


def _validate_endpoint(endpoint: Any) -> str:
    if not isinstance(endpoint, str) or not endpoint.strip():
        raise PreparationAdapterError("network_endpoints entries must be non-empty strings")
    endpoint = endpoint.strip()
    host, separator, raw_port = endpoint.rpartition(":")
    if not separator or not host or not raw_port.isdigit() or any(ch.isspace() for ch in endpoint):
        raise PreparationAdapterError(
            f"network_endpoints entry {endpoint!r} must be an explicit host:port"
        )
    port = int(raw_port)
    if port < 1 or port > 65535:
        raise PreparationAdapterError(
            f"network_endpoints entry {endpoint!r} has an invalid port"
        )
    return endpoint


class BenchmarkPreparationAdapter:
    """Strict snapshot/prepare/observe/restore lifecycle implementation."""

    def __init__(self, runner: Callable[..., Any] | None = None) -> None:
        # Store no process state and perform no subprocess/device action here.
        self._runner = runner

    def _validate_cell(self, cfg: Any, workload: dict[str, Any], cell: Any) -> dict[str, Any]:
        del workload
        if not isinstance(cell, dict):
            raise PreparationAdapterError(f"{cfg.id} operator values must be an object")
        required = {"host", "binary", "devices", "settings"}
        if set(cell) != required:
            missing = sorted(required - set(cell))
            extra = sorted(set(cell) - required)
            details = []
            if missing:
                details.append("missing " + ", ".join(missing))
            if extra:
                details.append("unexpected " + ", ".join(extra))
            raise PreparationAdapterError(
                f"{cfg.id} operator values must have exactly host, binary, devices, settings"
                + (f" ({'; '.join(details)})" if details else "")
            )
        host = _required_string(cell["host"], f"{cfg.id}.host")
        binary = _required_string(cell["binary"], f"{cfg.id}.binary")
        devices = _ordered_devices(cell["devices"], f"{cfg.id}.devices")
        settings = cell["settings"]
        if not isinstance(settings, dict):
            raise PreparationAdapterError(f"{cfg.id}.settings must be an object")
        return {
            "host": host,
            "binary": binary,
            "devices": devices,
            "settings": settings,
        }

    @staticmethod
    def _operation_command(
        settings: Mapping[str, Any], operation: str
    ) -> list[str] | None:
        keys = (
            f"{operation}_command",
            f"{operation}_argv",
        )
        value: Any = None
        for key in keys:
            if key in settings:
                value = settings[key]
                break
        if value is None and operation in settings:
            value = settings[operation]

        if value is None:
            nested = settings.get("lifecycle")
            if isinstance(nested, dict):
                value = nested.get(operation)

        if value is None:
            return None
        if isinstance(value, dict):
            for key in ("argv", "command", "args"):
                if key in value:
                    value = value[key]
                    break
            else:
                raise PreparationAdapterError(
                    f"{operation} command dictionary must contain argv, command, or args"
                )
        if not isinstance(value, list) or not value:
            raise PreparationAdapterError(
                f"{operation} command must be a non-empty argument array"
            )
        if any(not isinstance(arg, str) or not arg for arg in value):
            raise PreparationAdapterError(
                f"{operation} command arguments must be non-empty strings"
            )
        return list(value)

    @staticmethod
    def _json(value: Any) -> str:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    def _expand_command(
        self,
        command: Iterable[str],
        cfg: Any,
        workload: Mapping[str, Any],
        operator: Mapping[str, Any],
        original_state: Any = None,
    ) -> list[str]:
        devices = operator["devices"]
        replacements = {
            "{host}": operator["host"],
            "{binary}": operator["binary"],
            "{devices}": self._json(devices),
            "{devices_csv}": ",".join(devices),
            "{matrix_id}": cfg.id,
            "{settings}": self._json(operator["settings"]),
            "{workload}": self._json(dict(workload)),
            "{original_state}": self._json(original_state),
        }
        for index, device in enumerate(devices):
            replacements[f"{{device_{index}}}"] = device

        expanded: list[str] = []
        for arg in command:
            if arg in replacements:
                expanded.append(replacements[arg])
                continue
            value = arg
            for placeholder, replacement in replacements.items():
                value = value.replace(placeholder, replacement)
            if "{" in value and "}" in value:
                # A command argument using an unknown placeholder is never guessed.
                raise PreparationAdapterError(
                    f"{cfg.id} command argument contains an unknown placeholder: {arg!r}"
                )
            expanded.append(value)
        return expanded

    def _run(self, argv: list[str]) -> Any:
        runner = self._runner
        if runner is None:
            import subprocess as subprocess_module
            runner = subprocess_module.run
        return runner(argv, capture_output=True, text=True)

    @staticmethod
    def _run_output(result: Any) -> Any:
        if isinstance(result, dict):
            return result
        if hasattr(result, "returncode") and int(getattr(result, "returncode")) != 0:
            stderr = getattr(result, "stderr", "")
            raise PreparationAdapterError(
                f"lifecycle command failed (exit {result.returncode})"
                + (f": {stderr}" if stderr else "")
            )
        stdout = getattr(result, "stdout", None)
        if isinstance(result, tuple) and len(result) == 2:
            stdout = result[1]
        if not isinstance(stdout, str):
            raise PreparationAdapterError("lifecycle command did not return text JSON")
        if not stdout.strip():
            raise PreparationAdapterError("lifecycle command returned no JSON")
        try:
            return json.loads(stdout)
        except json.JSONDecodeError as exc:
            raise PreparationAdapterError(
                f"lifecycle command returned invalid JSON: {exc}"
            ) from exc

    def _execute(
        self,
        operation: str,
        cfg: Any,
        workload: Mapping[str, Any],
        operator: Mapping[str, Any],
        original_state: Any = None,
    ) -> Any:
        command = self._operation_command(operator["settings"], operation)
        if command is None:
            raise PreparationAdapterError(
                f"{cfg.id} missing explicit settings.{operation}_command"
            )
        argv = self._expand_command(command, cfg, workload, operator, original_state)
        return self._run_output(self._run(argv))

    def snapshot(
        self, cfg: Any, workload: dict[str, Any], cell: dict[str, Any]
    ) -> dict[str, Any]:
        operator = self._validate_cell(cfg, workload, cell)
        self._restore_operator = (operator, dict(cell))
        state = self._execute("snapshot", cfg, workload, operator)
        if not isinstance(state, dict):
            raise PreparationAdapterError(
                f"{cfg.id} snapshot command must return a JSON object"
            )
        self._validate_snapshot_baseline(cfg, state)
        return state

    def observe(
        self, cfg: Any, workload: dict[str, Any], cell: dict[str, Any]
    ) -> dict[str, Any]:
        observed = self.observe_raw(cfg, workload, cell)

        try:
            expected_configuration = {
                **cfg.runtime_config(),
                "operator": cell,
            }
        except AttributeError as exc:
            raise PreparationAdapterError(
                f"{cfg.id} benchmark matrix configuration is unavailable"
            ) from exc

        if observed.get("configuration") != expected_configuration:
            raise PreparationAdapterError(
                f"{cfg.id} observed configuration does not exactly match the requested configuration"
            )
        if observed.get("ready") is not True:
            raise PreparationAdapterError(f"{cfg.id} coordinator/workers are not ready")
        if observed.get("placement_match") is not True:
            raise PreparationAdapterError(
                f"{cfg.id} observed allocation does not match the requested placement"
            )
        allocation = observed.get("actual_layer_alloc")
        if not isinstance(allocation, dict) or not allocation:
            raise PreparationAdapterError(
                f"{cfg.id} did not report an observed layer/device allocation"
            )
        if getattr(cfg, "use_rpc", False):
            endpoints = observed.get("network_endpoints")
            if not isinstance(endpoints, list) or not endpoints:
                raise PreparationAdapterError(
                    f"{cfg.id} RPC configuration requires ordered active network_endpoints"
                )
            checked = [_validate_endpoint(endpoint) for endpoint in endpoints]
            if len(set(checked)) != len(checked):
                raise PreparationAdapterError(
                    f"{cfg.id} network_endpoints must not contain duplicates"
                )
            observed["network_endpoints"] = checked
        return observed

    def observe_raw(
        self, cfg: Any, workload: dict[str, Any], cell: dict[str, Any]
    ) -> dict[str, Any]:
        """Return raw post-action observation without comparing to a B-cell expectation."""
        operator = self._validate_cell(cfg, workload, cell)
        observed = self._execute("observe", cfg, workload, operator)
        if not isinstance(observed, dict):
            raise PreparationAdapterError(
                f"{cfg.id} observe command must return a JSON object"
            )
        return observed

    def _validate_snapshot_baseline(
        self, cfg: Any, baseline: Mapping[str, Any]
    ) -> None:
        if not isinstance(baseline.get("configuration"), dict):
            raise PreparationAdapterError(
                f"{cfg.id} snapshot lacks explicit original configuration"
            )
        if baseline.get("ready") is not True:
            raise PreparationAdapterError(
                f"{cfg.id} snapshot lacks readiness evidence"
            )
        if baseline.get("placement_match") is not True:
            raise PreparationAdapterError(
                f"{cfg.id} snapshot lacks placement-match evidence"
            )
        allocation = baseline.get("actual_layer_alloc")
        if not isinstance(allocation, dict) or not allocation:
            raise PreparationAdapterError(
                f"{cfg.id} snapshot lacks actual layer/device allocation evidence"
            )

        configuration = baseline["configuration"]
        if configuration.get("use_rpc") is True:
            endpoints = baseline.get("network_endpoints")
            if not isinstance(endpoints, list) or not endpoints:
                raise PreparationAdapterError(
                    f"{cfg.id} RPC snapshot lacks ordered active network_endpoints"
                )
            checked = [_validate_endpoint(endpoint) for endpoint in endpoints]
            if len(set(checked)) != len(checked):
                raise PreparationAdapterError(
                    f"{cfg.id} RPC snapshot network_endpoints must not contain duplicates"
                )

    def restore(
        self, cfg: Any, workload: dict[str, Any], original_state: Any
    ) -> None:
        if not isinstance(original_state, dict):
            raise PreparationAdapterError(f"{cfg.id} original-state snapshot must be an object")
        self._validate_snapshot_baseline(cfg, original_state)
        if not hasattr(self, "_restore_operator"):
            raise PreparationAdapterError(
                f"{cfg.id} restore requires operator values from the prepared cell"
            )

        operator, cell = self._restore_operator
        result = self._execute(
            "restore", cfg, workload, operator, original_state=original_state
        )
        if result is not None and not isinstance(result, dict):
            raise PreparationAdapterError(
                f"{cfg.id} restore command must return a JSON object or no output"
            )

        observed = self.observe_raw(cfg, workload, cell)
        if not self._restored_observation_matches(original_state, observed):
            raise PreparationAdapterError(
                f"{cfg.id} restored state does not match the original observed state"
            )

    @staticmethod
    def _restored_observation_matches(original: Mapping[str, Any], observed: Mapping[str, Any]) -> bool:
        for key in ("configuration", "ready", "placement_match", "actual_layer_alloc"):
            if key not in observed or original[key] != observed[key]:
                return False
        if "network_endpoints" in original:
            if "network_endpoints" not in observed:
                return False
            if original["network_endpoints"] != observed["network_endpoints"]:
                return False
        return True

    def prepare(
        self,
        cfg: Any,
        workload: dict[str, Any],
        cell: dict[str, Any],
        original_state: Any,
    ) -> None:
        operator = self._validate_cell(cfg, workload, cell)
        if not isinstance(original_state, dict):
            raise PreparationAdapterError(f"{cfg.id} original-state snapshot must be an object")
        self._restore_operator = (operator, dict(cell))
        result = self._execute(
            "prepare", cfg, workload, operator, original_state=original_state
        )
        if result is not None and not isinstance(result, dict):
            raise PreparationAdapterError(
                f"{cfg.id} prepare command must return a JSON object or no output"
            )


def factory() -> BenchmarkPreparationAdapter:
    """Existing bench_matrix module:factory entry point."""
    return BenchmarkPreparationAdapter()


def create_adapter(runner: Callable[..., Any] | None = None) -> BenchmarkPreparationAdapter:
    return BenchmarkPreparationAdapter(runner=runner)
