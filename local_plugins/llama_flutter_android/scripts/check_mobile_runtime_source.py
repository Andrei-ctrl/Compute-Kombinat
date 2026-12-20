#!/usr/bin/env python3
"""Source and metadata guard for the pinned mobile llama.cpp runtime.

Verifies that the Android and iOS vendored llama.cpp trees are synchronized
with the exact pinned upstream tag/commit written in runtime_pin.json, expose
the compiled RPC protocol constants the coordinator expects (12.0.0 for
b13501), preserve the PrivateLM RPC logging/radio patches, and that Android,
iOS, and Dart worker metadata is derived from native constants rather than
hardcoded stale protocol strings.

Run from anywhere:
    python3 local_plugins/llama_flutter_android/scripts/check_mobile_runtime_source.py
    python3 .../check_mobile_runtime_source.py --check
    python3 .../check_mobile_runtime_source.py --json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

PLUGIN_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PLUGIN_DIR.parents[1]
PIN_PATH = PLUGIN_DIR / "scripts" / "runtime_pin.json"
ANDROID_TREE = PLUGIN_DIR / "android" / "src" / "main" / "cpp" / "llama.cpp"
IOS_TREE = PLUGIN_DIR / "ios" / "llama_cpp_src"


class CheckError(RuntimeError):
    pass


def read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        raise CheckError(f"cannot read {path}: {exc}") from exc


def require(condition: bool, message: str) -> None:
    if not condition:
        raise CheckError(message)


def parse_define(text: str, name: str, path: Path) -> int:
    match = re.search(rf"^\s*#\s*define\s+{re.escape(name)}\s+(\d+)\s*$", text, re.MULTILINE)
    require(match is not None, f"{path}: missing numeric #define {name}")
    return int(match.group(1))


def parse_cmake_set_int(text: str, name: str, path: Path) -> int:
    match = re.search(rf"^\s*set\s*\(\s*{re.escape(name)}\s+(\d+)\s*\)", text, re.MULTILINE)
    require(match is not None, f"{path}: missing set({name} <int>)")
    return int(match.group(1))


def parse_cmake_set_str(text: str, name: str, path: Path) -> str:
    match = re.search(rf'^\s*set\s*\(\s*{re.escape(name)}\s+"([^"]+)"\s*\)', text, re.MULTILINE)
    require(match is not None, f"{path}: missing set({name} \"...\")")
    return match.group(1)


def tree_hashes(root: Path) -> dict[str, str]:
    require(root.is_dir(), f"missing source tree {root}")
    hashes: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            rel = path.relative_to(root).as_posix()
            hashes[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    require(bool(hashes), f"source tree {root} is empty")
    return hashes


def check_source_tree(tree: Path, pin: dict) -> dict:
    header = tree / "ggml" / "include" / "ggml-rpc.h"
    head_text = read(header)
    major = parse_define(head_text, "RPC_PROTO_MAJOR_VERSION", header)
    minor = parse_define(head_text, "RPC_PROTO_MINOR_VERSION", header)
    patch = parse_define(head_text, "RPC_PROTO_PATCH_VERSION", header)
    protocol = f"{major}.{minor}.{patch}"
    require(
        protocol == pin["rpc_protocol"] == pin["coordinator_rpc_protocol"],
        f"{header}: RPC protocol {protocol} != pinned/coordinator {pin['rpc_protocol']}",
    )
    require(major == pin["rpc_protocol_major"], f"{header}: unexpected RPC major {major}")
    op_match = re.search(
        r'static_assert\s*\(\s*GGML_OP_COUNT\s*==\s*(\d+)\s*,', head_text
    )
    require(op_match is not None, f"{header}: missing GGML_OP_COUNT static_assert")
    require(
        int(op_match.group(1)) == pin["ggml_op_count"],
        f"{header}: GGML_OP_COUNT {op_match.group(1)} != pinned {pin['ggml_op_count']}",
    )

    top_cmake = tree / "CMakeLists.txt"
    top_text = read(top_cmake)
    llama_version = ".".join(
        str(parse_cmake_set_int(top_text, f"LLAMA_VERSION_{part}", top_cmake))
        for part in ("MAJOR", "MINOR", "PATCH")
    )
    is_dev = bool(re.search(r'option\s*\(\s*LLAMA_BUILD_IS_DEV\s+"[^"]*"\s+ON\s*\)', top_text))
    require(
        llama_version == "1.2.0" and is_dev and pin["llama_version"] == "1.2.0-dev",
        f"{top_cmake}: llama version {llama_version} (dev={is_dev}) != pinned {pin['llama_version']}",
    )
    ggml_cmake = tree / "ggml" / "CMakeLists.txt"
    ggml_text = read(ggml_cmake)
    ggml_version = ".".join(
        str(parse_cmake_set_int(ggml_text, f"GGML_VERSION_{part}", ggml_cmake))
        for part in ("MAJOR", "MINOR", "PATCH")
    )
    require(
        ggml_version == pin["ggml_version"],
        f"{ggml_cmake}: GGML version {ggml_version} != pinned {pin['ggml_version']}",
    )

    transport = read(tree / "ggml" / "src" / "ggml-rpc" / "transport.cpp")
    require(
        "PrivateLM patch: log the client's address" in transport
        and 'LOG_INFO("RPC client connected: %s\\n", ip)' in transport,
        f"{tree}: missing PrivateLM peer-address log patch in transport.cpp",
    )
    require(
        "SO_NET_SERVICE_TYPE" in transport and "NET_SERVICE_TYPE_VO" in transport,
        f"{tree}: missing PrivateLM Apple radio keep-awake patch in transport.cpp",
    )
    rpc_cpp = read(tree / "ggml" / "src" / "ggml-rpc" / "ggml-rpc.cpp")
    require(
        'LOG_INFO("RPC client disconnected\\n")' in rpc_cpp,
        f"{tree}: missing PrivateLM RPC disconnect log in ggml-rpc.cpp",
    )
    return {
        "tree": str(tree),
        "rpc_protocol": protocol,
        "ggml_op_count": int(op_match.group(1)),
        "llama_version": f"{llama_version}-dev" if is_dev else llama_version,
        "ggml_version": ggml_version,
    }


def require_text(path: Path, needles: list[str], label: str) -> str:
    text = read(path)
    for needle in needles:
        require(needle in text, f"{path}: missing {label} guard fragment: {needle!r}")
    return text


def run_checks(pin: dict) -> dict:
    require(pin["engine"] == "llama.cpp", "runtime pin must target llama.cpp")
    require(pin["release"] == "b13501", "runtime pin must be llama.cpp b13501")
    require(
        len(pin["commit"]) == 40 and re.fullmatch(r"[0-9a-f]{40}", pin["commit"]) is not None,
        "runtime pin commit must be a full 40-char git SHA",
    )
    require(
        pin["commit"].startswith(pin["commit_short"]),
        "runtime pin commit_short must be a prefix of commit",
    )
    require(
        pin["commit"] == "76559a2ae2a098a09386e04b0a36d6bce6d0f2d7"
        and pin["commit_short"] == "76559a2ae"
        and int(pin["build_number"]) == 13501,
        "runtime pin has drifted from coordinator b13501 / 76559a2ae",
    )
    require(
        pin["source_archive_url"].endswith("/b13501.tar.gz")
        and len(pin["source_archive_sha256"]) == 64,
        "runtime pin archive URL/SHA256 is incomplete",
    )
    require(
        pin["rpc_protocol"] == "12.0.0" and int(pin["rpc_protocol_major"]) == 12,
        "runtime pin RPC protocol must be 12.0.0",
    )
    require(
        pin["android_runtime_engine"]
        == f"{pin['engine']} b{pin['build_number']}-{pin['commit_short']}",
        "runtime pin android_runtime_engine is inconsistent",
    )
    require(
        pin["ios_runtime_engine"]
        == f"{pin['engine']} b{pin['build_number']}-{pin['commit_short']}",
        "runtime pin ios_runtime_engine is inconsistent",
    )
    require(
        pin["android_supported_backends"] == "cpu,vulkan,rpc"
        and pin["ios_supported_backends"] == "cpu,metal,rpc",
        "runtime pin supported backends do not match the platform build scripts",
    )

    android = check_source_tree(ANDROID_TREE, pin)
    ios = check_source_tree(IOS_TREE, pin)
    android_hashes = tree_hashes(ANDROID_TREE)
    ios_hashes = tree_hashes(IOS_TREE)
    require(
        android_hashes == ios_hashes,
        "Android and iOS vendored llama.cpp trees are not synchronized",
    )

    # Shared Dart coordinator expectation / guard against stale packaged constant.
    constants_path = REPO_ROOT / "lib" / "core" / "constants.dart"
    constants_text = read(constants_path)
    match = re.search(
        r"clusterExpectedRpcProtocol\s*=\s*'([^']+)'", constants_text
    )
    require(match is not None, f"{constants_path}: missing clusterExpectedRpcProtocol")
    require(
        match.group(1) == pin["rpc_protocol"],
        f"{constants_path}: clusterExpectedRpcProtocol {match.group(1)} != pinned {pin['rpc_protocol']}",
    )
    require(
        "clusterPackagedWorkerRpcProtocol" not in constants_text,
        f"{constants_path}: stale clusterPackagedWorkerRpcProtocol literal still present",
    )
    require(
        "clusterUnknownWorkerRpcProtocol" in constants_text,
        f"{constants_path}: missing unknown-protocol fail-closed placeholder",
    )

    # Android build + JNI + Kotlin metadata.
    require_text(
        PLUGIN_DIR / "android" / "CMakeLists.txt",
        [
            f"set(LLAMA_BUILD_NUMBER {pin['build_number']})",
            f'set(LLAMA_BUILD_COMMIT "{pin["commit_short"]}")',
            "LLAMA_JNI_RUNTIME_ENGINE",
            "LLAMA_JNI_VULKAN_ENABLED",
            "LLAMA_JNI_RPC_ENABLED",
        ],
        "Android CMake pin/metadata",
    )
    require_text(
        PLUGIN_DIR / "android" / "build.gradle.kts",
        [
            f"-DLLAMA_BUILD_NUMBER={pin['build_number']}",
            f"-DLLAMA_BUILD_COMMIT={pin['commit_short']}",
            "check_mobile_runtime_source.py",
        ],
        "Android Gradle pin",
    )
    require_text(
        PLUGIN_DIR / "android" / "src" / "main" / "cpp" / "jni_wrapper.cpp",
        [
            '#include "llama.cpp/ggml/include/ggml-rpc.h"',
            "static_assert(RPC_PROTO_MAJOR_VERSION == 12,",
            "nativeRuntimeProtocol",
            "nativeRuntimeVersion",
            "nativeSupportedBackends",
            "RPC_PROTO_MAJOR_VERSION",
            "RPC_PROTO_MINOR_VERSION",
            "RPC_PROTO_PATCH_VERSION",
            "LLAMA_JNI_RUNTIME_ENGINE",
        ],
        "Android native metadata",
    )
    require_text(
        PLUGIN_DIR
        / "android"
        / "src"
        / "main"
        / "kotlin"
        / "com"
        / "write4me"
        / "llama_flutter_android"
        / "ClusterNative.kt",
        [
            "nativeRuntimeProtocol",
            "nativeRuntimeVersion",
            "nativeSupportedBackends",
            "fun runtimeProtocol()",
            "fun runtimeVersion()",
            "fun supportedBackends()",
        ],
        "Kotlin ClusterNative metadata",
    )
    worker_kt = read(
        PLUGIN_DIR
        / "android"
        / "src"
        / "main"
        / "kotlin"
        / "com"
        / "write4me"
        / "llama_flutter_android"
        / "ClusterWorkerService.kt"
    )
    require(
        "const val RPC_PROTOCOL" not in worker_kt,
        "ClusterWorkerService.kt: hardcoded RPC_PROTOCOL constant must stay removed",
    )
    for needle in (
        "fun rpcProtocol(): String = ClusterNative.runtimeProtocol()",
        "fun runtimeVersion(): String = ClusterNative.runtimeVersion()",
        "fun supportedBackends(): String = ClusterNative.supportedBackends()",
        'setAttribute("proto", protocol)',
        'setAttribute("engine", runtimeVersion())',
        'setAttribute("backends", supportedBackends())',
        '.put("runtimeVersion", runtimeVersion())',
        '.put("supportedBackends", supportedBackends())',
    ):
        require(needle in worker_kt, f"ClusterWorkerService.kt: missing {needle!r}")
    require_text(
        PLUGIN_DIR
        / "android"
        / "src"
        / "main"
        / "kotlin"
        / "com"
        / "write4me"
        / "llama_flutter_android"
        / "ClusterChannel.kt",
        [
            '"runtimeVersion" to',
            '"supportedBackends" to',
            '"runtimeVersion" to attrs["engine"]',
            '"supportedBackends" to attrs["backends"]',
        ],
        "Android discovery metadata",
    )

    # iOS build + native + Swift metadata.
    require_text(
        PLUGIN_DIR / "ios" / "Classes" / "LlamaClusterWorker.mm",
        [
            '#include "ggml-rpc.h"',
            "llama_runtime_generated.h",
            "RPC_PROTO_MAJOR_VERSION != 12",
            "rpcProtocolVersion",
            "RPC_PROTO_MAJOR_VERSION, RPC_PROTO_MINOR_VERSION, RPC_PROTO_PATCH_VERSION",
            "LLAMA_MOBILE_RUNTIME_ENGINE",
            "LLAMA_MOBILE_SUPPORTED_BACKENDS",
        ],
        "iOS native metadata",
    )
    require_text(
        PLUGIN_DIR / "ios" / "Classes" / "LlamaClusterWorker.h",
        [
            "+ (NSString*)rpcProtocolVersion;",
            "+ (NSString*)runtimeVersion;",
            "+ (NSString*)supportedBackends;",
        ],
        "iOS worker metadata header",
    )
    swift = read(PLUGIN_DIR / "ios" / "Classes" / "ClusterChannel.swift")
    require(
        not re.search(r"static\s+let\s+rpcProtocol\s*=\s*['\"]", swift),
        "ClusterChannel.swift: hardcoded rpcProtocol literal must stay removed",
    )
    for needle in (
        "LlamaClusterWorker.rpcProtocolVersion()",
        "LlamaClusterWorker.runtimeVersion()",
        "LlamaClusterWorker.supportedBackends()",
        '"runtimeVersion": Self.runtimeVersion',
        '"supportedBackends": Self.supportedBackends',
        '"engine": Data(Self.runtimeVersion.utf8)',
        '"backends": Data(Self.supportedBackends.utf8)',
    ):
        require(needle in swift, f"ClusterChannel.swift: missing {needle!r}")
    ios_script = read(PLUGIN_DIR / "scripts" / "build_llama_ios.sh")
    for needle in (
        f'PIN_RELEASE="{pin["release"]}"',
        f'PIN_BUILD_NUMBER="{pin["build_number"]}"',
        f'PIN_COMMIT="{pin["commit_short"]}"',
        f'-DLLAMA_BUILD_NUMBER="$PIN_BUILD_NUMBER"',
        f'-DLLAMA_BUILD_COMMIT="$PIN_COMMIT"',
        "check_mobile_runtime_source.py",
        "llama_runtime_generated.h",
        f'PIN_BACKENDS="{pin["ios_supported_backends"]}"',
    ):
        require(needle in ios_script, f"build_llama_ios.sh: missing {needle!r}")

    # Dart plugin discovery + mismatch presentation.
    cluster_dart = read(PLUGIN_DIR / "lib" / "src" / "llama_cluster.dart")
    for needle in (
        "runtimeVersion",
        "supportedBackends",
        "m['runtimeVersion']",
        "m['supportedBackends']",
    ):
        require(needle in cluster_dart, f"llama_cluster.dart: missing {needle!r}")
    service_dart = read(REPO_ROOT / "lib" / "services" / "cluster_service.dart")
    for needle in (
        "clusterRpcProtocolMismatchShortLabel",
        "detected · RPC",
        "runtimeVersion: status.runtimeVersion",
        "supportedBackends: status.supportedBackends",
        "'runtime_version':",
        "'supported_backends':",
    ):
        require(needle in service_dart, f"cluster_service.dart: missing {needle!r}")
    view_dart = read(REPO_ROOT / "lib" / "views" / "cluster_view.dart")
    require(
        "clusterRpcProtocolMismatchShortLabel" in view_dart,
        "cluster_view.dart: missing protocol mismatch presentation",
    )

    return {
        "ok": True,
        "pin": pin,
        "android": android,
        "ios": ios,
        "source_files": len(android_hashes),
        "checks": [
            "pinned b13501/76559a2ae metadata",
            "android/ios synchronized source trees",
            "RPC 12.0.0 header + GGML_OP_COUNT 101",
            "PrivateLM peer logging and Apple radio patches",
            "Android CMake/JNI/Kotlin native metadata",
            "iOS build script/native/Swift native metadata",
            "Dart discovery and protocol mismatch UI",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="run all checks (default)")
    parser.add_argument("--json", action="store_true", help="print JSON result")
    parser.add_argument(
        "--archive",
        type=Path,
        help="optional downloaded b13501 tarball to verify against the pinned SHA256",
    )
    args = parser.parse_args(argv)
    try:
        pin = json.loads(read(PIN_PATH))
        if args.archive is not None:
            digest = hashlib.sha256(args.archive.read_bytes()).hexdigest()
            require(
                digest == pin["source_archive_sha256"],
                f"archive SHA256 {digest} != pinned {pin['source_archive_sha256']}",
            )
        result = run_checks(pin)
    except (CheckError, KeyError, json.JSONDecodeError) as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(
            f"OK: mobile runtime source matches {pin['engine']} {pin['release']} "
            f"({pin['commit_short']}), RPC {pin['rpc_protocol']}, "
            f"{result['source_files']} files synchronized across Android/iOS"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
