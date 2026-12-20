# Phase 3 — mobile RPC 12 compatibility (llama.cpp b13501)

Date: 2026-12-20

## Outcome

- **Source is synchronized and pinned.** Both mobile vendored llama.cpp trees now
  contain exact upstream **ggml-org/llama.cpp tag `b13501`** (commit
  `76559a2ae2a098a09386e04b0a36d6bce6d0f2d7`, verified via GitHub API; tag
  resolves to that commit). Downloaded archive:
  `https://github.com/ggml-org/llama.cpp/archive/refs/tags/b13501.tar.gz`,
  SHA256 `0c2f677bdce38e2340f84956064c241b821cb6381bb2b2dbbdf23f4b715fd02d`.
- **Protocol constant is real, not hand-edited.** The synced
  `ggml/include/ggml-rpc.h` defines `RPC_PROTO_MAJOR_VERSION 12`,
  `RPC_PROTO_MINOR_VERSION 0`, `RPC_PROTO_PATCH_VERSION 0`;
  `GGML_OP_COUNT == 101`; llama.cpp `1.2.0-dev`; GGML `1.3.0`.
- **Android and iOS trees are identical** (2434 files each, 55 MB each). The
  previous stale iOS tree (RPC 4.0.0) was replaced by the same b13501 source as
  Android. Upstream's full 215 MB tree was pruned to the same subset the
  Android/iOS builds use (`cmake`, `CMakeLists.txt`, `CMakePresets.json`,
  `common`, `ggml`, `include`, `LICENSE`, `src`, `vendor`, `tools/mtmd` only).
- **PrivateLM patches were preserved on b13501:** the upstream refactor moved
  accept/log code, so the patches were re-applied in
  `ggml/src/ggml-rpc/transport.cpp` (`RPC client connected: <ip>` on non-Windows
  accept, and Apple `SO_NET_SERVICE_TYPE=NET_SERVICE_TYPE_VO` for the iPad/iPhone
  Wi-Fi radio) and `ggml/src/ggml-rpc/ggml-rpc.cpp`
  (`RPC client disconnected` through `LOG_INFO`/ggml logger, since stdout is
  lost on Android).
- **No APK or IPA was built.** Mobile toolchains are absent on this host (see
  blockers below). The repository source now targets RPC 12, but existing
  installed/old APKs still run the old RPC 7 binary until rebuilt with a real
  mobile toolchain and hardware-qualified. Phones remain candidate-only
  (`target=false`) pending qualification.

## Toolchain verification (host blockers)

Checked with `which`/filesystem inspection on this Linux host:

Missing: `flutter`, `dart`, Android SDK/NDK tools (`adb`, `sdkmanager`, `java`,
`javac`), system `cmake`, `ninja`, `clang`, macOS/Xcode (`xcodebuild`,
`libtool`), CocoaPods. No Android Gradle wrapper JAR or cached Flutter/Dart
pub cache is present either. Present: `python3`, `git`, `g++`. A temporary
CMake 3.31.6 was downloaded only into `/tmp/opencode` for a host-side source
build check; it is not a mobile toolchain.

Feasible verification performed:

- `python3 local_plugins/llama_flutter_android/scripts/check_mobile_runtime_source.py --check`
  → OK; both trees synchronized, RPC `12.0.0`, 2434 files.
- `python3 -m unittest local_plugins/llama_flutter_android/scripts/test_check_mobile_runtime_source.py -v`
  → 4 tests OK (pass case plus wrong protocol/coordinator/commit rejection).
- Host-only CMake configure + build of the pruned b13501 tree on Linux/x86_64
  (CPU + RPC + mtmd, `LLAMA_BUILD_NUMBER=13501`,
  `LLAMA_BUILD_COMMIT=76559a2ae`) succeeded for targets `ggml-rpc`, `mtmd`,
  `llama`. This validates the source subset/CMake graph, **not** the Android
  NDK/JNI wrapper or Apple/Metal/iOS build.
- No Dart/Flutter tests could be executed (no Flutter/Dart SDK); Dart tests were
  updated for source consistency only.

## Changes made

### Shared native runtime and build scripts
- `local_plugins/llama_flutter_android/android/src/main/cpp/llama.cpp/**` —
  synchronized to b13501 subset (new/deleted/updated upstream files).
- `local_plugins/llama_flutter_android/ios/llama_cpp_src/**` — synchronized to
  the exact same b13501 tree, removing the stale RPC 4.0.0 copy.
- `local_plugins/llama_flutter_android/android/CMakeLists.txt` — pinned
  `LLAMA_BUILD_NUMBER=13501` / `LLAMA_BUILD_COMMIT=76559a2ae` defaults; compile
  definitions `LLAMA_JNI_RUNTIME_ENGINE`, `LLAMA_JNI_VULKAN_ENABLED`,
  `LLAMA_JNI_RPC_ENABLED` derived from actual build options.
- `local_plugins/llama_flutter_android/android/build.gradle.kts` — passes pinned
  build number/commit to CMake and references the source guard.
- `local_plugins/llama_flutter_android/scripts/build_llama_ios.sh` — pins
  b13501/13501/76559a2ae, runs the source guard, passes pinned build metadata to
  CMake, and writes generated
  `ios/llama_ios/include/llama_runtime_generated.h` containing engine/backends
  metadata (not committed; generated with the archive).
- `local_plugins/llama_flutter_android/scripts/runtime_pin.json` — exact
  upstream pin, archive SHA256, versions, protocol, and platform metadata.
- `local_plugins/llama_flutter_android/scripts/check_mobile_runtime_source.py`
  and `scripts/test_check_mobile_runtime_source.py` — source/build/metadata
  guard and tests (detects stale protocol, unsynchronized trees, missing patches,
  hardcoded protocol literals, missing advertisement fields).

### Compiled/native runtime metadata and discovery
- Android `jni_wrapper.cpp`: includes `ggml-rpc.h`, compile-time static guard
  `RPC_PROTO_MAJOR_VERSION == 12`, and JNI getters
  `nativeRuntimeProtocol()`, `nativeRuntimeVersion()`,
  `nativeSupportedBackends()` (protocol from header macros, engine from compile
  definition, backends from actual compiled flags).
- Android `ClusterNative.kt`, `ClusterWorkerService.kt`, `ClusterChannel.kt`:
  removed hardcoded `RPC_PROTOCOL = "7.0.0"` / `rpc7`; status JSON, mDNS TXT
  (`v` legacy `rpc12`, `proto=12.0.0`, `engine=llama.cpp b13501-76559a2ae`,
  `backends=cpu,vulkan,rpc`), and discovery maps read native getters.
- iOS `LlamaClusterWorker.mm/.h` and `ClusterChannel.swift`: added compile-time
  RPC major 12 guard and native methods returning protocol from `ggml-rpc.h`,
  engine/backends from generated header (or `unknown` if absent); Swift reads
  those values, advertises `proto`/`engine`/`backends` and exposes them in
  worker status. No hardcoded Swift protocol literal remains.
- Dart plugin `llama_flutter_android/lib/src/llama_cluster.dart`: carries
  `runtimeVersion` and `supportedBackends` through discovery/status models.
- Dart app `lib/core/constants.dart`, `lib/services/cluster_service.dart`,
  `lib/views/cluster_view.dart`:
  - removed stale packaged `7.0.0` fallback; unreported metadata uses
    `clusterUnknownWorkerRpcProtocol = 'unknown'` and fails compatibility
    closed;
  - telemetry payload capabilities include `runtime_version` and
    `supported_backends` alongside protocol fields;
  - added `clusterRpcProtocolMismatchShortLabel(...)` producing e.g.
    `RPC 7.0.0 detected · RPC 12.0.0 required`, shown as a red notice on the
    worker screen and in master worker lists;
  - worker UI shows runtime version / RPC / backends when reported.
- `test/cluster_telemetry_test.dart` updated for native metadata fields,
  unknown-protocol fail-closed behavior, short mismatch label, and discovery map
  preservation (Dart tests not runnable here without Flutter).
- `local_plugins/llama_flutter_android/README.md` and
  `ios/llama_ios/README.md` updated to pinned b13501/RPC 12 and build guard.

No backend/dashboard files were edited; no commits/pushes/deployments/services
were changed.

## Remaining build and device steps

### Android APK (blocked here: no Flutter/Dart/JDK/Android SDK/NDK/Ninja/glslc)

Prerequisites on the build host:
- Flutter 3.24+ with Dart 3.3+; JDK 17.
- Android SDK platform 35, build-tools, NDK r27+ (16 KB page support), Gradle
  wrapper (AGP 9.3.1 / Kotlin 2.4.20 per plugin Gradle files), CMake 3.22.1 and
  Ninja supplied by Android Gradle.
- A recent `glslc` (`brew install shaderc` or Vulkan SDK) for the Vulkan
  backend; the plugin CMake fetches pinned Vulkan headers but warns if only the
  older NDK `glslc` is found.
- Release signing: `android/key.properties` (keyAlias/keyPassword/storeFile/
  storePassword); debug builds use debug signing. Never publish a debug-signed
  release APK.

Commands (from repo root):
```bash
python3 local_plugins/llama_flutter_android/scripts/check_mobile_runtime_source.py --check
flutter pub get
flutter test
flutter build apk --release --split-per-abi
# or universal APK (matches tools/copy_apk_mtp.ps1):
# flutter build apk --release
```
Expected artifacts:
- `build/app/outputs/flutter-apk/app-arm64-v8a-release.apk`
- `build/app/outputs/flutter-apk/app-armeabi-v7a-release.apk`
  (32-bit has CPU only: no RPC; use arm64 for cluster workers)
- universal build: `build/app/outputs/flutter-apk/app-release.apk`

Install/verify on a test device (S23/S10 or another arm64 Android):
```bash
adb install -r build/app/outputs/flutter-apk/app-arm64-v8a-release.apk
# Open PrivateLM -> Phone cluster -> Worker, then observe:
adb logcat -s ClusterWorker LlamaJNI | grep -Ei "RPC|protocol|Worker|Starting RPC server"
# Expect "Starting RPC server v12.0.0" and no RPC mismatch.
# Confirm mDNS TXT from a Linux/macOS peer (proto=12.0.0, engine=..., backends=...):
avahi-browse -rt _privatelm._tcp    # or: dns-sd -L "PrivateLM ..." _privatelm._tcp
```
Also confirm UI shows engine `llama.cpp b13501-76559a2ae · RPC 12.0.0 ·
cpu,vulkan,rpc`, and on the b13501 coordinator:
```bash
llama-cli --rpc <phone-lan-ip>:50052 --list-devices
```
Then run the existing qualification harness with explicit hardware opt-ins
(`tools/qualify_mobile.py` probe/live gates); keep `target=false` until the
controlled join and measurement gates pass. Do not promote from source tests
alone.

### iOS IPA (blocked here: Linux, no Xcode/macOS/libtool/CocoaPods)

Prerequisites on a macOS host: Xcode with iOS device support and signing for
the app bundle, CMake (`brew install cmake`), Ninja (`brew install ninja`),
`python3`, Flutter/CocoaPods.

Commands:
```bash
python3 local_plugins/llama_flutter_android/scripts/check_mobile_runtime_source.py --check
local_plugins/llama_flutter_android/scripts/build_llama_ios.sh
flutter pub get
(cd ios && pod install)
flutter build ios --release --no-codesign   # compile/link check
# or with signing configured:
flutter build ipa --release
```
Expected outputs:
- `local_plugins/llama_flutter_android/ios/llama_ios/lib/libllama_ios.a`
- `local_plugins/llama_flutter_android/ios/llama_ios/include/*.h` including
  generated `llama_runtime_generated.h`
- `build/ios/iphoneos/Runner.app` (or `build/ios/ipa/*.ipa` for IPA export)

Install via Xcode/TestFlight, open Phone cluster -> Worker, and verify Bonjour
TXT contains `proto=12.0.0`, `engine=llama.cpp b13501-76559a2ae`, `backends=cpu,metal,rpc`
and coordinator `llama-cli --rpc <iphone-ip>:50052 --list-devices` succeeds.
iOS remains unverified until a real device qualification run; background/screen
off behavior still needs device validation.

## Remaining risks / notes

- Old installed APKs/IPAs continue to advertise RPC 7.0.0 and will be rejected by
  a b13501 coordinator; the UI will show `RPC 7.0.0 detected · RPC 12.0.0 required`
  once rebuilt with this code.
- Android JNI wrapper was only header/source-audited against b13501; an actual
  NDK compile is still required (upstream b13501 marks old `llama_batch_init`/
  `llama_batch_free`/`llama_decode` wrappers deprecated but still present, so
  expect warnings, not guaranteed failure). iOS static build and Metal linking
  also still require a real Xcode build.
- `build_llama_ios.sh` generates the metadata header at build time; until it is
  run on a Mac, iOS compilation will report `unknown` for engine/backends (though
  RPC protocol still comes from `ggml-rpc.h`). Run the script before `pod install`
  / Xcode build as documented.
