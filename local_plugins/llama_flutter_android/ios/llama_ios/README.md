# llama.cpp for iOS (prebuilt)

`llama_flutter_android.podspec` links llama.cpp as one static library built
from the same pinned source tree as the Android build
(`android/src/main/cpp/llama.cpp`, upstream tag `b13501`, commit
`76559a2ae2a098a09386e04b0a36d6bce6d0f2d7`), so both platforms run the same
engine and speak the same phone-cluster (RPC protocol 12.0.0) protocol:

- `lib/libllama_ios.a` — llama + ggml with CPU, Metal and RPC
- `include/` — `llama.h`, `ggml*.h`, `gguf.h`, and generated
  `llama_runtime_generated.h` (pinned engine metadata advertised by the app)

## Building

These files aren't committed. Build them before the first iOS build, and again
after updating llama.cpp:

```bash
local_plugins/llama_flutter_android/scripts/build_llama_ios.sh
```

Needs Xcode, CMake (`brew install cmake`) and Ninja (`brew install ninja`), plus `python3` for the source
guard that runs first and verifies `scripts/runtime_pin.json`, both vendored
trees and the coordinator's required RPC protocol 12.0.0. Device (arm64) only.
The build passes the pinned `LLAMA_BUILD_NUMBER=13501` and
`LLAMA_BUILD_COMMIT=76559a2ae` so native metadata never reports `unknown` for
a correctly built archive.
