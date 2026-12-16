# Compute Kombinat

Эта ветка — форк PrivateLM с общим кластером llama.cpp RPC. Дашборд на этом ПК показывает состояние кластера, управляет размещением модели и направляет чат в активный distributed llama-server. Ollama доступен только как явно выбранный backend и не используется как автоматический fallback.

![Compute Kombinat](cluster-dashboard/design.png)

## Как это собрано

Приложение PrivateLM на iPhone может работать как воркер llama.cpp RPC через Tailscale. По умолчанию профиль кластера включает только этот ПК и сервер; телефоны исключены и добавляются только после отдельной проверки. На двух компьютерах `ggml-rpc-server` предоставляет доступные backend-устройства: на этом ПК Vulkan-карта и процессор, на сервере своя карта и процессор. Сборка клиента и воркеров — llama.cpp b11200, протокол 7.0.0.

Исторический снимок Stage A распределения весов (не фиксированная конфигурация текущего запуска):

- этот ПК, 50%: видеокарта 40%, процессор 10%
- сервер, 38%: видеокарта 22.8%, процессор 15.2%
- iPhone, 12%

Внутри каждого компьютера видеокарта получает больше слоёв, чем процессор. Если устройству не хватает памяти, лишнее уходит тем, у кого место ещё есть. На Pascal и Maxwell используется Vulkan.

Чат в дашборде по умолчанию использует активный llama.cpp RPC-кластер, а не локальную Ollama. Ollama можно выбрать отдельно; при сбое кластера автоматического переключения на другой движок нет. В каждый запрос подставляется сегодняшняя дата. Фото отправляется как изображение, PDF и документы — как текст. Под ответом показывается скорость в tokens/s. Иконка справа от часов включает и выключает музыку из папки `music` в корне проекта. Положите туда один файл `.mp3`, `.ogg`, `.wav`, `.m4a` или `.flac`. Текущий трек — 8-bit Soviet March (Red Alert 3), автор [HxBoy9](https://www.youtube.com/@HxBoy9); подробности в `music/README.md`.

## Дашборд

Страница открывается на `http://127.0.0.1:8787` после `python cluster-dashboard/server.py`.

Сверху — Compute Kombinat: машины на связи, память, видеопамять, состояние воркеров и активный профиль. В разделе Model Factory можно проверить устройства, выбрать стратегию распределения и развернуть или выгрузить модель на llama.cpp RPC-кластере. Внизу Radio Room: вложения, сообщение и ответ.

Адреса машин, SSH и пути к llama.cpp лежат в `.env`. Скопируйте `.env.example` и заполните его. Сам `.env` в git не входит.

Для предварительной двухминутной проверки уже работающего и проверенного кластера:

```powershell
python tools\stage_a_plus_sustained.py --smoke --allow-live-inference
```

Этот режим не загружает и не перезапускает сервер; он отправляет запросы только после проверки dashboard status, coordinator identity и фактического размещения. `--smoke --dry-run` выводит план без подключения. Полноценная live-матрица B1–B10 заблокирована без явного адаптера запуска и проверки размещения для каждого оборудования.

### Офлайн-проверка вместимости GGUF

Сначала экспортируйте актуальные пулы из локальной панели:

```powershell
python tools/stage_e_memory_snapshot.py `
  --output "D:\models\diagnostics\memory-pools.json"
```

Сборщик читает только `http://127.0.0.1:8787/api/state`, не опрашивает адреса пулов, не меняет конфигурацию и не загружает модель. Он откажется от отсутствующих или устаревших данных, оценочной свободной памяти и неожиданных/мобильных пулов. Для намеренного включения таких пулов укажите точный адрес через `--select-endpoint HOST:PORT`; `--allow-estimated` отдельно разрешает оценки.

Затем сравните вес локального GGUF с полученным JSON-снимком:

```powershell
python cluster-dashboard/stage_e_preflight.py `
  --gguf "D:\models\Qwen2.5-32B-Instruct-Q4_K_M.gguf" `
  --pools-json "D:\models\diagnostics\memory-pools.json" `
  --context-tokens 2048
```

Preflight остаётся офлайн-командой: он не подключается к устройствам и не загружает модель; скорость остаётся `unknown`, пока не передано реальное измерение.

---

# PrivateLM

[![Live Web App](https://img.shields.io/badge/Live_Demo-Try_Web_App-02569B?style=for-the-badge&logo=flutter&logoColor=white)](https://ai-chat-orailnoor.web.app/)

A production-ready, cross-platform AI chat client built with Flutter. It unifies local on-device LLM inference (Android) with cloud API access, giving users full control over how their models run.

![Image generation tested on Moto G71 (Snapdragon), Oneplus 10r (Mediatek), Pixel 6A (Tensor), Poco F1 (Snapdragon), Samsung s23 (Snapdragon) 4 steps fast](PrivateLM.png)
_Image generation tested on Moto G71 (Snapdragon), Oneplus 10r (Mediatek), Pixel 6A (Tensor), Poco F1 (Snapdragon), Samsung s23 (Snapdragon) 4 steps fast_

![Generated on pixel 6 with 20 step](IMG_2390.png)
_Generated on pixel 6 with 20 step_

---

## What It Does

- **Local Inference on Android** — Download and run GGUF models directly on your phone using GPU-accelerated inference (Vulkan). No internet required after download.
- **Cloud API Fallback** — Seamlessly switch to OpenAI, Anthropic, Google Gemini, or Kimi (Moonshot AI) when you need more power or are on unsupported platforms.
- **Multimodal Chat** — Send text and images in conversations. Vision support works with both local models (Qwen2-VL) and cloud providers.
- **Persistent Sessions** — Chats and settings are stored locally via Hive. Provider API keys are kept in the operating system keystore on native builds, and only in memory for the current tab on the web. Nothing else leaves your device unless you explicitly choose cloud mode or turn on **Send diagnostics** in Settings. Diagnostics are off by default, and reports are redacted before they are sent.
- **Background Services** — Firebase Cloud Messaging integration for push updates and background task handling.
- **Smart Auto-Configuration** — On first launch, the app detects your device's RAM and recommends optimal context size and token limits automatically.
- **Task Management (in development)** — A task view for structured, multi-step AI workflows is being built. It is not available in the app yet.

---

## Technical Architecture

### Stack

- **Framework:** Flutter 3.x (Dart >=3.3.0)
- **State Management:** GetX
- **Local Storage:** Hive
- **Networking:** Dio + `package:http`
- **Background Execution:** `flutter_background_service` + `flutter_local_notifications`
- **Push Notifications:** Firebase Core + Firebase Messaging

### Inference Pipeline

```
┌─────────────────────────────────────────────────────────────┐
│                        UI Layer                              │
│   ChatView / ModelView / ServerView / SettingsView          │
└──────────────────────────┬──────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────┐
│                    Controllers (GetX)                        │
│   ChatController · TaskController · ModelController         │
│   SettingsController · HomeController                       │
└──────────────────────────┬──────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────┐
│                      Services                                │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────┐ │
│  │ InferenceService│  │  CloudService   │  │DownloadSvc  │ │
│  │  (local GGUF)   │  │ (OpenAI/Claude/ │  │ (model dl)  │ │
│  │                 │  │  Gemini/Kimi)   │  │             │ │
│  └─────────────────┘  └─────────────────┘  └─────────────┘ │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────┐ │
│  │  HiveService    │  │ DeviceInfoSvc   │  │ExecutionSvc │ │
│  │  ( persistence) │  │  (RAM/GPU tier) │  │ (bg tasks)  │ │
│  └─────────────────┘  └─────────────────┘  └─────────────┘ │
└─────────────────────────────────────────────────────────────┘
```

### Local Inference (Android)

The app uses `llama_flutter_android`, a custom Flutter plugin wrapping `llama.cpp` for ARM64 devices. At runtime it:

1. **Detects GPU capabilities** via Vulkan to determine offload layers.
2. **Selects thread count** based on device tier (ultra / high / mid / low).
3. **Loads the GGUF model** with progress streaming.
4. **Generates tokens** via `generateChat()` with native chat-template support (ChatML, Llama-3, Gemma, Phi).
5. **Falls back** to manual prompt construction if native templates fail.

Idle detection (5s) and hard timeouts (180s) keep the UX responsive even on underpowered hardware.

The optional Android cluster-lockdown service reports settings that Android blocks. Secure/global
settings may require explicit ADB-granted privileges, and shell-only controls must be provisioned
separately; the app does not claim those controls are active.

### Cloud Inference

`CloudService` normalizes four different API shapes into a single interface:

- **OpenAI** — standard `/v1/chat/completions`
- **Anthropic** — Messages API with separate system param
- **Google Gemini** — `generateContent` with inline image base64
- **Kimi** — OpenAI-compatible endpoint from Moonshot AI

API keys are stored in Hive and never transmitted anywhere except to the provider's endpoint.

### Cross-Platform Abstraction

Local inference is conditionally compiled:

- **Android** → `inference_android.dart` (full llama.cpp engine)
- **Web** → `inference_stub.dart` (cloud-only, local coming soon)
- **iOS** → `inference_android.dart` (full llama.cpp engine via Metal GPU)

The `InferenceService` exposes `supportsLocalInference` so the UI can hide local-model UI on unsupported platforms.

---

## Supported Platforms

| Platform | Local Inference | Cloud APIs | Notes                           |
| -------- | --------------- | ---------- | ------------------------------- |
| Android  | ✅ Yes          | ✅ Yes     | CPU offload via NEON; minSdk 28 |
| iOS      | ✅ Yes          | ✅ Yes     | Metal GPU acceleration          |
| Web      | ❌ No           | ✅ Yes     | Cloud-only (local coming soon)  |

### iOS / iPad (Installation via AltServer)
The iOS/iPad release is distributed as a sideloadable IPA file. Due to the RAM requirements for local models, iPad is the recommended iOS target, but it can be installed on iPhones.

Here is how you can install the app using AltStore and AltServer:

**Prerequisites:**
* Ensure **AltServer** is installed and running on your Mac or Windows PC.
* Your iOS device must be connected to the same Wi-Fi network as your computer, or connected directly via a USB cable.
* You must have **AltStore** successfully installed on your iOS device.

**Installation Steps:**
1. **Download the IPA:** Go to the [Releases](https://github.com/orailnoor/cross-platform-llm-client/releases) page on your iOS device (using Safari) and download the latest `PrivateLM-iOS.zip` package, extract it to get the `.ipa` file.
2. **Open in AltStore:**
   * Locate the extracted `.ipa` file in your device's "Files" app.
   * Tap the **Share** button and select **AltStore** from the list of apps.
   * *Alternatively*, you can open the AltStore app, go to the **My Apps** tab, tap the **"+" (plus)** icon in the top-left corner, and select the downloaded IPA file.
3. **Install:** AltStore will begin installing the app. You may be prompted to enter your Apple ID credentials if this is your first time.
4. **Enable Developer Mode:** On iOS 16 and later, ensure "Developer Mode" is enabled in your device's Settings (`Settings > Privacy & Security > Developer Mode`) to launch the sideloaded app.
5. **Launch:** Once installation is finished, PrivateLM will appear in the **My Apps** tab in AltStore and on your device's home screen!

*Note: Sideloaded apps via AltStore expire after 7 days, but AltStore will attempt to automatically refresh them in the background when connected to the same Wi-Fi as your computer running AltServer.*

---

## Build Configuration

### Prerequisites

- Flutter SDK >=3.3.0
- Android SDK (API 26+)
- JDK 17
- NDK (bundled with Android SDK)

### Android

```bash
flutter pub get
flutter build apk --debug
```

Release APKs require a stable signing key. Copy
`android/key.properties.example` to `android/key.properties`, fill in the
keystore values, and keep both the key and its backup. Android accepts an APK
upgrade only when it is signed with the same key as the installed APK.

```bash
cp android/key.properties.example android/key.properties
flutter build apk --release --split-per-abi
```

Never rotate the signing key between GitHub releases. The per-ABI APKs must
also keep increasing the build number in `pubspec.yaml`.

### iOS

```bash
flutter pub get
cd ios
pod install
flutter build ios
```

### Web

```bash
flutter pub get
flutter build web --release
```

---

## License

MIT — see [LICENSE](./LICENSE) for details.
