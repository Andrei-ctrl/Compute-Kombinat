import 'dart:convert';

import 'package:get/get.dart';

import '../core/constants.dart';
import 'credential_backend.dart';
import 'credential_backend_web.dart'
    if (dart.library.io) 'credential_backend_io.dart' as platform_backend;
import 'hive_service.dart';

/// Provider API keys.
///
/// Native builds keep them in the OS keystore and delete the Hive copies.
/// Browser builds keep them in memory for the current tab only: the browser
/// has no OS keystore this app can use, so they are not written to
/// localStorage, IndexedDB, or Hive.
class CredentialStore extends GetxService {
  CredentialStore({CredentialBackend? backend})
      : _backend = backend ?? platform_backend.createCredentialBackend();

  final CredentialBackend _backend;
  final Map<String, String> _cache = {};

  static const profileSecretsKey = 'custom_cloud_profile_secrets';

  static const browserPolicy =
      'In the browser, provider keys stay in memory for this tab only. '
      'They are not saved on disk and are cleared when the tab closes.';

  bool get persists => _backend.persists;

  static const providerKeys = <String>[
    AppConstants.keyOpenaiKey,
    AppConstants.keyAnthropicKey,
    AppConstants.keyGoogleKey,
    AppConstants.keyKimiKey,
    AppConstants.keyStabilityKey,
    AppConstants.keyNvidiaKey,
    AppConstants.keyOpenRouterKey,
    AppConstants.keyDeepSeekKey,
    AppConstants.keyCustomCloudKey,
  ];

  String read(String key) => _cache[key] ?? '';

  List<String> profileSecrets() {
    final raw = _cache[profileSecretsKey];
    if (raw == null || raw.isEmpty) return const [];
    try {
      final decoded = jsonDecode(raw);
      if (decoded is! List) return const [];
      return decoded.map((entry) => entry?.toString() ?? '').toList();
    } catch (_) {
      return const [];
    }
  }

  Future<void> write(String key, String value) async {
    final trimmed = value.trim();
    if (trimmed.isEmpty) {
      _cache.remove(key);
      await _backend.delete(key);
      return;
    }
    await _backend.write(key, trimmed);
    _cache[key] = trimmed;
  }

  Future<void> writeProfileSecrets(List<String> secrets) async {
    await write(profileSecretsKey, jsonEncode(secrets));
  }

  /// Copies legacy Hive secrets into this store, then deletes the Hive copies.
  ///
  /// Hive is cleared only after the backend write succeeds, so a keystore
  /// failure does not drop the only copy.
  Future<void> hydrate(HiveService hive) async {
    for (final key in providerKeys) {
      await _adoptScalar(hive, key, hive.getSetting<String>(key));
    }
    await _adoptProfiles(hive);
  }

  Future<void> _adoptScalar(
    HiveService hive,
    String key,
    String? legacy,
  ) async {
    final current = await _backend.read(key);
    final value = (current != null && current.isNotEmpty)
        ? current
        : (legacy ?? '');
    if (value.isNotEmpty && (current == null || current.isEmpty)) {
      await _backend.write(key, value);
    }
    if (value.isNotEmpty) _cache[key] = value;
    if (legacy != null && legacy.isNotEmpty) {
      await hive.deleteSetting(key);
    }
  }

  Future<void> _adoptProfiles(HiveService hive) async {
    final raw = hive.getSetting<List>(AppConstants.keyCustomCloudProfiles);
    final profiles = raw
            ?.whereType<Map>()
            .map((profile) => profile.map(
                  (key, value) =>
                      MapEntry(key.toString(), value?.toString() ?? ''),
                ))
            .toList() ??
        <Map<String, String>>[];
    final legacySecrets =
        profiles.map((profile) => profile['apiKey'] ?? '').toList();
    final existing = await _backend.read(profileSecretsKey);
    final secrets = (existing != null && existing.isNotEmpty)
        ? _decodeSecrets(existing)
        : legacySecrets;
    if (secrets.isNotEmpty && (existing == null || existing.isEmpty)) {
      final encoded = jsonEncode(secrets);
      await _backend.write(profileSecretsKey, encoded);
      _cache[profileSecretsKey] = encoded;
    } else if (existing != null && existing.isNotEmpty) {
      _cache[profileSecretsKey] = existing;
    }
    final hadSecret =
        profiles.any((profile) => (profile['apiKey'] ?? '').isNotEmpty);
    if (!hadSecret) return;
    final cleaned = profiles
        .map((profile) => {
              'name': profile['name'] ?? '',
              'baseUrl': profile['baseUrl'] ?? '',
              'model': profile['model'] ?? '',
            })
        .toList();
    await hive.setSetting(AppConstants.keyCustomCloudProfiles, cleaned);
  }

  List<String> _decodeSecrets(String raw) {
    try {
      final decoded = jsonDecode(raw);
      if (decoded is! List) return const [];
      return decoded.map((entry) => entry?.toString() ?? '').toList();
    } catch (_) {
      return const [];
    }
  }
}
