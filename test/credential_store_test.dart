import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:hive/hive.dart';
import 'package:privatelm/core/constants.dart';
import 'package:privatelm/services/credential_backend.dart';
import 'package:privatelm/services/credential_store.dart';
import 'package:privatelm/services/hive_service.dart';

void main() {
  late Directory dir;

  setUp(() async {
    dir = await Directory.systemTemp.createTemp('credential_store_test');
    Hive.init(dir.path);
  });

  tearDown(() async {
    await Hive.deleteFromDisk();
    await dir.delete(recursive: true);
  });

  test('legacy provider keys move out of Hive', () async {
    final hive = await HiveService().init();
    await hive.setSetting(AppConstants.keyOpenRouterKey, 'sk-secret');
    await hive.setSetting(AppConstants.keyCustomCloudProfiles, [
      {
        'name': 'Lab',
        'baseUrl': 'http://127.0.0.1:9',
        'apiKey': 'profile-secret',
        'model': 'local',
      }
    ]);

    final backend = MemoryCredentialBackend(persists: true);
    final store = CredentialStore(backend: backend);
    await store.hydrate(hive);

    expect(store.read(AppConstants.keyOpenRouterKey), 'sk-secret');
    expect(await backend.read(AppConstants.keyOpenRouterKey), 'sk-secret');
    expect(hive.getSetting<String>(AppConstants.keyOpenRouterKey), isNull);
    final stored = hive.getSetting<List>(AppConstants.keyCustomCloudProfiles);
    expect(stored, isNotNull);
    expect((stored!.single as Map).containsKey('apiKey'), isFalse);
    expect(store.profileSecrets(), ['profile-secret']);
  });

  test('a browser store keeps a key only in memory', () async {
    final hive = await HiveService().init();
    final store = CredentialStore(backend: MemoryCredentialBackend());
    expect(store.persists, isFalse);
    await store.write(AppConstants.keyOpenaiKey, 'session-key');
    expect(store.read(AppConstants.keyOpenaiKey), 'session-key');
    expect(hive.getSetting<String>(AppConstants.keyOpenaiKey), isNull);
  });
}
