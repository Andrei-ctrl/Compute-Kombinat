import 'package:flutter_secure_storage/flutter_secure_storage.dart';

import 'credential_backend.dart';

CredentialBackend createCredentialBackend() => SecureCredentialBackend();

/// OS keystore: Keychain, EncryptedSharedPreferences, or the platform equivalent.
class SecureCredentialBackend implements CredentialBackend {
  SecureCredentialBackend({FlutterSecureStorage? storage})
      : _storage = storage ?? const FlutterSecureStorage();

  final FlutterSecureStorage _storage;

  @override
  bool get persists => true;

  @override
  Future<String?> read(String key) => _storage.read(key: key);

  @override
  Future<void> write(String key, String value) =>
      _storage.write(key: key, value: value);

  @override
  Future<void> delete(String key) => _storage.delete(key: key);
}
