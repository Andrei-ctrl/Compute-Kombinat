/// A place that can hold a secret.
///
/// [persists] is true only for storage that survives a process restart, such
/// as the OS keystore. The browser implementation is memory for the tab.
abstract class CredentialBackend {
  bool get persists;

  Future<String?> read(String key);

  Future<void> write(String key, String value);

  Future<void> delete(String key);
}

/// Process-memory backend used on the web and in tests.
class MemoryCredentialBackend implements CredentialBackend {
  MemoryCredentialBackend({this.persists = false});

  @override
  final bool persists;

  final Map<String, String> _values = {};

  @override
  Future<String?> read(String key) async => _values[key];

  @override
  Future<void> write(String key, String value) async {
    _values[key] = value;
  }

  @override
  Future<void> delete(String key) async {
    _values.remove(key);
  }
}
