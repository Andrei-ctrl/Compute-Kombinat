import 'sd_types.dart';

/// Web builds have no native image-generation libraries.
extension BackendNative on Backend {
  bool get isAvailable => this == Backend.cpu;

  String get libraryName => '';
}
