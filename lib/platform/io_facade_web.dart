import 'dart:typed_data';

/// Web stand-ins for the `dart:io` types the shared UI and controllers name.
///
/// Calls report an absent file so web paths no-op instead of touching a disk.
class FileSystemEntity {
  FileSystemEntity(this.path);

  final String path;

  Uri get uri => Uri.file(path);

  Future<bool> exists() async => false;

  Future<FileSystemEntity> delete({bool recursive = false}) async => this;

  Future<DateTime> lastModified() async =>
      DateTime.fromMillisecondsSinceEpoch(0);
}

class File extends FileSystemEntity {
  File(super.path);

  bool existsSync() => false;

  void deleteSync({bool recursive = false}) {}

  Future<int> length() async => 0;

  Future<Uint8List> readAsBytes() async => Uint8List(0);

  Future<File> writeAsBytes(
    List<int> bytes, {
    bool flush = false,
    FileMode mode = FileMode.write,
  }) async =>
      this;

  Future<File> rename(String newPath) async => File(newPath);

  Future<RandomAccessFile> open({FileMode mode = FileMode.read}) async =>
      RandomAccessFile();

  Stream<List<int>> openRead([int? start, int? end]) => const Stream.empty();

  IoByteSink openWrite({
    FileMode mode = FileMode.write,
    Encoding encoding = const Utf8Codec(),
  }) =>
      IoByteSink();
}

class Directory extends FileSystemEntity {
  Directory(super.path);

  Stream<FileSystemEntity> list({
    bool recursive = false,
    bool followLinks = true,
  }) =>
      const Stream.empty();
}

class RandomAccessFile {
  Future<int> length() async => 0;

  Future<RandomAccessFile> setPosition(int position) async => this;

  Future<Uint8List> read(int count) async => Uint8List(0);

  Future<void> close() async {}
}

class IoByteSink {
  void add(List<int> data) {}

  Future<void> flush() async {}

  Future<void> close() async {}
}

enum FileMode { read, write, append, writeOnly, writeOnlyAppend }

class Encoding {
  const Encoding();
}

class Utf8Codec implements Encoding {
  const Utf8Codec();
}

class Platform {
  static bool get isAndroid => false;
  static bool get isIOS => false;
  static bool get isMacOS => false;
  static bool get isLinux => false;
  static bool get isWindows => false;
  static bool get isFuchsia => false;
  static String get operatingSystem => 'web';
  static String get operatingSystemVersion => '';
}
