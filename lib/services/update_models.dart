/// A published GitHub release and the APK chosen for this device.
class AppRelease {
  final String version;
  final String name;
  final String notes;
  final String pageUrl;
  final DateTime? publishedAt;
  final String? apkName;
  final String? apkUrl;
  final int apkSize;

  const AppRelease({
    required this.version,
    required this.name,
    required this.notes,
    required this.pageUrl,
    this.publishedAt,
    this.apkName,
    this.apkUrl,
    this.apkSize = 0,
  });
}

enum UpdateState { idle, checking, downloading, installing, error }
