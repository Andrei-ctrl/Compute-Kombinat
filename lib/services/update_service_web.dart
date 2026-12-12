import 'package:get/get.dart';

import 'update_models.dart';

/// Web builds do not install APKs. The service stays idle so shared settings
/// code can compile.
class UpdateService extends GetxService {
  final currentVersion = ''.obs;
  final availableUpdate = Rxn<AppRelease>();
  final state = UpdateState.idle.obs;
  final progress = 0.0.obs;
  final downloadedBytes = 0.obs;
  final totalBytes = 0.obs;
  final lastError = ''.obs;
  final needsInstallPermission = false.obs;
  final autoCheck = false.obs;
  final lastCheck = Rxn<DateTime>();

  static bool get isSupported => false;

  Future<void> setAutoCheck(bool value) async {}

  Future<void> skipVersion(String version) async {}

  Future<AppRelease?> checkForUpdate({bool manual = false}) async => null;

  Future<void> downloadAndInstall() async {}

  Future<void> cancelDownload() async {}

  void onNativeProgress(
    String filename,
    int downloaded,
    int total,
    String status,
  ) {}

  Future<void> showUpdateSheet([dynamic context]) async {}
}
