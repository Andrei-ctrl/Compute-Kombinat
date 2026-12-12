import 'dart:typed_data';

import 'dart:io';

import 'package:path_provider/path_provider.dart';
import 'package:share_plus/share_plus.dart';

Future<void> sharePng(Uint8List bytes) async {
  final tempDir = await getTemporaryDirectory();
  final fileName = 'privatelm_${DateTime.now().millisecondsSinceEpoch}.png';
  final file = File('${tempDir.path}/$fileName');
  await file.writeAsBytes(bytes);
  await Share.shareXFiles(
    [XFile(file.path)],
    text: 'Generated with PrivateLM',
  );
}
