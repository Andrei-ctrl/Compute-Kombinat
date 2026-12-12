import 'dart:typed_data';

import 'package:share_plus/share_plus.dart';

Future<void> sharePng(Uint8List bytes) async {
  await Share.shareXFiles(
    [
      XFile.fromData(
        bytes,
        mimeType: 'image/png',
        name: 'privatelm.png',
      ),
    ],
    text: 'Generated with PrivateLM',
  );
}
