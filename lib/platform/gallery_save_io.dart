import 'dart:typed_data';

import 'package:gal/gal.dart';

/// Saves images to the device gallery. Returns an error message, or null.
Future<String?> saveImageBytes(List<Uint8List> images) async {
  if (images.isEmpty) return null;
  final hasAccess = await Gal.hasAccess();
  if (!hasAccess) {
    final granted = await Gal.requestAccess();
    if (!granted) {
      return 'Cannot save images without gallery access.';
    }
  }
  for (final bytes in images) {
    await Gal.putImageBytes(bytes);
  }
  return null;
}
