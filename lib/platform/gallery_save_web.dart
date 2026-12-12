import 'dart:typed_data';

/// Browsers have no shared gallery. Callers keep the image in the page.
Future<String?> saveImageBytes(List<Uint8List> images) async =>
    'Saving to a gallery is not available in the browser.';
