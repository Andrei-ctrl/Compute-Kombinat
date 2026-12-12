import 'package:flutter/material.dart';

Widget pathImage(String path) {
  if (path.startsWith('blob:') ||
      path.startsWith('http:') ||
      path.startsWith('https:')) {
    return Image.network(
      path,
      fit: BoxFit.cover,
      errorBuilder: (_, __, ___) => const Icon(Icons.broken_image_outlined),
    );
  }
  return const Icon(Icons.broken_image_outlined);
}
