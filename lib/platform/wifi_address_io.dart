import 'dart:io';

/// IPv4 address of the Wi-Fi interface (Android `wlan*`, iOS `en0`).
Future<String?> localWifiAddress() async {
  final interfaces =
      await NetworkInterface.list(type: InternetAddressType.IPv4);
  final wifi =
      interfaces.where((i) => i.name.startsWith('wlan') || i.name == 'en0');
  if (wifi.isEmpty || wifi.first.addresses.isEmpty) return null;
  return wifi.first.addresses.first.address;
}
