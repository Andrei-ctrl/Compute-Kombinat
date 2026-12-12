import 'dart:ffi';
import 'dart:io';

import 'sd_types.dart';

extension QuantizationNative on QuantizationType {
  int get nativeValue {
    switch (this) {
      case QuantizationType.f32:
        return 0;
      case QuantizationType.f16:
        return 1;
      case QuantizationType.q4_0:
        return 2;
      case QuantizationType.q4_1:
        return 3;
      case QuantizationType.q5_0:
        return 6;
      case QuantizationType.q5_1:
        return 7;
      case QuantizationType.q8_0:
        return 8;
      case QuantizationType.q8_1:
        return 9;
      case QuantizationType.q2_k:
        return 10;
      case QuantizationType.q3_k:
        return 11;
      case QuantizationType.q4_k:
        return 12;
      case QuantizationType.q5_k:
        return 13;
      case QuantizationType.q6_k:
        return 14;
      case QuantizationType.q8_k:
        return 15;
    }
  }
}

extension BackendNative on Backend {
  String get libraryName {
    switch (this) {
      case Backend.cpu:
        return 'libsd_jni.so';
      case Backend.vulkan:
        return 'libsd_jni_vulkan.so';
      case Backend.opencl:
        return 'libsd_jni_opencl.so';
      case Backend.metal:
        return 'libsd_metal.dylib';
    }
  }

  /// True when this backend's native library can be opened.
  bool get isAvailable {
    if (this == Backend.cpu) return true;
    if (!Platform.isAndroid) return false;
    try {
      DynamicLibrary.open(libraryName);
      return true;
    } catch (_) {
      return false;
    }
  }
}
