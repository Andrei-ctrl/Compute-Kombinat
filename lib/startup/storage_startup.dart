import 'dart:async';

/// Opens app storage, or fails without handing back a half-initialized service.
class StorageStartupFailure implements Exception {
  StorageStartupFailure({
    required this.message,
    required this.timedOut,
    this.cause,
  });

  final String message;
  final bool timedOut;
  final Object? cause;

  @override
  String toString() => message;
}

/// Waits for [open] to finish.
///
/// A timeout or error throws [StorageStartupFailure] and does not return the
/// in-flight instance. Callers must register storage only with the value this
/// function returns.
Future<T> openStorageOrFail<T>({
  required Future<T> Function() open,
  Duration timeout = const Duration(seconds: 10),
}) async {
  try {
    return await open().timeout(timeout);
  } on TimeoutException catch (error) {
    throw StorageStartupFailure(
      message:
          'Storage took too long to open. Free some space and try again.',
      timedOut: true,
      cause: error,
    );
  } catch (error) {
    if (error is StorageStartupFailure) rethrow;
    throw StorageStartupFailure(
      message: 'Storage could not be opened. Try again.',
      timedOut: false,
      cause: error,
    );
  }
}
