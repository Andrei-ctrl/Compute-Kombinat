import 'package:flutter_test/flutter_test.dart';
import 'package:privatelm/startup/storage_startup.dart';

void main() {
  test('a finished open is returned', () async {
    final value = await openStorageOrFail(open: () async => 'ready');
    expect(value, 'ready');
  });

  test('a delayed open is not returned', () async {
    Object? value;
    StorageStartupFailure? failure;
    try {
      value = await openStorageOrFail<String>(
        timeout: const Duration(milliseconds: 30),
        open: () => Future<String>.delayed(
          const Duration(milliseconds: 400),
          () => 'late',
        ),
      );
    } on StorageStartupFailure catch (error) {
      failure = error;
    }
    expect(value, isNull);
    expect(failure, isNotNull);
    expect(failure!.timedOut, isTrue);
  });

  test('a failed open is not returned', () async {
    Object? value;
    StorageStartupFailure? failure;
    try {
      value = await openStorageOrFail<String>(
        open: () async => throw StateError('disk'),
      );
    } on StorageStartupFailure catch (error) {
      failure = error;
    }
    expect(value, isNull);
    expect(failure, isNotNull);
    expect(failure!.timedOut, isFalse);
    expect(failure.cause, isA<StateError>());
  });
}
