import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:get/get.dart';
import 'package:hive/hive.dart';
import 'package:privatelm/core/constants.dart';
import 'package:privatelm/services/app_log_service.dart';
import 'package:privatelm/services/cloud_service.dart';
import 'package:privatelm/services/credential_backend.dart';
import 'package:privatelm/services/credential_store.dart';
import 'package:privatelm/services/hive_service.dart';

String _chunk(String token, {String? finish}) => 'data: ${jsonEncode({
      'choices': [
        {
          'delta': {'content': token},
          'finish_reason': finish,
        }
      ]
    })}\n\n';

String _reasoningChunk(String token) => 'data: ${jsonEncode({
      'choices': [
        {
          'delta': {'reasoning_content': token},
        }
      ]
    })}\n\n';

void main() {
  late Directory dir;
  late HttpServer server;
  late CloudService cloud;
  // What the fake provider streams back for the next request.
  late Future<void> Function(HttpResponse res) respond;

  setUp(() async {
    dir = await Directory.systemTemp.createTemp('cloud_test');
    Hive.init(dir.path);
    final hive = await HiveService().init();
    Get.put(hive);
    Get.put(AppLogService());

    server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
    server.listen((req) async {
      await req.drain<void>();
      req.response.headers.contentType =
          ContentType('text', 'event-stream', charset: 'utf-8');
      await respond(req.response);
    });

    await hive.setSetting(AppConstants.keyCloudProvider, 'custom');
    await hive.setSetting(
        AppConstants.keyCustomCloudBaseUrl, 'http://127.0.0.1:${server.port}');
    await hive.setSetting(AppConstants.keyCustomCloudModel, 'test-model');
    final secrets = CredentialStore(backend: MemoryCredentialBackend());
    await secrets.write(AppConstants.keyCustomCloudKey, 'test-key');
    Get.put(secrets);
    cloud = CloudService();
  });

  tearDown(() async {
    CloudService.streamIdleTimeout = const Duration(seconds: 60);
    await server.close(force: true);
    Get.reset();
    await Hive.deleteFromDisk();
    await dir.delete(recursive: true);
  });

  Future<String> send(List<String> tokens) => cloud.sendMessage(
        messages: [
          {'role': 'user', 'content': 'hi'}
        ],
        onToken: tokens.add,
      );

  test('a complete stream returns the text', () async {
    respond = (res) async {
      res.write(_chunk('Hello '));
      res.write(_chunk('world', finish: 'stop'));
      res.write('data: [DONE]\n\n');
      await res.close();
    };
    final tokens = <String>[];
    expect(await send(tokens), 'Hello world');
    expect(tokens.join(), 'Hello world');
  });

  test('reasoning_content streams separately inside think tags', () async {
    respond = (res) async {
      res.write(_reasoningChunk('Check date. '));
      res.write(_reasoningChunk('Then answer.'));
      res.write(_chunk('Hello!'));
      res.write('data: [DONE]\n\n');
      await res.close();
    };
    final tokens = <String>[];
    expect(await send(tokens), '<think>Check date. Then answer.</think>Hello!');
    expect(tokens.join(), '<think>Check date. Then answer.</think>Hello!');
  });

  test('non-streaming reasoning_content is kept in think tags', () async {
    respond = (res) async {
      res.write(jsonEncode({
        'choices': [
          {
            'message': {
              'role': 'assistant',
              'content': 'Hello!',
              'reasoning_content': 'Check date.',
            }
          }
        ]
      }));
      await res.close();
    };
    expect(
      await cloud.sendMessage(messages: [
        {'role': 'user', 'content': 'hi'}
      ]),
      '<think>Check date.</think>Hello!',
    );
  });

  test('an error event mid-stream is reported, not shown as a reply',
      () async {
    respond = (res) async {
      res.write(_chunk('Partial '));
      res.write('data: ${jsonEncode({
            'error': {'message': 'Rate limit exceeded'}
          })}\n\n');
      await res.close();
    };
    final result = await send([]);
    expect(result, startsWith('Partial'));
    expect(result, contains('Rate limit exceeded'));
  });

  test('an error event before any text is an ERROR', () async {
    respond = (res) async {
      res.write('data: ${jsonEncode({'error': 'upstream failed'})}\n\n');
      await res.close();
    };
    expect(await send([]), startsWith('ERROR:'));
  });

  test('a stream that ends without [DONE] is marked as cut off', () async {
    respond = (res) async {
      res.write(_chunk('Half an answer'));
      await res.close();
    };
    final result = await send([]);
    expect(result, startsWith('Half an answer'));
    expect(result, contains('cut off'));
  });

  test('an empty stream is an ERROR, not a blank reply', () async {
    respond = (res) async {
      res.write('data: [DONE]\n\n');
      await res.close();
    };
    expect(await send([]), startsWith('ERROR:'));
  });

  test('a stalled stream times out instead of hanging', () async {
    CloudService.streamIdleTimeout = const Duration(milliseconds: 300);
    respond = (res) async {
      res.write(_chunk('Start'));
      await res.flush(); // ...then nothing more
      await Future.delayed(const Duration(seconds: 5));
    };
    final result = await send([]).timeout(const Duration(seconds: 3));
    expect(result, startsWith('ERROR:'));
    expect(result, contains("didn't respond in time"));
  });

  test('an error body that never finishes is bounded', () async {
    CloudService.streamIdleTimeout = const Duration(milliseconds: 300);
    respond = (res) async {
      res.statusCode = 500;
      res.write('nope');
      await res.flush();
      await Future.delayed(const Duration(seconds: 5));
    };
    final result = await send([]).timeout(const Duration(seconds: 3));
    expect(result, startsWith('ERROR:'));
  });

  test('cancel() aborts a request that is not streaming', () async {
    respond = (res) async {
      await Future.delayed(const Duration(seconds: 5));
      res.write('{"choices":[{"message":{"content":"late"}}]}');
      await res.close();
    };
    final pending = cloud.sendMessage(
      messages: [
        {'role': 'user', 'content': 'hi'}
      ],
    );
    await Future.delayed(const Duration(milliseconds: 100));
    cloud.cancel();
    expect(await pending.timeout(const Duration(seconds: 2)),
        startsWith('ERROR:'));
  });

  test('cancel() aborts the stream in progress', () async {
    respond = (res) async {
      res.write(_chunk('Start'));
      await res.flush();
      await Future.delayed(const Duration(seconds: 5));
    };
    final pending = send([]);
    await Future.delayed(const Duration(milliseconds: 200));
    cloud.cancel();
    expect(await pending.timeout(const Duration(seconds: 2)),
        startsWith('ERROR:'));
  });
}
