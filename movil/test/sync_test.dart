// UC-07 / RF10 / RF13 de punta a punta: el cliente Dart de la app contra el servidor Python real
// (servidor/servidor_sync.py), levantado en un puerto local con un almacén temporal.
import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:path_provider_platform_interface/path_provider_platform_interface.dart';
import 'package:plugin_platform_interface/plugin_platform_interface.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:tamizaje_anemia/datos/casos.dart';
import 'package:tamizaje_anemia/datos/modelos.dart';
import 'package:tamizaje_anemia/datos/sync.dart';
import 'package:tamizaje_anemia/pipeline/motor.dart';

class _Rutas extends PathProviderPlatform with MockPlatformInterfaceMixin {
  final String dir;
  _Rutas(this.dir);
  @override
  Future<String?> getApplicationDocumentsPath() async => dir;
}

final _python = File('../.venv/Scripts/python.exe').existsSync() ? '../.venv/Scripts/python.exe' : 'python';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  HttpOverrides.global = null; // flutter_test simula la red con respuestas 400: aquí se usa la red real
  late Directory tmp;
  late Process servidor;
  late String clave;
  const puerto = 8765;

  setUpAll(() async {
    tmp = Directory.systemTemp.createTempSync('sync_test_');
    final almacen = '${tmp.path}/almacen';
    final pub = await Process.run(_python, [
      '../servidor/servidor_sync.py',
      '--almacen',
      almacen,
      '--publicar',
      '1.3.0',
    ]);
    expect(pub.exitCode, 0, reason: '${pub.stderr}');
    servidor = await Process.start(_python, [
      '../servidor/servidor_sync.py',
      '--almacen',
      almacen,
      '--puerto',
      '$puerto',
    ]);
    clave = (jsonDecode(File('$almacen/config.json').readAsStringSync()) as Map)['clave_establecimiento'] as String;
    for (var i = 0; i < 60; i++) {
      try {
        final r = await HttpClient().getUrl(Uri.parse('http://127.0.0.1:$puerto/api/v1/salud')).then((q) => q.close());
        if (r.statusCode == 200) break;
      } catch (_) {}
      await Future<void>.delayed(const Duration(milliseconds: 500));
    }
    PathProviderPlatform.instance = _Rutas('${tmp.path}/telefono');
    Directory('${tmp.path}/telefono').createSync();
    SharedPreferences.setMockInitialValues({});
  });

  tearDownAll(() {
    servidor.kill();
    try {
      tmp.deleteSync(recursive: true);
    } catch (_) {}
  });

  test('registro, casos sin duplicar, calibración y actualización de modelos', () async {
    final a = await Ajustes.abrir();
    final c = ClienteSync(a);
    await expectLater(
      c.registrar('http://127.0.0.1:$puerto', 'tel-prueba', 'Posta', 'mala'),
      throwsA(isA<ErrorSync>()),
    );
    await c.registrar('http://127.0.0.1:$puerto', 'tel-prueba', 'Posta', clave);
    expect(a.registrado, isTrue);

    // RF13: casos cifrados en el teléfono -> servidor, sin duplicar
    final casos = await AlmacenCasos.abrir('1234');
    for (final u in ['caso-000001', 'caso-000002']) {
      await casos.guardar({
        'uuid': u,
        'fecha': '2026-12-04T10:00:00',
        'codigo': 'N-1',
        'edad_meses': 30,
        'probabilidad': 0.7,
        'umbral': 0.24,
        'riesgo_alto': true,
        'modelo': 'mlp_color:v1.1.0',
      });
    }
    expect(await c.subirCasos(casos), 2);
    expect(await c.subirCasos(casos), 0);
    await expectLater(AlmacenCasos.abrir('9999'), throwsA(isA<PinIncorrecto>()));

    // calibración ida y vuelta
    await c.subirCalibracion(
      Calibracion('tel-prueba', 20, [50, 20, 15, 180, 120, 60], [10, 5, 5, 30, 30, 15], '2026-12-04'),
    );
    expect((await c.bajarCalibracion())!.nFotos, 20);

    // UC-07: la versión integrada es la 1.3.0; el servidor publica la 1.4.0
    final g = await GestorModelos.abrir();
    expect(g.versionVisible, '1.3.0');
    expect(await c.actualizarModelos(g, (_) async {}), contains('Ya tiene'));
    final pub = await Process.run(_python, [
      '../servidor/servidor_sync.py',
      '--almacen',
      '${tmp.path}/almacen',
      '--publicar',
      '1.4.0',
    ]);
    expect(pub.exitCode, 0);
    final m = await c.actualizarModelos(g, (_) async {});
    expect(m, contains('1.4.0'));
    expect(g.activa, '1.4.0');
    for (final n in archivosModelo) {
      expect(File('${g.dir.path}/1.4.0/$n').existsSync(), isTrue);
    }

    // flujo alterno: si la versión nueva no carga se vuelve a la anterior
    final pub2 = await Process.run(_python, [
      '../servidor/servidor_sync.py',
      '--almacen',
      '${tmp.path}/almacen',
      '--publicar',
      '1.5.0',
    ]);
    expect(pub2.exitCode, 0);
    await expectLater(
      c.actualizarModelos(g, (gg) async => gg.activa == '1.5.0' ? throw StateError('no carga') : null),
      throwsA(isA<ErrorSync>()),
    );
    expect(g.activa, '1.4.0');
  }, timeout: const Timeout(Duration(minutes: 3)));

  test('sin conexión se conserva la versión actual', () async {
    final a = await Ajustes.abrir();
    await a.p.setString('servidor', 'http://127.0.0.1:1');
    final g = await GestorModelos.abrir();
    final antes = g.versionVisible;
    await expectLater(
      ClienteSync(a, espera: const Duration(seconds: 2)).actualizarModelos(g, (_) async {}),
      throwsA(isA<ErrorSync>()),
    );
    expect(g.versionVisible, antes);
  });
}
