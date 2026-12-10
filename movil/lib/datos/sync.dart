// Cliente del servidor de sincronización (servidor/servidor_sync.py): RF13 (casos) y UC-07 / RF10 (modelos).
import 'dart:convert';
import 'dart:io';

import 'package:http/http.dart' as http;
import 'package:shared_preferences/shared_preferences.dart';

import '../pipeline/motor.dart';
import 'casos.dart';
import 'modelos.dart';

class Ajustes {
  final SharedPreferences p;
  Ajustes(this.p);
  static Future<Ajustes> abrir() async => Ajustes(await SharedPreferences.getInstance());

  String get servidor => p.getString('servidor') ?? '';
  String? get token => p.getString('token');
  String get dispositivo => p.getString('dispositivo') ?? '';
  String get establecimiento => p.getString('establecimiento') ?? '';
  String get idioma => p.getString('idioma') ?? 'es';
  set idioma(String v) => p.setString('idioma', v);
  bool get registrado => token != null && servidor.isNotEmpty;

  Calibracion? get calibracion {
    final s = p.getString('calibracion');
    return s == null ? null : Calibracion.desdeJson(jsonDecode(s) as Map<String, dynamic>);
  }

  Future<void> guardarCalibracion(Calibracion? c) async =>
      c == null ? p.remove('calibracion') : p.setString('calibracion', jsonEncode(c.aJson()));

  /// El modo administrador se protege con una clave local (se fija la primera vez).
  bool get tieneClaveAdmin => p.containsKey('clave_admin_local');
  Future<void> fijarClaveAdmin(String c) => p.setString('clave_admin_local', _huella(c));
  bool claveAdminValida(String c) => p.getString('clave_admin_local') == _huella(c);
  static String _huella(String c) => base64Encode(utf8.encode('anemia:$c')).split('').reversed.join();
}

class ErrorSync implements Exception {
  final String mensaje;
  ErrorSync(this.mensaje);
  @override
  String toString() => mensaje;
}

class ClienteSync {
  final Ajustes a;
  final Duration espera;
  ClienteSync(this.a, {this.espera = const Duration(seconds: 8)});

  Uri _u(String ruta) => Uri.parse('${a.servidor.replaceAll(RegExp(r'/+$'), '')}$ruta');
  Map<String, String> get _cab => {'Authorization': 'Bearer ${a.token ?? ''}', 'Content-Type': 'application/json'};

  Future<http.Response> _get(String ruta) async {
    try {
      final r = await http.get(_u(ruta), headers: _cab).timeout(espera);
      if (r.statusCode == 401) throw ErrorSync('El servidor no reconoce este teléfono: regístrelo de nuevo.');
      return r;
    } on SocketException {
      throw ErrorSync('Sin conexión con el servidor.');
    } on http.ClientException {
      throw ErrorSync('Sin conexión con el servidor.');
    } on Exception catch (e) {
      if (e is ErrorSync) rethrow;
      throw ErrorSync('Sin conexión con el servidor ($e).');
    }
  }

  Future<http.Response> _post(String ruta, Object cuerpo) async {
    try {
      return await http.post(_u(ruta), headers: _cab, body: jsonEncode(cuerpo)).timeout(espera);
    } on Exception catch (e) {
      throw ErrorSync('Sin conexión con el servidor ($e).');
    }
  }

  Future<void> registrar(String servidor, String dispositivo, String establecimiento, String clave) async {
    await a.p.setString('servidor', servidor.trim());
    final r = await _post('/api/v1/dispositivos/registro', {
      'dispositivo': dispositivo,
      'establecimiento': establecimiento,
      'clave_establecimiento': clave,
    });
    if (r.statusCode != 200) throw ErrorSync('Registro rechazado (${r.statusCode}): revise la clave. ${r.body}');
    await a.p.setString('token', (jsonDecode(r.body) as Map)['token'] as String);
    await a.p.setString('dispositivo', dispositivo);
    await a.p.setString('establecimiento', establecimiento);
  }

  /// RF13: sube los casos pendientes (sin fotos). Devuelve cuántos se enviaron.
  Future<int> subirCasos(AlmacenCasos almacen) async {
    final pend = await almacen.pendientes();
    if (pend.isEmpty) return 0;
    var enviados = 0;
    for (var i = 0; i < pend.length; i += 100) {
      final lote = pend.sublist(i, i + 100 > pend.length ? pend.length : i + 100);
      final r = await _post('/api/v1/casos', {'casos': lote});
      if (r.statusCode != 200) throw ErrorSync('El servidor rechazó los casos (${r.statusCode}).');
      final ok = ((jsonDecode(r.body) as Map)['recibidos'] as List).cast<String>();
      almacen.marcarEnviados(ok);
      enviados += ok.length;
    }
    return enviados;
  }

  Future<Map<String, dynamic>> manifiesto() async {
    final r = await _get('/api/v1/modelos/actual');
    if (r.statusCode != 200) throw ErrorSync('El servidor no tiene modelos publicados.');
    return jsonDecode(r.body) as Map<String, dynamic>;
  }

  /// UC-07 / RF10: descarga, verifica y activa la versión publicada. Si algo falla se conserva la actual.
  Future<String> actualizarModelos(
    GestorModelos g,
    Future<void> Function(GestorModelos) recargar, {
    void Function(String)? progreso,
  }) async {
    final m = await manifiesto();
    final v = m['version'] as String;
    if (v == g.versionVisible) return 'Ya tiene la versión $v.';
    final tmp = g.carpetaTemporal(v);
    try {
      for (final info in (m['archivos'] as List).cast<Map<String, dynamic>>()) {
        final nombre = info['nombre'] as String;
        progreso?.call('Descargando $nombre…');
        final r = await http.get(_u('/api/v1/modelos/$v/$nombre'), headers: _cab).timeout(const Duration(minutes: 3));
        if (r.statusCode != 200) throw ErrorSync('No se pudo descargar $nombre (${r.statusCode}).');
        final f = File('${tmp.path}/$nombre')..writeAsBytesSync(r.bodyBytes, flush: true);
        if (!GestorModelos.verificar(f, info)) throw ErrorSync('$nombre llegó incompleto o alterado (SHA-256).');
      }
      progreso?.call('Verificando que los modelos funcionan…');
      final anterior = g.activa;
      await g.activar(v, tmp);
      try {
        await recargar(g);
      } catch (e) {
        await g.volverAnterior();
        await recargar(g);
        throw ErrorSync('La versión $v no cargó; se volvió a $anterior.');
      }
      await _post('/api/v1/modelos/confirmacion', {'ok': true, 'version': v});
      return 'Modelos actualizados a la versión $v.';
    } catch (e) {
      if (tmp.existsSync()) tmp.deleteSync(recursive: true);
      try {
        await _post('/api/v1/modelos/confirmacion', {'ok': false, 'version': v, 'error': '$e'});
      } catch (_) {}
      if (e is ErrorSync) throw ErrorSync('${e.mensaje} Se conserva la versión ${g.versionVisible}.');
      throw ErrorSync('Falló la actualización ($e). Se conserva la versión ${g.versionVisible}.');
    }
  }

  Future<Calibracion?> bajarCalibracion() async {
    final r = await _get('/api/v1/calibraciones/${Uri.encodeComponent(a.dispositivo)}');
    if (r.statusCode == 404) return null;
    return Calibracion.desdeJson(jsonDecode(r.body) as Map<String, dynamic>);
  }

  Future<void> subirCalibracion(Calibracion c) async {
    final r = await _post('/api/v1/calibraciones', c.aJson());
    if (r.statusCode != 200) throw ErrorSync('El servidor rechazó la calibración (${r.statusCode}).');
  }
}
