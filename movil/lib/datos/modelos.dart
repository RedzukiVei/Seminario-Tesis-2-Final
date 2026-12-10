// Versiones de los modelos en el teléfono (RF10, UC-07). La app trae una versión integrada (assets) y puede
// instalar versiones descargadas del servidor. Una versión nueva solo se activa si todos sus archivos llegaron
// completos (SHA-256) y los modelos cargan; si no, se conserva la versión actual.
import 'dart:convert';
import 'dart:io';

import 'package:crypto/crypto.dart';
import 'package:flutter/services.dart';
import 'package:path_provider/path_provider.dart';
import 'package:shared_preferences/shared_preferences.dart';

const archivosModelo = [
  'segmentacion.tflite',
  'segmentacion.json',
  'modelo_color.tflite',
  'modelo_color.json',
  'modelo_color_caracteristicas.tflite',
  'modelo_calibrable.json',
];

class GestorModelos {
  static const _clave = 'version_modelos_activa';
  static const integrada = 'integrada';
  final Directory dir;
  String activa;
  String versionIntegrada;
  GestorModelos._(this.dir, this.activa, this.versionIntegrada);

  static Future<GestorModelos> abrir() async {
    final docs = await getApplicationDocumentsDirectory();
    final dir = Directory('${docs.path}/modelos')..createSync(recursive: true);
    final prefs = await SharedPreferences.getInstance();
    var activa = prefs.getString(_clave) ?? integrada;
    if (activa != integrada && !_completa(Directory('${dir.path}/$activa'))) activa = integrada;
    final vi = (await rootBundle.loadString('assets/modelos/version.txt')).trim();
    return GestorModelos._(dir, activa, vi);
  }

  static bool _completa(Directory d) => archivosModelo.every((n) => File('${d.path}/$n').existsSync());

  /// Versión que se muestra (la integrada se identifica por su número).
  String get versionVisible => activa == integrada ? versionIntegrada : activa;

  Future<Uint8List> leer(String nombre) async {
    if (activa == integrada) {
      final b = await rootBundle.load('assets/modelos/$nombre');
      return b.buffer.asUint8List(b.offsetInBytes, b.lengthInBytes);
    }
    return File('${dir.path}/$activa/$nombre').readAsBytes();
  }

  Future<Map<String, dynamic>> leerJson(String nombre) async =>
      jsonDecode(utf8.decode(await leer(nombre))) as Map<String, dynamic>;

  Directory carpetaTemporal(String version) {
    final d = Directory('${dir.path}/.tmp-$version');
    if (d.existsSync()) d.deleteSync(recursive: true);
    return d..createSync(recursive: true);
  }

  /// Comprueba tamaño y SHA-256 de un archivo descargado contra el manifiesto.
  static bool verificar(File f, Map<String, dynamic> info) {
    final bytes = f.readAsBytesSync();
    return bytes.length == info['bytes'] && sha256.convert(bytes).toString() == info['sha256'];
  }

  /// Convierte la carpeta temporal verificada en la versión activa y guarda la anterior para volver a ella.
  Future<void> activar(String version, Directory tmp) async {
    final destino = Directory('${dir.path}/$version');
    if (destino.existsSync()) destino.deleteSync(recursive: true);
    tmp.renameSync(destino.path);
    final prefs = await SharedPreferences.getInstance();
    await prefs.setString('version_modelos_anterior', activa);
    await prefs.setString(_clave, version);
    activa = version;
    // se conservan solo la versión activa y la anterior
    final anterior = prefs.getString('version_modelos_anterior');
    for (final e in dir.listSync().whereType<Directory>()) {
      final n = e.uri.pathSegments.where((s) => s.isNotEmpty).last;
      if (n != version && n != anterior) e.deleteSync(recursive: true);
    }
  }

  Future<String?> volverAnterior() async {
    final prefs = await SharedPreferences.getInstance();
    final ant = prefs.getString('version_modelos_anterior');
    if (ant == null) return null;
    if (ant != integrada && !_completa(Directory('${dir.path}/$ant'))) return null;
    await prefs.setString(_clave, ant);
    await prefs.setString('version_modelos_anterior', activa);
    activa = ant;
    return versionVisible;
  }
}
