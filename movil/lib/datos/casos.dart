// Registro local CIFRADO de casos (RF07, RNF07), equivalente a src/anemia/registro.py.
// Cada caso es una línea cifrada con AES-256-GCM; la clave se deriva del PIN del establecimiento con PBKDF2-SHA256
// y una sal aleatoria. No se guardan fotos: solo el resultado y los datos mínimos del niño.
import 'dart:convert';
import 'dart:io';
import 'dart:math';

import 'package:cryptography/cryptography.dart';
import 'package:path_provider/path_provider.dart';

class PinIncorrecto implements Exception {}

class AlmacenCasos {
  static const _verificador = 'anemia-caylloma';
  static final _aes = AesGcm.with256bits();
  final Directory dir;
  final SecretKey _clave;
  AlmacenCasos._(this.dir, this._clave);

  File get _casos => File('${dir.path}/casos.enc');
  File get _enviados => File('${dir.path}/sincronizados.txt'); // solo identificadores, sin datos

  static Future<bool> existe() async =>
      File('${(await getApplicationDocumentsDirectory()).path}/casos/sal.bin').existsSync();

  static Future<AlmacenCasos> abrir(String pin) async {
    if (pin.length < 4) throw ArgumentError('El PIN debe tener al menos 4 caracteres.');
    final dir = Directory('${(await getApplicationDocumentsDirectory()).path}/casos')..createSync(recursive: true);
    final fSal = File('${dir.path}/sal.bin');
    final nuevo = !fSal.existsSync();
    if (nuevo) {
      final r = Random.secure();
      fSal.writeAsBytesSync(List.generate(16, (_) => r.nextInt(256)));
    }
    final kdf = Pbkdf2(macAlgorithm: Hmac.sha256(), iterations: 60000, bits: 256);
    final clave = await kdf.deriveKeyFromPassword(password: pin, nonce: fSal.readAsBytesSync());
    final a = AlmacenCasos._(dir, clave);
    final fVer = File('${dir.path}/verificador.enc');
    if (nuevo || !fVer.existsSync()) {
      fVer.writeAsStringSync(await a._cifrar(_verificador));
    } else {
      try {
        if (await a._descifrar(fVer.readAsStringSync().trim()) != _verificador) throw PinIncorrecto();
      } on SecretBoxAuthenticationError {
        throw PinIncorrecto();
      }
    }
    return a;
  }

  Future<String> _cifrar(String texto) async {
    final caja = await _aes.encrypt(utf8.encode(texto), secretKey: _clave);
    return base64Encode(caja.concatenation());
  }

  Future<String> _descifrar(String linea) async {
    final caja = SecretBox.fromConcatenation(base64Decode(linea), nonceLength: 12, macLength: 16);
    return utf8.decode(await _aes.decrypt(caja, secretKey: _clave));
  }

  Future<void> guardar(Map<String, dynamic> caso) async {
    _casos.writeAsStringSync('${await _cifrar(jsonEncode(caso))}\n', mode: FileMode.append, flush: true);
  }

  Future<List<Map<String, dynamic>>> leer() async {
    if (!_casos.existsSync()) return [];
    final out = <Map<String, dynamic>>[];
    for (final l in _casos.readAsLinesSync()) {
      if (l.trim().isEmpty) continue;
      out.add(jsonDecode(await _descifrar(l.trim())) as Map<String, dynamic>);
    }
    return out.reversed.toList();
  }

  Set<String> enviados() =>
      _enviados.existsSync() ? _enviados.readAsLinesSync().where((l) => l.isNotEmpty).toSet() : {};

  void marcarEnviados(Iterable<String> uuids) {
    if (uuids.isEmpty) return;
    _enviados.writeAsStringSync('${uuids.join('\n')}\n', mode: FileMode.append, flush: true);
  }

  Future<List<Map<String, dynamic>>> pendientes() async {
    final e = enviados();
    return (await leer()).where((c) => !e.contains(c['uuid'])).toList();
  }
}
