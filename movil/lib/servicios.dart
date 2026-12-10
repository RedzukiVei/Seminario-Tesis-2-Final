// Estado compartido de la app: textos ES/QU, ajustes, modelos, motor y registro de casos.
import 'dart:convert';

import 'package:flutter/services.dart';

import 'datos/casos.dart';
import 'datos/modelos.dart';
import 'datos/sync.dart';
import 'pipeline/motor.dart';

late Servicios S;

class Servicios {
  final Ajustes ajustes;
  final GestorModelos modelos;
  Motor motor;
  final Map<String, Map<String, String>> _textos;
  AlmacenCasos? casos; // se abre con el PIN del establecimiento
  Servicios._(this.ajustes, this.modelos, this.motor, this._textos);

  static Future<Servicios> iniciar() async {
    final textos = <String, Map<String, String>>{'es': {}, 'qu': {}};
    for (final f in ['assets/i18n.json', 'assets/i18n_movil.json']) {
      final j = jsonDecode(await rootBundle.loadString(f)) as Map<String, dynamic>;
      for (final idioma in ['es', 'qu']) {
        final m = j[idioma];
        if (m is Map) textos[idioma]!.addAll(m.map((k, v) => MapEntry(k as String, v.toString())));
      }
    }
    final ajustes = await Ajustes.abrir();
    final modelos = await GestorModelos.abrir();
    Motor motor;
    try {
      motor = await Motor.cargar(modelos);
    } catch (_) {
      // una versión descargada que no carga no debe dejar la app inutilizable: se vuelve a la integrada
      modelos.activa = GestorModelos.integrada;
      motor = await Motor.cargar(modelos);
    }
    return Servicios._(ajustes, modelos, motor, textos);
  }

  /// Texto en el idioma elegido; si falta en quechua se muestra en español (los textos nuevos aún no se traducen).
  String t(String clave) => _textos[ajustes.idioma]?[clave] ?? _textos['es']?[clave] ?? clave;

  Future<void> recargarMotor(GestorModelos g) async {
    final nuevo = await Motor.cargar(g);
    nuevo.verificar();
    final viejo = motor;
    motor = nuevo;
    viejo.cerrar();
  }

  ClienteSync get sync => ClienteSync(ajustes);

  /// Sincronización silenciosa en segundo plano (RF13): si no hay red, se reintenta la próxima vez.
  Future<int> sincronizarEnSilencio() async {
    final c = casos;
    if (c == null || !ajustes.registrado) return 0;
    try {
      return await sync.subirCasos(c);
    } catch (_) {
      return 0;
    }
  }
}
