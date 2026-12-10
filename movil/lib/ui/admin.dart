// Modo administrador (ACT-004): servidor, sincronización, actualización de modelos (UC-07), calibración del
// dispositivo y prueba de rendimiento en el teléfono (CP-18 / RNF01).
import 'dart:io';
import 'dart:math' as math;

import 'package:flutter/services.dart';
import 'package:image_picker/image_picker.dart';
import 'package:material_ui/material_ui.dart';

import '../pipeline/motor.dart';
import '../servicios.dart';
import 'comun.dart';

class Administracion extends StatefulWidget {
  const Administracion({super.key});
  @override
  State<Administracion> createState() => _AdministracionState();
}

class _AdministracionState extends State<Administracion> {
  bool desbloqueado = false;
  String? estado;
  bool ocupado = false;
  final servidor = TextEditingController(
    text: S.ajustes.servidor.isEmpty ? 'http://192.168.1.10:8000' : S.ajustes.servidor,
  );
  final dispositivo = TextEditingController(text: S.ajustes.dispositivo);
  final establecimiento = TextEditingController(text: S.ajustes.establecimiento);
  final claveEst = TextEditingController();
  String? informeRendimiento;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addPostFrameCallback((_) => _pedirClave());
  }

  Future<void> _pedirClave() async {
    final nueva = !S.ajustes.tieneClaveAdmin;
    final c = TextEditingController();
    final ok = await showDialog<bool>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: Text(nueva ? 'Crear clave de administrador' : 'Clave de administrador'),
        content: TextField(
          controller: c,
          obscureText: true,
          decoration: const InputDecoration(labelText: 'Clave'),
        ),
        actions: [
          TextButton(onPressed: () => Navigator.pop(ctx, false), child: Text(S.t('cancelar'))),
          FilledButton(onPressed: () => Navigator.pop(ctx, true), child: const Text('Entrar')),
        ],
      ),
    );
    if (ok != true || c.text.length < 4) {
      if (mounted) Navigator.pop(context);
      return;
    }
    if (nueva) {
      await S.ajustes.fijarClaveAdmin(c.text);
    } else if (!S.ajustes.claveAdminValida(c.text)) {
      if (mounted) {
        avisar(context, 'Clave incorrecta.');
        Navigator.pop(context);
      }
      return;
    }
    setState(() => desbloqueado = true);
  }

  Future<void> _tarea(Future<String> Function() f) async {
    setState(() {
      ocupado = true;
      estado = 'Trabajando…';
    });
    try {
      final m = await f();
      if (mounted) setState(() => estado = m);
    } catch (e) {
      if (mounted) setState(() => estado = '$e');
    }
    if (mounted) setState(() => ocupado = false);
  }

  // ---------------------------------------------------------------- acciones
  Future<String> _registrar() async {
    await S.sync.registrar(servidor.text, dispositivo.text.trim(), establecimiento.text.trim(), claveEst.text.trim());
    return 'Teléfono registrado en ${S.ajustes.servidor}.';
  }

  Future<String> _subirCasos() async {
    if (!await asegurarCasos(context)) return 'Cancelado.';
    final n = await S.sync.subirCasos(S.casos!);
    return 'Casos enviados: $n.';
  }

  Future<String> _actualizar() => S.sync.actualizarModelos(
    S.modelos,
    S.recargarMotor,
    progreso: (p) => mounted ? setState(() => estado = p) : null,
  );

  Future<String> _volver() async {
    final v = await S.modelos.volverAnterior();
    if (v == null) return 'No hay una versión anterior guardada.';
    await S.recargarMotor(S.modelos);
    return 'Se volvió a la versión $v.';
  }

  Future<String> _bajarCalibracion() async {
    final c = await S.sync.bajarCalibracion();
    if (c == null) return 'El servidor no tiene calibración para «${S.ajustes.dispositivo}».';
    await S.ajustes.guardarCalibracion(c);
    return 'Calibración descargada (${c.nFotos} fotos, ${c.fecha}).';
  }

  /// Calibración sin hemoglobina: media y desviación de las 6 características de ≥ 20 fotos de este teléfono.
  Future<String> _calibrar() async {
    final fotos = await ImagePicker().pickMultiImage(maxWidth: 1600, maxHeight: 1600, imageQuality: 95);
    if (fotos.isEmpty) return 'Sin fotos.';
    final feats = <List<double>>[];
    var descartadas = 0;
    for (var i = 0; i < fotos.length; i++) {
      if (mounted) setState(() => estado = 'Procesando foto ${i + 1} de ${fotos.length}…');
      final f = await S.motor.caracteristicasDeFoto(await fotos[i].readAsBytes());
      if (f == null) {
        descartadas++;
      } else {
        feats.add(f);
      }
    }
    if (feats.length < 10) {
      return 'Solo ${feats.length} fotos válidas ($descartadas descartadas): se necesitan al menos 10; se recomiendan 20.';
    }
    final media = List.generate(6, (j) => feats.map((f) => f[j]).reduce((a, b) => a + b) / feats.length);
    final de = List.generate(6, (j) {
      final s = feats.map((f) => math.pow(f[j] - media[j], 2)).reduce((a, b) => a + b);
      return math.sqrt(s / (feats.length - 1));
    });
    if (de.any((d) => d <= 1e-6)) return 'Las fotos son demasiado parecidas: use fotos de niños distintos.';
    final nombre = S.ajustes.dispositivo.isEmpty ? 'este-telefono' : S.ajustes.dispositivo;
    final c = Calibracion(nombre, feats.length, media, de, DateTime.now().toIso8601String().substring(0, 10));
    await S.ajustes.guardarCalibracion(c);
    var extra = '';
    if (S.ajustes.registrado) {
      try {
        await S.sync.subirCalibracion(c);
        extra = ' y se envió al servidor';
      } catch (e) {
        extra = ' (no se pudo enviar: $e)';
      }
    }
    final aviso = feats.length < 20 ? ' Menos de 20 fotos: calibración poco estable.' : '';
    return 'Calibración guardada con ${feats.length} fotos ($descartadas descartadas)$extra.$aviso';
  }

  /// CP-18: analiza la foto de ejemplo 11 veces (la primera calienta los modelos y no se cuenta) y una explicación.
  Future<String> _rendimiento() async {
    final b = await rootBundle.load('assets/ejemplo/ojo_ejemplo.jpg');
    final bytes = b.buffer.asUint8List(b.offsetInBytes, b.lengthInBytes);
    final etapas = <String, List<double>>{};
    Resultado? ultimo;
    for (var i = 0; i < 11; i++) {
      if (mounted) setState(() => estado = 'Corrida ${i + 1} de 11…');
      final r = await S.motor.analizar(bytes);
      if (i == 0) continue;
      ultimo = r;
      for (final e in r.tiemposMs.entries) {
        etapas.putIfAbsent(e.key, () => []).add(e.value);
      }
      etapas.putIfAbsent('total', () => []).add(r.totalMs);
    }
    final lime = Stopwatch()..start();
    if (ultimo != null && ultimo.ok) await S.motor.explicar(ultimo);
    final msLime = lime.elapsedMicroseconds / 1000;
    String fila(String k, List<double> v) {
      final s = [...v]..sort();
      final media = v.reduce((a, b) => a + b) / v.length;
      final p95 = s[math.min(s.length - 1, (0.95 * (s.length - 1)).ceil())];
      return '$k: media ${media.toStringAsFixed(0)} ms · p95 ${p95.toStringAsFixed(0)} ms';
    }

    final informe = [
      'CP-18 – Prueba de rendimiento (10 corridas, foto 1600 px)',
      'Fecha: ${DateTime.now().toIso8601String().substring(0, 16)}',
      'Sistema: ${Platform.operatingSystem} ${Platform.operatingSystemVersion}',
      'Núcleos: ${Platform.numberOfProcessors} · Modelos: ${S.modelos.versionVisible}',
      for (final e in etapas.entries) fila(e.key, e.value),
      'Explicación LIME (200 muestras): ${msLime.toStringAsFixed(0)} ms',
      'Resultado del ejemplo: ${ultimo?.ok == true ? ultimo!.probabilidad!.toStringAsFixed(3) : ultimo?.motivo}',
      'RNF01 (< 3 s sin explicación): ${(etapas['total']!.reduce(math.max) < 3000) ? 'cumple' : 'NO cumple'}',
    ].join('\n');
    if (mounted) setState(() => informeRendimiento = informe);
    return 'Prueba terminada.';
  }

  // ---------------------------------------------------------------- pantalla
  @override
  Widget build(BuildContext context) {
    final cal = S.ajustes.calibracion;
    return Scaffold(
      appBar: AppBar(title: Text(S.t('administracion'))),
      body: !desbloqueado
          ? const SizedBox.shrink()
          : AbsorbPointer(
              absorbing: ocupado,
              child: ListView(
                padding: const EdgeInsets.only(bottom: 24),
                children: [
                  if (estado != null)
                    Card(
                      margin: const EdgeInsets.all(16),
                      child: ListTile(
                        leading: ocupado ? const CircularProgressIndicator() : const Icon(Icons.info_outline),
                        title: Text(estado!),
                      ),
                    ),
                  Seccion('Servidor de sincronización', [
                    Text(
                      S.ajustes.registrado
                          ? 'Registrado como «${S.ajustes.dispositivo}» en ${S.ajustes.servidor}'
                          : 'Sin registrar: los casos se guardan en el teléfono hasta que haya servidor.',
                    ),
                    TextField(
                      controller: servidor,
                      decoration: const InputDecoration(labelText: 'Dirección (http://IP:8000)'),
                    ),
                    TextField(
                      controller: dispositivo,
                      decoration: const InputDecoration(labelText: 'Nombre del teléfono'),
                    ),
                    TextField(
                      controller: establecimiento,
                      decoration: const InputDecoration(labelText: 'Establecimiento'),
                    ),
                    TextField(
                      controller: claveEst,
                      decoration: const InputDecoration(labelText: 'Clave de establecimiento (la muestra el servidor)'),
                    ),
                    const SizedBox(height: 8),
                    FilledButton(onPressed: () => _tarea(_registrar), child: const Text('Registrar teléfono')),
                    const SizedBox(height: 8),
                    OutlinedButton.icon(
                      icon: const Icon(Icons.sync),
                      onPressed: S.ajustes.registrado ? () => _tarea(_subirCasos) : null,
                      label: const Text('Enviar casos pendientes'),
                    ),
                  ]),
                  Seccion('Modelos (UC-07)', [
                    Text(
                      'Versión activa: ${S.modelos.versionVisible}'
                      '${S.modelos.activa == 'integrada' ? ' (integrada en la app)' : ' (descargada)'}',
                    ),
                    const SizedBox(height: 8),
                    FilledButton.icon(
                      icon: const Icon(Icons.system_update),
                      onPressed: S.ajustes.registrado ? () => _tarea(_actualizar) : null,
                      label: const Text('Buscar y aplicar actualización'),
                    ),
                    TextButton(onPressed: () => _tarea(_volver), child: const Text('Volver a la versión anterior')),
                  ]),
                  Seccion('Calibración de la cámara', [
                    Text(
                      cal == null
                          ? 'Sin calibrar: el umbral solo vale para fotos como las del entrenamiento.'
                          : 'Calibrado: ${cal.dispositivo}, ${cal.nFotos} fotos (${cal.fecha}).',
                    ),
                    const SizedBox(height: 8),
                    FilledButton(onPressed: () => _tarea(_calibrar), child: const Text('Calibrar con ≥ 20 fotos')),
                    OutlinedButton(
                      onPressed: S.ajustes.registrado ? () => _tarea(_bajarCalibracion) : null,
                      child: const Text('Descargar calibración del servidor'),
                    ),
                    if (cal != null)
                      TextButton(
                        onPressed: () async {
                          await S.ajustes.guardarCalibracion(null);
                          setState(() => estado = 'Calibración quitada.');
                        },
                        child: const Text('Quitar calibración'),
                      ),
                  ]),
                  Seccion('Rendimiento en este teléfono (CP-18)', [
                    const Text('Analiza 10 veces una foto de ejemplo y mide cada etapa.'),
                    const SizedBox(height: 8),
                    FilledButton(onPressed: () => _tarea(_rendimiento), child: const Text('Medir rendimiento')),
                    if (informeRendimiento != null) ...[
                      const SizedBox(height: 8),
                      SelectableText(
                        informeRendimiento!,
                        style: const TextStyle(fontFamily: 'monospace', fontSize: 12),
                      ),
                      TextButton.icon(
                        icon: const Icon(Icons.copy),
                        onPressed: () {
                          Clipboard.setData(ClipboardData(text: informeRendimiento!));
                          avisar(context, 'Copiado.');
                        },
                        label: const Text('Copiar informe'),
                      ),
                    ],
                  ]),
                  const Seccion('Acerca de', [
                    Text(
                      'Prototipo de tesis – Tamizaje de anemia infantil (v1.4.0). Herramienta de tamizaje: un resultado '
                      'positivo requiere confirmación con hemoglobina de laboratorio. Los textos en quechua son un '
                      'borrador sin validar. Foto de ejemplo: Eyes-defy-anemia (CC BY-SA 4.0).',
                    ),
                  ]),
                ],
              ),
            ),
    );
  }
}
