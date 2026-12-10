import 'dart:typed_data';

import 'package:image/image.dart' as im;
import 'package:material_ui/material_ui.dart';
import 'package:uuid/uuid.dart';

import '../pipeline/imagen.dart';
import '../pipeline/lime.dart';
import '../pipeline/motor.dart';
import '../pipeline/segundo_plano.dart';
import '../servicios.dart';
import 'comun.dart';

class Analisis extends StatefulWidget {
  final Uint8List bytes;
  final String codigo;
  final int? edadMeses;
  const Analisis({super.key, required this.bytes, required this.codigo, this.edadMeses});
  @override
  State<Analisis> createState() => _AnalisisState();
}

class _AnalisisState extends State<Analisis> {
  Resultado? r;
  Object? error;
  Uint8List? pngRecorte, pngLime;
  double? msLime;
  bool calculandoLime = false, guardado = false;
  final calib = S.ajustes.calibracion;

  @override
  void initState() {
    super.initState();
    _analizar();
  }

  Future<void> _analizar() async {
    try {
      final res = await S.motor.analizar(widget.bytes, calib: calib);
      Uint8List? png;
      final rec = res.recorte;
      if (rec != null) png = await enSegundoPlano(aPng, rec);
      if (mounted) {
        setState(() {
          r = res;
          pngRecorte = png;
        });
      }
    } catch (e) {
      if (mounted) setState(() => error = e);
    }
  }

  Future<void> _explicar() async {
    setState(() => calculandoLime = true);
    final cr = Stopwatch()..start();
    final mapa = await S.motor.explicar(r!, calib: calib);
    final x = r!.x!;
    final png = await enSegundoPlano(_pngLime, (x, mapa.pesos));
    if (mounted) {
      setState(() {
        pngLime = png;
        msLime = cr.elapsedMicroseconds / 1000;
        calculandoLime = false;
      });
    }
  }

  Future<void> _guardar() async {
    if (!await asegurarCasos(context)) return;
    final res = r!;
    await S.casos!.guardar({
      'uuid': const Uuid().v4(),
      'fecha': DateTime.now().toIso8601String().substring(0, 19),
      'codigo': widget.codigo,
      'edad_meses': widget.edadMeses,
      'probabilidad': res.probabilidad,
      'umbral': res.umbral,
      'riesgo_alto': res.riesgoAlto,
      'modelo': res.modelo,
      'version_modelos': S.modelos.versionVisible,
      'dispositivo': S.ajustes.dispositivo,
      'calibrado': calib != null,
      'confianza_segmentacion': res.confianzaSeg,
      'tiempos_ms': res.tiemposMs.map((k, v) => MapEntry(k, double.parse(v.toStringAsFixed(1)))),
      'idioma': S.ajustes.idioma,
    });
    S.sincronizarEnSilencio();
    if (mounted) {
      setState(() => guardado = true);
      avisar(context, S.t('guardado'));
    }
  }

  @override
  Widget build(BuildContext context) {
    final res = r;
    return Scaffold(
      appBar: AppBar(title: Text(S.t('resultado'))),
      body: error != null
          ? Padding(padding: const EdgeInsets.all(24), child: Text('$error'))
          : res == null
          ? Center(
              child: Column(
                mainAxisSize: MainAxisSize.min,
                children: [const CircularProgressIndicator(), const SizedBox(height: 16), Text(S.t('analizando'))],
              ),
            )
          : res.ok
          ? _resultado(context, res)
          : _rechazo(context, res),
    );
  }

  Widget _rechazo(BuildContext context, Resultado res) {
    final motivos = res.calidad?.motivos.map(S.t).join(' · ') ?? '';
    return ListView(
      padding: const EdgeInsets.all(16),
      children: [
        Card(
          color: const Color(0xFFFFF4D6),
          child: Padding(
            padding: const EdgeInsets.all(16),
            child: Text(res.motivo == 'calidad_mala' ? '${S.t('calidad_mala')}\n$motivos' : S.t('sin_conjuntiva')),
          ),
        ),
        if (pngRecorte != null) Image.memory(pngRecorte!, height: 160),
        if (res.confianzaSeg != null)
          Text('${S.t('confianza_seg')}: ${res.confianzaSeg!.toStringAsFixed(2)}', textAlign: TextAlign.center),
        const SizedBox(height: 16),
        FilledButton.icon(
          icon: const Icon(Icons.camera_alt),
          label: Text(S.t('repetir_foto')),
          onPressed: () => Navigator.pop(context),
        ),
      ],
    );
  }

  Widget _resultado(BuildContext context, Resultado res) {
    final alto = res.riesgoAlto!;
    final estilo = Theme.of(context).textTheme;
    String ms(double v) => v >= 100 ? v.toStringAsFixed(0) : v.toStringAsFixed(1);
    return ListView(
      padding: const EdgeInsets.all(16),
      children: [
        Container(
          padding: const EdgeInsets.all(16),
          decoration: BoxDecoration(
            color: alto ? rojoRiesgo.withValues(alpha: 0.12) : verdeTesis.withValues(alpha: 0.12),
            borderRadius: BorderRadius.circular(12),
          ),
          child: Text(
            alto ? S.t('riesgo_alto') : S.t('riesgo_bajo'),
            style: estilo.titleMedium?.copyWith(color: alto ? rojoRiesgo : verdeTesis, fontWeight: FontWeight.w600),
          ),
        ),
        const SizedBox(height: 12),
        Row(
          children: [
            Expanded(child: _dato(S.t('probabilidad'), res.probabilidad!.toStringAsFixed(2))),
            Expanded(child: _dato(S.t('umbral'), res.umbral!.toStringAsFixed(2))),
            Expanded(child: _dato(S.t('tiempo'), '${ms(res.totalMs)} ms')),
          ],
        ),
        if (res.confianzaSeg != null)
          Text('${S.t('conjuntiva_detectada')} · ${S.t('confianza_seg')}: ${res.confianzaSeg!.toStringAsFixed(2)}'),
        Text(
          '${S.t('modelo_usado')}: ${res.modelo} · ${S.t('version_modelos')} ${S.modelos.versionVisible}',
          style: estilo.bodySmall,
        ),
        const SizedBox(height: 12),
        Row(
          children: [
            if (pngRecorte != null) Expanded(child: Image.memory(pngRecorte!, fit: BoxFit.contain, height: 140)),
            if (pngLime != null) ...[const SizedBox(width: 8), Expanded(child: Image.memory(pngLime!, height: 140))],
          ],
        ),
        const SizedBox(height: 8),
        if (pngLime == null)
          OutlinedButton.icon(
            icon: calculandoLime
                ? const SizedBox(width: 16, height: 16, child: CircularProgressIndicator(strokeWidth: 2))
                : const Icon(Icons.visibility),
            label: Text(calculandoLime ? S.t('calculando_explicacion') : S.t('ver_explicacion')),
            onPressed: calculandoLime ? null : _explicar,
          )
        else
          Text(S.t('explicacion_txt'), style: estilo.bodySmall),
        const SizedBox(height: 12),
        Text(S.t('recomendaciones'), style: estilo.titleSmall),
        Text(alto ? S.t('rec_alto') : S.t('rec_bajo')),
        const SizedBox(height: 12),
        ExpansionTile(
          tilePadding: EdgeInsets.zero,
          title: Text(S.t('tiempos')),
          children: [
            for (final e in res.tiemposMs.entries) _fila(S.t(e.key), '${ms(e.value)} ms'),
            if (msLime != null) _fila(S.t('explicacion_tiempo'), '${ms(msLime!)} ms'),
            _fila(S.t('total'), '${ms(res.totalMs)} ms'),
          ],
        ),
        const SizedBox(height: 12),
        FilledButton.icon(
          icon: Icon(guardado ? Icons.check : Icons.lock),
          label: Text(guardado ? S.t('guardado') : S.t('guardar')),
          onPressed: guardado ? null : _guardar,
        ),
        const SizedBox(height: 8),
        Text(S.t('aviso'), style: estilo.bodySmall),
      ],
    );
  }

  Widget _dato(String k, String v) => Column(
    children: [
      Text(v, style: Theme.of(context).textTheme.headlineSmall?.copyWith(fontWeight: FontWeight.w600)),
      Text(k, textAlign: TextAlign.center, style: Theme.of(context).textTheme.bodySmall),
    ],
  );

  Widget _fila(String k, String v) => Row(
    children: [
      Expanded(child: Text(k)),
      Text(v, style: const TextStyle(fontFeatures: [])),
    ],
  );
}

Uint8List _pngLime((Float32List, Float32List) a) {
  final rgb = superponer(a.$1, a.$2);
  return Uint8List.fromList(
    im.encodePng(im.Image.fromBytes(width: 224, height: 224, bytes: rgb.buffer, numChannels: 3)),
  );
}
