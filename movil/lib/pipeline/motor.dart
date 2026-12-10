// Flujo completo del tamizaje en el teléfono (UC-01), equivalente a src/anemia/sistema.py:
// foto -> [segmentación LinkNet] -> recorte -> calidad (RF12) -> modelo de color (o logística calibrada) -> resultado.
// Las inferencias usan TFLite; el pre y posprocesamiento corren en un isolate para no congelar la pantalla.
import 'dart:typed_data';

import 'package:tflite_flutter/tflite_flutter.dart';

import '../datos/modelos.dart';
import 'imagen.dart';
import 'lime.dart';
import 'procesamiento.dart';
import 'segundo_plano.dart';

const areaMinSeg = 0.005; // la conjuntiva debe ocupar al menos 0.5 % de la foto
const confianzaMinSeg = 0.6;

class Calibracion {
  final String dispositivo;
  final int nFotos;
  final List<double> media, de;
  final String fecha;
  Calibracion(this.dispositivo, this.nFotos, this.media, this.de, this.fecha);

  Map<String, dynamic> aJson() => {
    'dispositivo': dispositivo,
    'n_fotos': nFotos,
    'media': media,
    'de': de,
    'fecha': fecha,
  };

  static Calibracion desdeJson(Map<String, dynamic> j) => Calibracion(
    j['dispositivo'] as String,
    (j['n_fotos'] as num).toInt(),
    [for (final v in j['media'] as List) (v as num).toDouble()],
    [for (final v in j['de'] as List) (v as num).toDouble()],
    j['fecha'] as String,
  );
}

class Resultado {
  bool ok = false;
  String? motivo; // clave de texto: sin_conjuntiva, calidad_mala
  String modoEntrada = '';
  Rgba? recorte;
  double? confianzaSeg;
  Calidad? calidad;
  Float32List? x; // entrada del modelo de color (para LIME)
  Uint8List? mascaraX;
  List<double>? caracteristicas;
  double? probabilidad, umbral;
  bool? riesgoAlto;
  String modelo = '';
  final Map<String, double> tiemposMs = {};
  double get totalMs => tiemposMs.values.fold(0.0, (a, b) => a + b);
}

class ModeloTflite {
  final Interpreter it;
  ModeloTflite(this.it);
  static Future<ModeloTflite> cargar(Uint8List bytes) async =>
      ModeloTflite(Interpreter.fromBuffer(bytes, options: InterpreterOptions()..threads = 4));

  /// Una entrada float32 -> salida float32 (tamaños fijos de los modelos de la tesis).
  /// La salida se lee del tensor: en tflite_flutter 0.12, `run(entrada, Uint8List)` NO escribe en la lista que se
  /// le pasa (solo reasigna una variable local) y el resultado quedaba en ceros.
  Float32List correr(Float32List entrada, int nSalida) {
    it.runInference([entrada.buffer.asUint8List(entrada.offsetInBytes, entrada.lengthInBytes)]);
    final bytes = it.getOutputTensor(0).data; // vista del búfer nativo: se copia antes de la próxima inferencia
    if (bytes.lengthInBytes != nSalida * 4) {
      throw StateError('Salida de ${bytes.lengthInBytes} bytes; se esperaban ${nSalida * 4}.');
    }
    return Float32List.view(Uint8List.fromList(bytes).buffer);
  }

  void cerrar() => it.close();
}

class Motor {
  final ModeloTflite seg, color, extractor;
  final double umbralSeg, umbralColor, umbralCalibrable, bCal;
  final List<double> wCal, refMedia, refDe;
  final String versionColor, versionModelos;
  Motor._(
    this.seg,
    this.color,
    this.extractor,
    this.umbralSeg,
    this.umbralColor,
    this.umbralCalibrable,
    this.bCal,
    this.wCal,
    this.refMedia,
    this.refDe,
    this.versionColor,
    this.versionModelos,
  );

  static Future<Motor> cargar(GestorModelos g) async {
    final segJ = await g.leerJson('segmentacion.json');
    final colJ = await g.leerJson('modelo_color.json');
    final calJ = await g.leerJson('modelo_calibrable.json');
    List<double> v(dynamic l) => [for (final e in l as List) (e as num).toDouble()];
    return Motor._(
      await ModeloTflite.cargar(await g.leer('segmentacion.tflite')),
      await ModeloTflite.cargar(await g.leer('modelo_color.tflite')),
      await ModeloTflite.cargar(await g.leer('modelo_color_caracteristicas.tflite')),
      (segJ['umbral'] as num?)?.toDouble() ?? 0.5,
      (colJ['umbral_final'] as num).toDouble(),
      (calJ['umbral'] as num).toDouble(),
      (calJ['intercepto'] as num).toDouble(),
      v(calJ['coeficientes']),
      v(calJ['referencia_media']),
      v(calJ['referencia_de']),
      (colJ['version'] ?? '?').toString(),
      g.versionVisible,
    );
  }

  /// Prueba rápida de que los modelos responden (se usa antes de activar una versión descargada).
  void verificar() {
    final p = seg.correr(Float32List(tamSeg * tamSeg * 3), tamSeg * tamSeg);
    final c = color.correr(Float32List(tamColor * tamColor * 3), 1);
    final f = extractor.correr(Float32List(tamColor * tamColor * 3), 6);
    if (p.length != tamSeg * tamSeg || c.length != 1 || f.length != 6) {
      throw StateError('Los modelos no tienen la forma esperada.');
    }
    // una sigmoide nunca da exactamente 0: si todo sale en cero, la salida no se está leyendo
    if (!(c[0] > 0 && c[0] < 1)) {
      throw StateError('Los modelos devuelven ceros: la salida de TFLite no se está leyendo.');
    }
  }

  void cerrar() {
    seg.cerrar();
    color.cerrar();
    extractor.cerrar();
  }

  double probColor(Float32List x) => color.correr(x, 1)[0];
  List<double> features(Float32List x) => extractor.correr(x, 6).toList();

  Future<Resultado> analizar(Uint8List bytes, {Calibracion? calib}) async {
    final res = Resultado();
    final cr = Stopwatch()..start();
    final foto = await enSegundoPlano(decodificar, bytes);
    res.tiemposMs['lectura'] = _lap(cr);

    Rgba? rec;
    if (await enSegundoPlano(pareceRecorte, foto)) {
      res.modoEntrada = 'recorte';
      rec = foto;
    } else {
      res.modoEntrada = 'foto';
      final ent = await enSegundoPlano(entradaSegmentacion, foto);
      final prob = seg.correr(ent, tamSeg * tamSeg);
      final (mascara, conf, area, r) = await enSegundoPlano(_mascara, (prob, foto, umbralSeg));
      res.tiemposMs['segmentacion'] = _lap(cr);
      res.confianzaSeg = conf;
      if (r == null || area < areaMinSeg || conf < confianzaMinSeg || mascara.isEmpty) {
        res.motivo = 'sin_conjuntiva';
        return res;
      }
      rec = r;
    }
    res.recorte = rec;
    final (cal, x, mx) = await enSegundoPlano(_calidadYEntrada, (rec, res.modoEntrada == 'foto'));
    res.calidad = cal;
    res.tiemposMs['calidad'] = _lap(cr);
    if (!cal.aceptable) {
      res.motivo = 'calidad_mala';
      return res;
    }
    res.x = x;
    res.mascaraX = mx;
    if (calib != null) {
      final f = features(x);
      res.caracteristicas = f;
      res.probabilidad = probabilidadCalibrada(f, wCal, bCal, calib.media, calib.de);
      res.umbral = umbralCalibrable;
      res.modelo = 'logistica_calibrada:${calib.dispositivo}';
    } else {
      res.probabilidad = probColor(x);
      res.umbral = umbralColor;
      res.modelo = 'mlp_color:$versionColor';
    }
    res.tiemposMs['clasificacion'] = _lap(cr);
    res.riesgoAlto = res.probabilidad! >= res.umbral!;
    res.ok = true;
    return res;
  }

  /// Explicación LIME con el MISMO modelo que dio el resultado.
  Future<MapaLime> explicar(Resultado r, {Calibracion? calib, int muestras = 200}) {
    Future<List<double>> pred(List<Float32List> lote) async => [
      for (final e in lote)
        calib == null ? probColor(e) : probabilidadCalibrada(features(e), wCal, bCal, calib.media, calib.de),
    ];
    return limeGrilla(r.x!, r.mascaraX!, pred, muestras: muestras);
  }

  /// Características de una foto para calibrar el dispositivo (null si no hay conjuntiva o la calidad es mala).
  Future<List<double>?> caracteristicasDeFoto(Uint8List bytes) async {
    final r = await analizar(bytes);
    if (!r.ok) return null;
    return r.caracteristicas ?? features(r.x!);
  }

  static double _lap(Stopwatch c) {
    final ms = c.elapsedMicroseconds / 1000.0;
    c.reset();
    return ms;
  }
}

// Pasos que corren en otro isolate (funciones de nivel superior: ver segundo_plano.dart).
(Uint8List, double, double, Rgba?) _mascara((Float32List, Rgba, double) a) {
  final (prob, foto, u) = a;
  final m = posprocesar(prob, foto.h, foto.w, umbral: u);
  return (m, confianza(prob, m, foto.h, foto.w), fraccion(m), recorte(foto, m));
}

(Calidad, Float32List, Uint8List) _calidadYEntrada((Rgba, bool) a) {
  final (rec, esFoto) = a;
  final c = evaluarCalidad(rec, verificarNitidez: esFoto);
  final (x, m) = prepararColor(rec);
  return (c, x, m);
}
