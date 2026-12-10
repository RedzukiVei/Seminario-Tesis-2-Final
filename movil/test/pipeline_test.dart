// Equivalencia del pipeline en Dart con el de Python (datos de scripts/11_referencias_movil.py).
// Las pruebas no ejecutan TFLite: parten de la probabilidad de la segmentación que dio Python y comparan
// el posprocesamiento, la calidad y la entrada del modelo de color (a través de sus 6 características).
import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:tamizaje_anemia/pipeline/imagen.dart';
import 'package:tamizaje_anemia/pipeline/lime.dart';
import 'package:tamizaje_anemia/pipeline/procesamiento.dart';
import 'package:tamizaje_anemia/pipeline/segundo_plano.dart';

void main() {
  final dir = Directory('test/referencias');
  final hay = File('${dir.path}/esperado.json').existsSync();
  final razon = hay ? null : 'Faltan los datos de referencia: python scripts/11_referencias_movil.py';
  late Map<String, dynamic> esp;
  late Rgba foto, recorteRef;
  late Float32List prob;
  late Uint8List mascaraRef;

  setUpAll(() {
    if (!hay) return;
    esp = jsonDecode(File('${dir.path}/esperado.json').readAsStringSync()) as Map<String, dynamic>;
    foto = decodificar(File('${dir.path}/foto.png').readAsBytesSync());
    recorteRef = decodificar(File('${dir.path}/recorte.png').readAsBytesSync());
    prob = Float32List.view(File('${dir.path}/prob_seg.bin').readAsBytesSync().buffer);
    final m = decodificar(File('${dir.path}/mascara.png').readAsBytesSync());
    mascaraRef = Uint8List(m.n);
    for (var i = 0; i < m.n; i++) {
      mascaraRef[i] = m.rgb[3 * i];
    }
  });

  test('la foto completa no se toma por un recorte, y el recorte sí', () {
    expect(pareceRecorte(foto), isFalse);
    expect(pareceRecorte(recorteRef), isTrue);
  }, skip: razon);

  test('posprocesar reproduce la máscara de Python', () {
    final m = posprocesar(prob, esp['alto'] as int, esp['ancho'] as int, umbral: (esp['umbral_seg'] as num).toDouble());
    var inter = 0, union = 0;
    for (var i = 0; i < m.length; i++) {
      final a = m[i] > 0, b = mascaraRef[i] > 0;
      if (a && b) inter++;
      if (a || b) union++;
    }
    expect(inter / union, greaterThan(0.995));
    expect(fraccion(m), closeTo((esp['area_mascara'] as num).toDouble(), 0.001));
    expect(confianza(prob, m, foto.h, foto.w), closeTo((esp['confianza'] as num).toDouble(), 0.002));
    final r = recorte(foto, m)!;
    expect((r.w - (esp['recorte_ancho'] as int)).abs(), lessThanOrEqualTo(1));
    expect((r.h - (esp['recorte_alto'] as int)).abs(), lessThanOrEqualTo(1));
  }, skip: razon);

  test('control de calidad igual al de Python', () {
    final c = evaluarCalidad(recorteRef);
    final e = esp['calidad'] as Map<String, dynamic>;
    expect(c.aceptable, e['aceptable']);
    expect(c.brillo, closeTo((e['brillo'] as num).toDouble(), 0.5));
    expect(c.fraccionConjuntiva, closeTo((e['fraccion'] as num).toDouble(), 1e-4));
    // la nitidez depende del redimensionado: se exige el mismo orden de magnitud (umbral 6.0)
    expect(c.nitidez / (e['nitidez'] as num).toDouble(), inInclusiveRange(0.8, 1.25));
  }, skip: razon);

  test('la entrada del modelo de color da las mismas 6 características', () {
    final (x, m) = prepararColor(recorteRef);
    var pix = 0;
    var suma = 0.0;
    for (var i = 0; i < tamColor * tamColor; i++) {
      if (math.max(x[3 * i], math.max(x[3 * i + 1], x[3 * i + 2])) > 8) pix++;
    }
    for (final v in x) {
      suma += v;
    }
    expect(pix, esp['pixeles_conjuntiva_224']);
    expect(suma, closeTo((esp['suma_entrada_224'] as num).toDouble(), 1));
    final f = caracteristicas(x);
    final ref = (esp['caracteristicas'] as List).map((v) => (v as num).toDouble()).toList();
    for (var j = 0; j < 6; j++) {
      expect(f[j], closeTo(ref[j], 0.01), reason: 'característica $j');
    }
    expect(m.where((v) => v > 0).length, greaterThan(0));
  }, skip: razon);

  test('LIME asigna peso a la conjuntiva y no al fondo', () async {
    final (x, m) = prepararColor(recorteRef);
    // modelo de juguete: más rojo medio -> más probabilidad
    Future<List<double>> pred(List<Float32List> lote) async => [for (final e in lote) caracteristicas(e)[5] / 255];
    final mapa = await limeGrilla(x, m, pred, muestras: 80);
    expect(mapa.regiones, greaterThan(5));
    for (var i = 0; i < m.length; i++) {
      if (m[i] == 0) expect(mapa.pesos[i], 0);
    }
  }, skip: razon);

  test('foto pequeña: la entrada de la segmentación se amplía igual que con OpenCV', () {
    final peq = decodificar(File('${dir.path}/pequena.png').readAsBytesSync());
    final ref = File('${dir.path}/pequena_entrada.bin').readAsBytesSync();
    final ent = entradaSegmentacion(peq);
    expect(ent.length, ref.length);
    var difMax = 0.0;
    for (var i = 0; i < ref.length; i++) {
      difMax = math.max(difMax, (ent[i] - ref[i]).abs());
    }
    expect(difMax, lessThanOrEqualTo(1)); // OpenCV usa aritmética de punto fijo: ±1 por redondeo
  }, skip: razon);

  test('el trabajo en segundo plano no arrastra el contexto de quien lo llama', () async {
    final pantalla = Completer<void>(); // como el estado de una pantalla: no se puede enviar a otro isolate
    Future<bool> llamar() async {
      final r = await enSegundoPlano(pareceRecorte, Rgba(1, 1, Uint8List(3)));
      pantalla.isCompleted;
      return r;
    }

    expect(await llamar(), isTrue);
  });

  test('redondeo de Python (mitades al par)', () {
    expect(redondeoPar(2.5), 2);
    expect(redondeoPar(3.5), 4);
    expect(redondeoPar(113.6), 114);
  });

  test('logística calibrada', () {
    final p = probabilidadCalibrada([1, 1, 1, 1, 1, 1], [1, 0, 0, 0, 0, 0], 0, [0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1]);
    expect(p, closeTo(1 / (1 + math.exp(-1)), 1e-9));
  });
}
