// LIME en el teléfono (OE2). Igual que en Python, apaga regiones de la conjuntiva (color 0) y ajusta un modelo lineal
// local ponderado. Diferencia: las regiones son celdas de una grilla dentro de la máscara (en Python, superpíxeles
// SLIC), porque SLIC es costoso en el teléfono. El fondo no se explica (peso 0).
import 'dart:math' as math;
import 'dart:typed_data';

class MapaLime {
  final Float32List pesos; // tam×tam: peso de la celda hacia «anémico» (0 fuera de la conjuntiva)
  final int regiones, muestras;
  MapaLime(this.pesos, this.regiones, this.muestras);
}

/// predecir: lote de entradas (cada una tam×tam×3) -> probabilidad de anemia.
Future<MapaLime> limeGrilla(
  Float32List x,
  Uint8List mascara,
  Future<List<double>> Function(List<Float32List>) predecir, {
  int tam = 224,
  int celda = 16,
  int muestras = 200,
  int semilla = 0,
  double anchoNucleo = 0.25,
}) async {
  // 1) regiones: celdas de la grilla con píxeles de conjuntiva
  final region = Int32List(tam * tam)..fillRange(0, tam * tam, -1);
  final ids = <int, int>{};
  for (var y = 0; y < tam; y++) {
    for (var xx = 0; xx < tam; xx++) {
      final i = y * tam + xx;
      if (mascara[i] == 0) continue;
      final c = (y ~/ celda) * ((tam + celda - 1) ~/ celda) + xx ~/ celda;
      region[i] = ids.putIfAbsent(c, () => ids.length);
    }
  }
  final k = ids.length;
  if (k == 0) return MapaLime(Float32List(tam * tam), 0, 0);

  // 2) muestras perturbadas (la primera es la imagen completa)
  final rnd = math.Random(semilla);
  final z = <List<int>>[List.filled(k, 1)];
  for (var s = 1; s < muestras; s++) {
    z.add(List.generate(k, (_) => rnd.nextBool() ? 1 : 0));
  }
  final y = <double>[];
  const lote = 16;
  for (var s = 0; s < muestras; s += lote) {
    final entradas = <Float32List>[];
    for (var t = s; t < math.min(s + lote, muestras); t++) {
      final v = Float32List.fromList(x);
      for (var i = 0; i < tam * tam; i++) {
        final r = region[i];
        if (r >= 0 && z[t][r] == 0) v[3 * i] = v[3 * i + 1] = v[3 * i + 2] = 0;
      }
      entradas.add(v);
    }
    y.addAll(await predecir(entradas));
  }

  // 3) pesos de cada muestra: núcleo exponencial sobre la distancia coseno al original (como lime_image)
  final w = List<double>.generate(muestras, (s) {
    final activos = z[s].fold<int>(0, (a, b) => a + b);
    final cos = activos == 0 ? 0.0 : activos / math.sqrt(activos * k);
    final d = 1 - cos;
    return math.sqrt(math.exp(-(d * d) / (anchoNucleo * anchoNucleo)));
  });

  // 4) regresión ridge ponderada (alfa = 1) con intercepto, como sklearn.Ridge de LIME
  final sw = w.reduce((a, b) => a + b);
  final mx = List<double>.filled(k, 0);
  var my = 0.0;
  for (var s = 0; s < muestras; s++) {
    for (var j = 0; j < k; j++) {
      mx[j] += w[s] * z[s][j];
    }
    my += w[s] * y[s];
  }
  for (var j = 0; j < k; j++) {
    mx[j] /= sw;
  }
  my /= sw;
  final a = List.generate(k, (_) => List<double>.filled(k + 1, 0));
  for (var s = 0; s < muestras; s++) {
    final xc = List<double>.generate(k, (j) => z[s][j] - mx[j]);
    final yc = y[s] - my;
    for (var i = 0; i < k; i++) {
      final wi = w[s] * xc[i];
      for (var j = 0; j < k; j++) {
        a[i][j] += wi * xc[j];
      }
      a[i][k] += wi * yc;
    }
  }
  for (var i = 0; i < k; i++) {
    a[i][i] += 1.0;
  }
  final beta = _resolver(a, k);

  final mapa = Float32List(tam * tam);
  for (var i = 0; i < tam * tam; i++) {
    if (region[i] >= 0) mapa[i] = beta[region[i]];
  }
  return MapaLime(mapa, k, muestras);
}

/// Eliminación gaussiana con pivoteo parcial sobre la matriz aumentada k×(k+1).
List<double> _resolver(List<List<double>> a, int k) {
  for (var c = 0; c < k; c++) {
    var p = c;
    for (var r = c + 1; r < k; r++) {
      if (a[r][c].abs() > a[p][c].abs()) p = r;
    }
    final t = a[c];
    a[c] = a[p];
    a[p] = t;
    final piv = a[c][c];
    if (piv.abs() < 1e-12) continue;
    for (var r = 0; r < k; r++) {
      if (r == c) continue;
      final f = a[r][c] / piv;
      if (f == 0) continue;
      for (var j = c; j <= k; j++) {
        a[r][j] -= f * a[c][j];
      }
    }
  }
  return List.generate(k, (i) => a[i][i].abs() < 1e-12 ? 0.0 : a[i][k] / a[i][i]);
}

/// Superpone la parte positiva del mapa (colormap tipo «jet») sobre la imagen RGB, como xai.superponer().
Uint8List superponer(Float32List rgb, Float32List mapa, {double alfa = 0.45}) {
  var mx = 0.0;
  for (final v in mapa) {
    if (v > mx) mx = v;
  }
  final n = mapa.length;
  final out = Uint8List(n * 3);
  for (var i = 0; i < n; i++) {
    final m = mx > 0 ? math.max(0.0, mapa[i]) / mx : 0.0;
    final (r, g, b) = _jet(m);
    out[3 * i] = ((1 - alfa) * rgb[3 * i] + alfa * r).round().clamp(0, 255);
    out[3 * i + 1] = ((1 - alfa) * rgb[3 * i + 1] + alfa * g).round().clamp(0, 255);
    out[3 * i + 2] = ((1 - alfa) * rgb[3 * i + 2] + alfa * b).round().clamp(0, 255);
  }
  return out;
}

(double, double, double) _jet(double v) {
  double c(double t) => (255 * math.min(math.max(1.5 - (4 * v - t).abs(), 0.0), 1.0));
  return (c(3), c(2), c(1));
}
