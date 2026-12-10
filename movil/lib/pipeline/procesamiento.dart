// Pre y posprocesamiento del sistema, traducidos de src/anemia (segmentacion.py, inferencia.py, color_tf.py).
// Las pruebas de test/pipeline_test.dart comparan estas funciones con los resultados de Python.
import 'dart:collection';
import 'dart:math' as math;
import 'dart:typed_data';

import 'imagen.dart';

const tamSeg = 320;
const tamColor = 224;

// ================================================================ segmentación
/// ¿Ya es un recorte de conjuntiva? (fondo transparente o al menos 15 % de píxeles negros) – parece_recorte().
bool pareceRecorte(Rgba x) {
  final a = x.alfa;
  if (a != null && a.reduce(math.min) < 255) return true;
  var negros = 0;
  for (var i = 0; i < x.n; i++) {
    if (math.max(x.rgb[3 * i], math.max(x.rgb[3 * i + 1], x.rgb[3 * i + 2])) <= 8) negros++;
  }
  return negros / x.n >= 0.15;
}

/// Entrada de la red de segmentación: RGB float32 tam×tam (0–255), reducida por área – a_entrada().
Float32List entradaSegmentacion(Rgba foto, [int tam = tamSeg]) {
  final r = redimArea(foto.rgb, foto.w, foto.h, 3, tam, tam);
  final out = Float32List(r.length);
  for (var i = 0; i < r.length; i++) {
    out[i] = r[i].toDouble();
  }
  return out;
}

/// Probabilidad tam×tam -> máscara 0/255 del tamaño de la foto – posprocesar().
/// Se amplía la probabilidad (bilineal) antes de umbralizar, se deja la componente conexa mayor y se rellenan huecos.
Uint8List posprocesar(
  Float32List prob,
  int alto,
  int ancho, {
  double umbral = 0.5,
  int ladoMax = 1024,
  int tam = tamSeg,
}) {
  final esc = math.min(1.0, ladoMax / math.max(alto, ancho));
  final th = math.max(1, redondeoPar(alto * esc)), tw = math.max(1, redondeoPar(ancho * esc));
  final p = redimLinealF32(prob, tam, tam, tw, th);
  final n = tw * th;
  final m = Uint8List(n);
  for (var i = 0; i < n; i++) {
    m[i] = p[i] >= umbral ? 1 : 0;
  }
  // componente conexa mayor (vecindad 8)
  final etiqueta = Int32List(n);
  var mejor = 0, mejorArea = 0, actual = 0;
  final cola = Queue<int>();
  for (var i = 0; i < n; i++) {
    if (m[i] == 0 || etiqueta[i] != 0) continue;
    actual++;
    var area = 0;
    etiqueta[i] = actual;
    cola.add(i);
    while (cola.isNotEmpty) {
      final q = cola.removeFirst();
      area++;
      final qy = q ~/ tw, qx = q % tw;
      for (var dy = -1; dy <= 1; dy++) {
        final yy = qy + dy;
        if (yy < 0 || yy >= th) continue;
        for (var dx = -1; dx <= 1; dx++) {
          final xx = qx + dx;
          if (xx < 0 || xx >= tw) continue;
          final v = yy * tw + xx;
          if (m[v] == 1 && etiqueta[v] == 0) {
            etiqueta[v] = actual;
            cola.add(v);
          }
        }
      }
    }
    if (area > mejorArea) {
      mejorArea = area;
      mejor = actual;
    }
  }
  if (mejor == 0) return Uint8List(alto * ancho);
  // relleno de huecos: fondo alcanzable desde el borde (vecindad 4); lo demás es conjuntiva
  final fondo = Uint8List(n);
  void sembrar(int v) {
    if (etiqueta[v] != mejor && fondo[v] == 0) {
      fondo[v] = 1;
      cola.add(v);
    }
  }

  for (var x = 0; x < tw; x++) {
    sembrar(x);
    sembrar((th - 1) * tw + x);
  }
  for (var y = 0; y < th; y++) {
    sembrar(y * tw);
    sembrar(y * tw + tw - 1);
  }
  while (cola.isNotEmpty) {
    final q = cola.removeFirst();
    final qy = q ~/ tw, qx = q % tw;
    if (qx > 0) sembrar(q - 1);
    if (qx < tw - 1) sembrar(q + 1);
    if (qy > 0) sembrar(q - tw);
    if (qy < th - 1) sembrar(q + tw);
  }
  final res = Uint8List(n);
  for (var i = 0; i < n; i++) {
    res[i] = fondo[i] == 1 ? 0 : 255;
  }
  if (th == alto && tw == ancho) return res;
  return redimCercano(res, tw, th, 1, ancho, alto);
}

/// Probabilidad media de la red dentro de la máscara (confianza de la segmentación).
double confianza(Float32List prob, Uint8List mascara, int alto, int ancho, [int tam = tamSeg]) {
  final sel = redimCercano(mascara, ancho, alto, 1, tam, tam);
  var s = 0.0, k = 0;
  for (var i = 0; i < sel.length; i++) {
    if (sel[i] > 0) {
      s += prob[i];
      k++;
    }
  }
  return k == 0 ? 0.0 : s / k;
}

double fraccion(Uint8List mascara) {
  var k = 0;
  for (final v in mascara) {
    if (v > 0) k++;
  }
  return k / mascara.length;
}

/// Recorte de la conjuntiva con fondo transparente (margen de 2 px) – recorte_bgra().
Rgba? recorte(Rgba foto, Uint8List mascara, {int margen = 2}) {
  var x0 = foto.w, y0 = foto.h, x1 = -1, y1 = -1;
  for (var y = 0; y < foto.h; y++) {
    for (var x = 0; x < foto.w; x++) {
      if (mascara[y * foto.w + x] > 0) {
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
      }
    }
  }
  if (x1 < 0) return null;
  x0 = math.max(x0 - margen, 0);
  y0 = math.max(y0 - margen, 0);
  x1 = math.min(x1 + 1 + margen, foto.w);
  y1 = math.min(y1 + 1 + margen, foto.h);
  final w = x1 - x0, h = y1 - y0;
  final rgb = Uint8List(w * h * 3), a = Uint8List(w * h);
  for (var y = 0; y < h; y++) {
    for (var x = 0; x < w; x++) {
      final s = (y + y0) * foto.w + (x + x0), d = y * w + x;
      a[d] = mascara[s];
      if (mascara[s] > 0) {
        rgb[3 * d] = foto.rgb[3 * s];
        rgb[3 * d + 1] = foto.rgb[3 * s + 1];
        rgb[3 * d + 2] = foto.rgb[3 * s + 2];
      }
    }
  }
  return Rgba(w, h, rgb, a);
}

// ================================================================ conjuntiva y calidad (RF12)
/// RGB con fondo a cero y máscara 0/255 – bgr_y_mascara().
(Uint8List, Uint8List) rgbYMascara(Rgba x, {int umbralNegro = 8}) {
  final rgb = Uint8List.fromList(x.rgb);
  final m = Uint8List(x.n);
  final a = x.alfa;
  final usaAlfa = a != null && a.reduce(math.min) < 255;
  for (var i = 0; i < x.n; i++) {
    final dentro = usaAlfa ? a[i] > 0 : math.max(rgb[3 * i], math.max(rgb[3 * i + 1], rgb[3 * i + 2])) > umbralNegro;
    if (dentro) {
      m[i] = 255;
    } else {
      rgb[3 * i] = rgb[3 * i + 1] = rgb[3 * i + 2] = 0;
    }
  }
  return (rgb, m);
}

class Calidad {
  final bool aceptable;
  final List<String> motivos; // claves de texto: motivo_oscura, motivo_clara, motivo_borrosa, motivo_pequena
  final double brillo, nitidez, fraccionConjuntiva;
  const Calidad(this.aceptable, this.motivos, this.brillo, this.nitidez, this.fraccionConjuntiva);
}

/// Varianza del Laplaciano a 256 px y solo en el interior de la conjuntiva – nitidez_interior().
double nitidezInterior(Uint8List g, Uint8List m, int w, int h, {int lado = 256}) {
  final esc = lado / math.max(w, h);
  final tw = math.max(1, redondeoPar(w * esc)), th = math.max(1, redondeoPar(h * esc));
  final gg = esc < 1 ? redimArea(g, w, h, 1, tw, th) : redimLinealU8(g, w, h, tw, th);
  final m01 = Uint8List(m.length);
  for (var i = 0; i < m.length; i++) {
    m01[i] = m[i] > 0 ? 1 : 0;
  }
  final mm = redimCercano(m01, w, h, 1, tw, th);
  // erosión 5×5 con borde constante 0
  final interior = Uint8List(tw * th);
  var nInt = 0;
  for (var y = 0; y < th; y++) {
    for (var x = 0; x < tw; x++) {
      var ok = mm[y * tw + x] == 1;
      for (var dy = -2; dy <= 2 && ok; dy++) {
        for (var dx = -2; dx <= 2 && ok; dx++) {
          final yy = y + dy, xx = x + dx;
          if (yy < 0 || yy >= th || xx < 0 || xx >= tw || mm[yy * tw + xx] == 0) ok = false;
        }
      }
      if (ok) {
        interior[y * tw + x] = 1;
        nInt++;
      }
    }
  }
  if (nInt < 20) {
    for (var i = 0; i < interior.length; i++) {
      interior[i] = mm[i];
    }
  }
  // Laplaciano de 3×3 (ksize=1 de OpenCV) con borde reflejado 101
  int r101(int v, int n) => n == 1 ? 0 : (v < 0 ? -v : (v >= n ? 2 * n - 2 - v : v));
  var s = 0.0, s2 = 0.0, k = 0;
  for (var y = 0; y < th; y++) {
    for (var x = 0; x < tw; x++) {
      if (interior[y * tw + x] == 0) continue;
      final c = gg[y * tw + x];
      final lap =
          gg[r101(y - 1, th) * tw + x] +
          gg[r101(y + 1, th) * tw + x] +
          gg[y * tw + r101(x - 1, tw)] +
          gg[y * tw + r101(x + 1, tw)] -
          4 * c;
      s += lap;
      s2 += lap * lap;
      k++;
    }
  }
  if (k == 0) return 0.0;
  final media = s / k;
  return s2 / k - media * media;
}

/// Control de calidad de la captura – evaluar_calidad(). Umbrales iguales a los de Python.
Calidad evaluarCalidad(
  Rgba x, {
  double brilloMin = 25,
  double brilloMax = 235,
  double nitidezMin = 6.0,
  double fraccionMin = 0.10,
  bool verificarNitidez = true,
}) {
  final (rgb, m) = rgbYMascara(x);
  final g = gris(rgb, x.n);
  var s = 0.0, k = 0;
  for (var i = 0; i < x.n; i++) {
    if (m[i] > 0) {
      s += g[i];
      k++;
    }
  }
  final brillo = k == 0 ? 0.0 : s / k;
  final nit = nitidezInterior(g, m, x.w, x.h);
  final frac = k / x.n;
  final motivos = <String>[
    if (brillo < brilloMin) 'motivo_oscura',
    if (brillo > brilloMax) 'motivo_clara',
    if (verificarNitidez && nit < nitidezMin) 'motivo_borrosa',
    if (frac < fraccionMin) 'motivo_pequena',
  ];
  return Calidad(motivos.isEmpty, motivos, brillo, nit, frac);
}

// ================================================================ entrada del modelo de color
/// Lienzo cuadrado negro sin deformar, 224×224 con vecino más cercano – preparar(..., "color", "ninguno", INTER_NEAREST).
/// Devuelve (RGB float32 0–255, máscara 0/255).
(Float32List, Uint8List) prepararColor(Rgba recorteConj, [int tam = tamColor]) {
  final (rgb, m) = rgbYMascara(recorteConj);
  final w = recorteConj.w, h = recorteConj.h, lado = math.max(w, h);
  final y0 = (lado - h) ~/ 2, x0 = (lado - w) ~/ 2;
  final lienzo = Uint8List(lado * lado * 3), ml = Uint8List(lado * lado);
  for (var y = 0; y < h; y++) {
    for (var x = 0; x < w; x++) {
      final s = y * w + x, d = (y + y0) * lado + (x + x0);
      lienzo[3 * d] = rgb[3 * s];
      lienzo[3 * d + 1] = rgb[3 * s + 1];
      lienzo[3 * d + 2] = rgb[3 * s + 2];
      ml[d] = m[s];
    }
  }
  final r = redimCercano(lienzo, lado, lado, 3, tam, tam);
  final mk = redimCercano(ml, lado, lado, 1, tam, tam);
  final out = Float32List(r.length);
  for (var i = 0; i < r.length; i++) {
    out[i] = r[i].toDouble();
  }
  return (out, mk);
}

/// Las 6 características de color que el modelo TFLite calcula dentro de su grafo – caracteristicas_tf().
/// Se usan en las pruebas y como respaldo; en la app las calcula el propio modelo.
List<double> caracteristicas(Float32List x, {int tam = tamColor, int paso = 2}) {
  double f(double t) => t > 0.008856 ? math.pow(math.max(t, 1e-8), 1 / 3).toDouble() : 7.787 * t + 16 / 116;
  double lin(double c) => c <= 0.04045 ? c / 12.92 : math.pow((c + 0.055) / 1.055, 2.4).toDouble();
  var n = 0;
  var sl = 0.0, sa = 0.0, sb = 0.0, sr = 0.0, sg = 0.0;
  for (var y = 0; y < tam; y += paso) {
    for (var xx = 0; xx < tam; xx += paso) {
      final i = (y * tam + xx) * 3;
      final r = x[i], g = x[i + 1], b = x[i + 2];
      if (math.max(r, math.max(g, b)) <= 8) continue;
      n++;
      final lr = lin(r / 255), lg = lin(g / 255), lb = lin(b / 255);
      final X = (0.412453 * lr + 0.357580 * lg + 0.180423 * lb) / 0.950456;
      final Y = 0.212671 * lr + 0.715160 * lg + 0.072169 * lb;
      final Z = (0.019334 * lr + 0.119193 * lg + 0.950227 * lb) / 1.088754;
      final fx = f(X), fy = f(Y), fz = f(Z);
      sl += Y > 0.008856 ? 116 * fy - 16 : 903.3 * Y;
      sa += 500 * (fx - fy);
      sb += 200 * (fy - fz);
      sr += r;
      sg += g;
    }
  }
  final k = math.max(n, 1).toDouble();
  return [sl / k, sa / k, sb / k, sr / k, sg / k, (sr - sg) / k];
}

/// Regresión logística sobre las 6 características estandarizadas con la calibración del dispositivo.
double probabilidadCalibrada(List<double> f, List<double> w, double b, List<double> media, List<double> de) {
  var z = b;
  for (var i = 0; i < 6; i++) {
    final d = de[i] > 0 ? de[i] : 1.0;
    z += w[i] * (f[i] - media[i]) / d;
  }
  return 1 / (1 + math.exp(-z));
}
