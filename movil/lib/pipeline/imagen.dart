// Imágenes en memoria y redimensionado equivalente a OpenCV (INTER_AREA, INTER_NEAREST, INTER_LINEAR).
// Todo es Dart puro: se puede ejecutar en un isolate y probar sin TFLite.
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:image/image.dart' as im;

/// Imagen RGB de 8 bits, fila por fila, con alfa opcional (0..255).
class Rgba {
  final int w, h;
  final Uint8List rgb; // w*h*3 (R, G, B)
  final Uint8List? alfa; // w*h, o null si es opaca
  Rgba(this.w, this.h, this.rgb, [this.alfa]);

  int get n => w * h;
}

/// Decodifica JPEG/PNG respetando la orientación EXIF (como cv2.IMREAD_COLOR de la versión de Python).
Rgba decodificar(Uint8List bytes) {
  final img = im.decodeImage(bytes);
  if (img == null) throw const FormatException('El archivo no es una imagen válida.');
  final o = im.bakeOrientation(img);
  final conAlfa = o.numChannels == 4;
  final u8 = o.convert(format: im.Format.uint8, numChannels: conAlfa ? 4 : 3);
  if (!conAlfa) return Rgba(u8.width, u8.height, Uint8List.fromList(u8.getBytes(order: im.ChannelOrder.rgb)));
  final rgba = u8.getBytes(order: im.ChannelOrder.rgba);
  final n = u8.width * u8.height;
  final rgb = Uint8List(n * 3), a = Uint8List(n);
  for (var i = 0; i < n; i++) {
    rgb[3 * i] = rgba[4 * i];
    rgb[3 * i + 1] = rgba[4 * i + 1];
    rgb[3 * i + 2] = rgba[4 * i + 2];
    a[i] = rgba[4 * i + 3];
  }
  return Rgba(u8.width, u8.height, rgb, a);
}

/// PNG con alfa (para mostrar el recorte en pantalla).
Uint8List aPng(Rgba x) {
  final img = im.Image(width: x.w, height: x.h, numChannels: 4);
  for (var y = 0; y < x.h; y++) {
    for (var xx = 0; xx < x.w; xx++) {
      final i = y * x.w + xx;
      img.setPixelRgba(xx, y, x.rgb[3 * i], x.rgb[3 * i + 1], x.rgb[3 * i + 2], x.alfa?[i] ?? 255);
    }
  }
  return Uint8List.fromList(im.encodePng(img));
}

/// round() de Python (mitades al par): necesario para obtener los mismos tamaños que la versión de Python.
int redondeoPar(double v) {
  final f = v.floorToDouble();
  final d = v - f;
  if (d > 0.5) return f.toInt() + 1;
  if (d < 0.5) return f.toInt();
  return f.toInt().isEven ? f.toInt() : f.toInt() + 1;
}

int _sat(double v) => v <= 0 ? 0 : (v >= 255 ? 255 : v.round());

// ---------------------------------------------------------------- INTER_AREA (reducción)
List<List<(int, double)>> _pesosArea(int src, int dst) {
  final escala = src / dst;
  final out = <List<(int, double)>>[];
  for (var d = 0; d < dst; d++) {
    final a = d * escala, b = math.min((d + 1) * escala, src.toDouble());
    final lista = <(int, double)>[];
    for (var s = a.floor(); s < b.ceil(); s++) {
      final solape = math.min(b, s + 1.0) - math.max(a, s.toDouble());
      if (solape > 1e-9) lista.add((s, solape / escala));
    }
    out.add(lista);
  }
  return out;
}

/// INTER_AREA al ampliar (resize.cpp de OpenCV): sx = floor(d·escala), fx = (d+1) − (sx+1)/escala, parte fraccionaria.
List<List<(int, double)>> _pesosAmpliarArea(int src, int dst) {
  final escala = src / dst, inv = dst / src;
  return List.generate(dst, (d) {
    var sx = (d * escala).floor();
    var fx = (d + 1) - (sx + 1) * inv;
    fx = fx <= 0 ? 0.0 : fx - fx.floor();
    if (sx < 0) {
      sx = 0;
      fx = 0;
    }
    if (sx >= src - 1) {
      sx = src - 1;
      fx = 0;
    }
    return fx == 0 ? [(sx, 1.0)] : [(sx, 1 - fx), (sx + 1, fx)];
  });
}

/// Redimensiona por área (cv2.INTER_AREA) un búfer de c canales uint8; devuelve doubles sin redondear.
Float64List _areaDoubles(Uint8List src, int w, int h, int c, int dw, int dh) {
  // OpenCV promedia por área solo si reduce en los dos ejes; si amplía (fotos pequeñas) interpola entre 2 vecinos
  final reduce = w >= dw && h >= dh;
  final px = reduce ? _pesosArea(w, dw) : _pesosAmpliarArea(w, dw);
  final py = reduce ? _pesosArea(h, dh) : _pesosAmpliarArea(h, dh);
  final tmp = Float64List(dw * h * c);
  for (var y = 0; y < h; y++) {
    for (var x = 0; x < dw; x++) {
      for (var k = 0; k < c; k++) {
        var s = 0.0;
        for (final (sx, p) in px[x]) {
          s += src[(y * w + sx) * c + k] * p;
        }
        tmp[(y * dw + x) * c + k] = s;
      }
    }
  }
  final out = Float64List(dw * dh * c);
  for (var y = 0; y < dh; y++) {
    for (var x = 0; x < dw; x++) {
      for (var k = 0; k < c; k++) {
        var s = 0.0;
        for (final (sy, p) in py[y]) {
          s += tmp[(sy * dw + x) * c + k] * p;
        }
        out[(y * dw + x) * c + k] = s;
      }
    }
  }
  return out;
}

Uint8List redimArea(Uint8List src, int w, int h, int c, int dw, int dh) {
  final d = _areaDoubles(src, w, h, c, dw, dh);
  final out = Uint8List(d.length);
  for (var i = 0; i < d.length; i++) {
    out[i] = _sat(d[i]);
  }
  return out;
}

// ---------------------------------------------------------------- INTER_NEAREST
Uint8List redimCercano(Uint8List src, int w, int h, int c, int dw, int dh) {
  final out = Uint8List(dw * dh * c);
  final fx = w / dw, fy = h / dh;
  final xs = List<int>.generate(dw, (x) => math.min((x * fx).floor(), w - 1));
  for (var y = 0; y < dh; y++) {
    final sy = math.min((y * fy).floor(), h - 1);
    for (var x = 0; x < dw; x++) {
      final s = (sy * w + xs[x]) * c, d = (y * dw + x) * c;
      for (var k = 0; k < c; k++) {
        out[d + k] = src[s + k];
      }
    }
  }
  return out;
}

// ---------------------------------------------------------------- INTER_LINEAR (un canal)
(int, double) _coordLineal(int d, double escala, int src) {
  var f = (d + 0.5) * escala - 0.5;
  var s = f.floor();
  f -= s;
  if (s < 0) {
    s = 0;
    f = 0;
  }
  if (s >= src - 1) {
    s = src - 1;
    f = 0;
  }
  return (s, f);
}

Float32List redimLinealF32(Float32List src, int w, int h, int dw, int dh) {
  final out = Float32List(dw * dh);
  final cx = List.generate(dw, (x) => _coordLineal(x, w / dw, w));
  for (var y = 0; y < dh; y++) {
    final (sy, fy) = _coordLineal(y, h / dh, h);
    final sy1 = math.min(sy + 1, h - 1);
    for (var x = 0; x < dw; x++) {
      final (sx, fx) = cx[x];
      final sx1 = math.min(sx + 1, w - 1);
      final a = src[sy * w + sx] * (1 - fx) + src[sy * w + sx1] * fx;
      final b = src[sy1 * w + sx] * (1 - fx) + src[sy1 * w + sx1] * fx;
      out[y * dw + x] = a * (1 - fy) + b * fy;
    }
  }
  return out;
}

Uint8List redimLinealU8(Uint8List src, int w, int h, int dw, int dh) {
  final f = Float32List(src.length);
  for (var i = 0; i < src.length; i++) {
    f[i] = src[i].toDouble();
  }
  final r = redimLinealF32(f, w, h, dw, dh);
  final out = Uint8List(r.length);
  for (var i = 0; i < r.length; i++) {
    out[i] = _sat(r[i]);
  }
  return out;
}

/// Gris como cv2.COLOR_BGR2GRAY (aritmética entera de OpenCV).
Uint8List gris(Uint8List rgb, int n) {
  final g = Uint8List(n);
  for (var i = 0; i < n; i++) {
    g[i] = (rgb[3 * i] * 4899 + rgb[3 * i + 1] * 9617 + rgb[3 * i + 2] * 1868 + 8192) >> 14;
  }
  return g;
}
