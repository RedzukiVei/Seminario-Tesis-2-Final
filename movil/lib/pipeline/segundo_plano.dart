import 'dart:isolate';

/// Ejecuta `f(a)` en otro isolate. `f` debe ser una función de nivel superior (o estática).
///
/// La clausura se crea aquí, en una función síncrona, para que solo capture `f` y `a`. Si se crea dentro de un
/// método `async` o de un `State`, arrastra el contexto de la pantalla (completers, widgets) y Dart no puede
/// enviarla al otro isolate («object is unsendable»).
Future<R> enSegundoPlano<A, R>(R Function(A) f, A a) => Isolate.run(() => f(a));
