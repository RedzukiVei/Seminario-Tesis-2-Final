import 'package:material_ui/material_ui.dart';

import '../datos/casos.dart';
import '../servicios.dart';

const verdeTesis = Color(0xFF1C6B6B);
const rojoRiesgo = Color(0xFFB3261E);

void avisar(BuildContext context, String texto) =>
    ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(texto)));

/// Abre el registro cifrado pidiendo el PIN si aún no está abierto. Devuelve false si se canceló.
Future<bool> asegurarCasos(BuildContext context) async {
  if (S.casos != null) return true;
  final ctrl = TextEditingController();
  String? error;
  final ok = await showDialog<bool>(
    context: context,
    builder: (ctx) => StatefulBuilder(
      builder: (ctx, setD) => AlertDialog(
        title: Text(S.t('pin')),
        content: TextField(
          controller: ctrl,
          obscureText: true,
          keyboardType: TextInputType.visiblePassword,
          decoration: InputDecoration(labelText: S.t('ingresar_pin'), errorText: error),
        ),
        actions: [
          TextButton(onPressed: () => Navigator.pop(ctx, false), child: Text(S.t('cancelar'))),
          FilledButton(
            onPressed: () async {
              try {
                S.casos = await AlmacenCasos.abrir(ctrl.text);
                if (ctx.mounted) Navigator.pop(ctx, true);
              } on PinIncorrecto {
                setD(() => error = S.t('pin_incorrecto'));
              } on ArgumentError catch (e) {
                setD(() => error = '${e.message}');
              }
            },
            child: Text(S.t('abrir')),
          ),
        ],
      ),
    ),
  );
  return ok == true;
}

class Seccion extends StatelessWidget {
  final String titulo;
  final List<Widget> hijos;
  const Seccion(this.titulo, this.hijos, {super.key});

  @override
  Widget build(BuildContext context) => Card(
    margin: const EdgeInsets.fromLTRB(16, 8, 16, 8),
    child: Padding(
      padding: const EdgeInsets.all(16),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Text(titulo, style: Theme.of(context).textTheme.titleMedium?.copyWith(fontWeight: FontWeight.w600)),
          const SizedBox(height: 8),
          ...hijos,
        ],
      ),
    ),
  );
}
