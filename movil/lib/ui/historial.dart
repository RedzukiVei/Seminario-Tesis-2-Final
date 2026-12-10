import 'package:material_ui/material_ui.dart';

import '../servicios.dart';
import 'comun.dart';

class Historial extends StatefulWidget {
  const Historial({super.key});
  @override
  State<Historial> createState() => _HistorialState();
}

class _HistorialState extends State<Historial> {
  List<Map<String, dynamic>>? casos;
  Set<String> enviados = {};
  bool sincronizando = false;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addPostFrameCallback((_) => _cargar());
  }

  Future<void> _cargar() async {
    if (!await asegurarCasos(context)) {
      if (mounted) Navigator.pop(context);
      return;
    }
    final c = await S.casos!.leer();
    if (mounted) {
      setState(() {
        casos = c;
        enviados = S.casos!.enviados();
      });
    }
  }

  Future<void> _sincronizar() async {
    if (!S.ajustes.registrado) {
      avisar(context, 'Registre este teléfono en Administración para sincronizar.');
      return;
    }
    setState(() => sincronizando = true);
    try {
      final n = await S.sync.subirCasos(S.casos!);
      if (mounted) avisar(context, 'Casos enviados: $n');
    } catch (e) {
      if (mounted) avisar(context, '$e');
    }
    if (mounted) setState(() => sincronizando = false);
    await _cargar();
  }

  @override
  Widget build(BuildContext context) => Scaffold(
    appBar: AppBar(
      title: Text(S.t('historial')),
      actions: [
        IconButton(
          tooltip: S.t('sincronizar'),
          icon: sincronizando
              ? const SizedBox(width: 20, height: 20, child: CircularProgressIndicator(strokeWidth: 2))
              : const Icon(Icons.sync),
          onPressed: sincronizando || casos == null ? null : _sincronizar,
        ),
      ],
    ),
    body: casos == null
        ? const Center(child: CircularProgressIndicator())
        : casos!.isEmpty
        ? Center(child: Text(S.t('sin_casos')))
        : ListView.separated(
            itemCount: casos!.length,
            separatorBuilder: (_, _) => const Divider(height: 1),
            itemBuilder: (_, i) {
              final c = casos![i];
              final alto = c['riesgo_alto'] == true;
              final env = enviados.contains(c['uuid']);
              return ListTile(
                leading: Icon(
                  alto ? Icons.warning_amber : Icons.check_circle_outline,
                  color: alto ? rojoRiesgo : verdeTesis,
                ),
                title: Text(
                  '${(c['codigo'] as String?)?.isNotEmpty == true ? c['codigo'] : '—'}'
                  ' · ${c['edad_meses'] ?? '—'} m · ${(c['probabilidad'] as num).toStringAsFixed(2)}',
                ),
                subtitle: Text(
                  '${(c['fecha'] as String).replaceFirst('T', ' ')} · '
                  '${alto ? S.t('riesgo_corto') : S.t('normal_corto')}',
                ),
                trailing: Tooltip(
                  message: env ? S.t('sincronizado') : S.t('no_sincronizado'),
                  child: Icon(env ? Icons.cloud_done : Icons.cloud_upload_outlined),
                ),
              );
            },
          ),
  );
}
