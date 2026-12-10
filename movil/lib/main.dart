// Tamizaje de anemia infantil – app Android sin conexión (OE3, UC-01). Prototipo de tesis: un resultado positivo
// siempre requiere confirmación con hemoglobina de laboratorio.
import 'package:image_picker/image_picker.dart';
import 'package:material_ui/material_ui.dart';

import 'servicios.dart';
import 'ui/admin.dart';
import 'ui/analisis.dart';
import 'ui/comun.dart';
import 'ui/historial.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  S = await Servicios.iniciar();
  runApp(const AppTamizaje());
}

class AppTamizaje extends StatelessWidget {
  const AppTamizaje({super.key});

  @override
  Widget build(BuildContext context) => MaterialApp(
    title: 'Tamizaje de anemia',
    debugShowCheckedModeBanner: false,
    theme: ThemeData(colorScheme: ColorScheme.fromSeed(seedColor: verdeTesis), useMaterial3: true),
    home: const Inicio(),
  );
}

class Inicio extends StatefulWidget {
  const Inicio({super.key});
  @override
  State<Inicio> createState() => _InicioState();
}

class _InicioState extends State<Inicio> {
  int? pendientes;

  @override
  void initState() {
    super.initState();
    _contar();
  }

  Future<void> _contar() async {
    final c = S.casos;
    if (c == null) return;
    await S.sincronizarEnSilencio();
    final p = (await c.pendientes()).length;
    if (mounted) setState(() => pendientes = p);
  }

  @override
  Widget build(BuildContext context) {
    final cal = S.ajustes.calibracion;
    return Scaffold(
      appBar: AppBar(
        title: Text(S.t('titulo')),
        actions: [
          SegmentedButton<String>(
            segments: const [
              ButtonSegment(value: 'es', label: Text('ES')),
              ButtonSegment(value: 'qu', label: Text('QU')),
            ],
            selected: {S.ajustes.idioma},
            showSelectedIcon: false,
            onSelectionChanged: (s) => setState(() => S.ajustes.idioma = s.first),
          ),
          const SizedBox(width: 8),
        ],
      ),
      body: ListView(
        padding: const EdgeInsets.symmetric(vertical: 8),
        children: [
          Padding(
            padding: const EdgeInsets.symmetric(horizontal: 16),
            child: Text(S.t('subtitulo'), style: Theme.of(context).textTheme.bodyMedium),
          ),
          Card(
            margin: const EdgeInsets.all(16),
            color: const Color(0xFFFFF4D6),
            child: Padding(padding: const EdgeInsets.all(16), child: Text(S.t('aviso'))),
          ),
          Padding(
            padding: const EdgeInsets.symmetric(horizontal: 16),
            child: FilledButton.icon(
              icon: const Icon(Icons.camera_alt),
              label: Padding(padding: const EdgeInsets.all(14), child: Text(S.t('nuevo_tamizaje'))),
              onPressed: () => Navigator.push(
                context,
                MaterialPageRoute(builder: (_) => const NuevoTamizaje()),
              ).then((_) => _contar()),
            ),
          ),
          const SizedBox(height: 12),
          ListTile(
            leading: const Icon(Icons.history),
            title: Text(S.t('historial')),
            subtitle: pendientes == null ? null : Text('$pendientes ${S.t('pendientes')}'),
            onTap: () =>
                Navigator.push(context, MaterialPageRoute(builder: (_) => const Historial())).then((_) => _contar()),
          ),
          ListTile(
            leading: const Icon(Icons.admin_panel_settings),
            title: Text(S.t('administracion')),
            onTap: () => Navigator.push(
              context,
              MaterialPageRoute(builder: (_) => const Administracion()),
            ).then((_) => setState(() {})),
          ),
          const Divider(),
          ListTile(
            dense: true,
            leading: const Icon(Icons.memory),
            title: Text('${S.t('version_modelos')}: ${S.modelos.versionVisible}'),
            subtitle: Text(
              cal == null
                  ? S.t('aviso_sin_calibrar')
                  : '${S.t('dispositivo')}: ${cal.dispositivo} · ${S.t('calibrado_con')} ${cal.nFotos} ${S.t('fotos')}',
            ),
          ),
        ],
      ),
    );
  }
}

class NuevoTamizaje extends StatefulWidget {
  const NuevoTamizaje({super.key});
  @override
  State<NuevoTamizaje> createState() => _NuevoTamizajeState();
}

class _NuevoTamizajeState extends State<NuevoTamizaje> {
  final codigo = TextEditingController();
  final edad = TextEditingController(text: '24');
  bool consentimiento = false;

  Future<void> _foto(ImageSource origen) async {
    if (!consentimiento) {
      avisar(context, S.t('falta_consentimiento'));
      return;
    }
    // El teléfono reduce la foto a 1600 px: el análisis trabaja a ≤ 1024 px y así se ahorra tiempo (RNF01).
    final f = await ImagePicker().pickImage(source: origen, maxWidth: 1600, maxHeight: 1600, imageQuality: 95);
    if (f == null || !mounted) return;
    final bytes = await f.readAsBytes();
    if (!mounted) return;
    await Navigator.push(
      context,
      MaterialPageRoute(
        builder: (_) => Analisis(bytes: bytes, codigo: codigo.text.trim(), edadMeses: int.tryParse(edad.text.trim())),
      ),
    );
  }

  @override
  Widget build(BuildContext context) => Scaffold(
    appBar: AppBar(title: Text(S.t('nuevo_tamizaje'))),
    body: ListView(
      padding: const EdgeInsets.all(16),
      children: [
        Text(S.t('datos_nino'), style: Theme.of(context).textTheme.titleMedium),
        TextField(
          controller: codigo,
          decoration: InputDecoration(labelText: S.t('codigo')),
        ),
        TextField(
          controller: edad,
          keyboardType: TextInputType.number,
          decoration: InputDecoration(labelText: S.t('edad')),
        ),
        const SizedBox(height: 8),
        CheckboxListTile(
          contentPadding: EdgeInsets.zero,
          value: consentimiento,
          onChanged: (v) => setState(() => consentimiento = v ?? false),
          title: Text(S.t('consentimiento')),
        ),
        const SizedBox(height: 8),
        Text(S.t('subir')),
        const SizedBox(height: 12),
        FilledButton.icon(
          icon: const Icon(Icons.camera_alt),
          label: Text(S.t('tomar_foto')),
          onPressed: () => _foto(ImageSource.camera),
        ),
        const SizedBox(height: 8),
        OutlinedButton.icon(
          icon: const Icon(Icons.photo_library),
          label: Text(S.t('galeria')),
          onPressed: () => _foto(ImageSource.gallery),
        ),
      ],
    ),
  );
}
