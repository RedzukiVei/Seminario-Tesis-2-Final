"""Paso 5 – Consolida resultados (auditoría, línea base, CNN, controles, XAI) en un informe.

    python scripts/05_reporte.py --resultados resultados
Genera resultados/RESULTADOS.md y resultados/figuras/roc_cnn.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

ETIQUETAS = {"color_mlp_tflite": "Color MLP en TFLite (principal v1.1.0)",
             "cnn_color_ninguno": "CNN sin CLAHE (exportada v1.0.0)", "cnn_color_clahe": "CNN + CLAHE",
             "cnn_agt_clahe": "CNN sobre mapa de vasos (CLAHE + AGT)", "cnn_lab_agt_clahe": "CNN L*, a* y vasos (AGT)",
             "cnn_parches_ninguno": "CNN sobre mosaico de parches", "cnn_parches_clahe": "CNN parches + CLAHE",
             "cnn_silueta_clahe": "Control: solo silueta", "cnn_color_clahe_azar": "Control: etiquetas al azar"}


def leer(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def pct(v):
    return f"{100 * v:.1f} %"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resultados", default="resultados")
    a = ap.parse_args()
    R = Path(a.resultados); (R / "figuras").mkdir(parents=True, exist_ok=True)
    L = ["# Resultados – CP-AnemiC (versión del modelo: ver modelos/modelo_anemia.json)\n"]

    aud = R / "auditoria_dataset.md"
    if aud.exists():
        L += ["## 1. Auditoría del dataset\n", aud.read_text(encoding="utf-8").split("\n", 1)[1], ""]
    base = leer(R / "resultados_baseline.json")
    if base:
        L += ["## 2. Línea base (6 características de color, validación cruzada agrupada 5×5)\n",
              "Sensibilidad y especificidad con umbral ANIDADO (elegido dentro de cada pliegue de entrenamiento).\n",
              "| Modelo | AUC (media ± DE) | IC 95 % | Sensibilidad (IC 95 %) | Especificidad (IC 95 %) |",
              "|---|---|---|---|---|"]
        for k in ("color_logistica", "color_rf", "forma_logistica", "forma_rf", "azar_color"):
            r = base[k]
            L.append(f"| {k} | {r['auc_media']:.3f} ± {r['auc_sd']:.3f} | {r['auc_ic95_rep0'][0]:.3f}–{r['auc_ic95_rep0'][1]:.3f} | "
                     f"{pct(r['sens_anidada'])} ({pct(r['sens_anidada_ic95'][0])}–{pct(r['sens_anidada_ic95'][1])}) | "
                     f"{pct(r['esp_anidada'])} ({pct(r['esp_anidada_ic95'][0])}–{pct(r['esp_anidada_ic95'][1])}) |")
        L.append("")

    L += ["## 3. Clasificadores desplegables (color en TFLite y CNN MobileNetV2) – validación cruzada de 5 pliegues agrupada por niño\n",
          "El umbral de cada pliegue se eligió en una validación interna (sin ver la prueba) para sensibilidad ≥ 85 %.\n",
          "| Experimento | AUC (IC 95 %) | Sensibilidad (IC 95 %) | Especificidad (IC 95 %) | Exactitud | VP/FN/VN/FP |",
          "|---|---|---|---|---|---|"]
    plt.figure(figsize=(5.2, 5))
    if (R / "oof_color_rf.npy").exists() and base:
        y, p = np.load(R / "oof_color_rf.npy")
        fpr, tpr, _ = roc_curve(y, p)
        plt.plot(fpr, tpr, color="black", lw=2.2, label=f"Color RF – línea base (AUC {base['color_rf']['auc_media']:.2f})")
    for nombre, etiqueta in ETIQUETAS.items():
        r = leer(R / f"resultados_{nombre}.json")
        if not r:
            continue
        m = r["matriz"]
        L.append(f"| {etiqueta} | {r['auc_oof']:.3f} ({r['auc_ic95'][0]:.3f}–{r['auc_ic95'][1]:.3f}) | "
                 f"{pct(r['sens_global'])} ({pct(r['sens_ic95'][0])}–{pct(r['sens_ic95'][1])}) | "
                 f"{pct(r['esp_global'])} ({pct(r['esp_ic95'][0])}–{pct(r['esp_ic95'][1])}) | {pct(r['exactitud'])} | "
                 f"{m['tp']}/{m['fn']}/{m['tn']}/{m['fp']} |")
        oof = R / f"oof_{nombre}.npy"
        if oof.exists():
            y, p = np.load(oof)
            fpr, tpr, _ = roc_curve(y, p)
            plt.plot(fpr, tpr, label=f"{etiqueta} (AUC {r['auc_oof']:.2f})",
                     linestyle="--" if "Control" in etiqueta else "-")
    plt.plot([0, 1], [0, 1], color="grey", lw=0.8)
    plt.axhline(0.85, color="red", lw=0.6, ls=":")
    plt.xlabel("1 − especificidad"); plt.ylabel("Sensibilidad"); plt.legend(fontsize=7, loc="lower right")
    plt.title("Curvas ROC fuera de pliegue, por niño (CP-AnemiC)"); plt.tight_layout()
    plt.savefig(R / "figuras" / "roc_cnn.png", dpi=150); plt.close()
    L.append("\n![ROC](figuras/roc_cnn.png)\n")
    L.append("Modelo híbrido (6 características de color + características de MobileNetV2 reducidas con PCA, MLP; "
             "validación agrupada 5×5): AUC 0.60–0.66, por debajo del color solo. Las características de la CNN "
             "agregan ruido (y la forma del recorte) en lugar de información.\n")

    r = leer(R / "resultados_cnn_color_ninguno.json")
    if r:
        L += ["### Por pliegue (modelo propuesto)\n", "| Pliegue | n prueba | AUC | Sens. | Esp. | Umbral |", "|---|---|---|---|---|---|"]
        for f in r["pliegues"]:
            L.append(f"| {f['pliegue']} | {f['n_test']} | {f['auc']:.3f} | {pct(f['sens'])} | {pct(f['esp'])} | {f['umbral']:.3f} |")
        if r.get("tflite_kb"):
            L.append(f"\nModelo TFLite (float16): {r['tflite_kb'] / 1024:.1f} MB; inferencia mediana en CPU de PC: "
                     f"{r['tflite_ms_mediana_cpu_pc']:.1f} ms (no medido en smartphone; CP-18 pendiente).")
        if r.get("gradcam_frac_conjuntiva"):
            g = r["gradcam_frac_conjuntiva"]
            L.append(f"\nGrad-CAM fuera de pliegue: {pct(g['media'])} de la relevancia cae en la conjuntiva (n = {g['n']}); "
                     f"si la relevancia fuera uniforme sería {pct(g.get('referencia_area', float('nan')))} (área de la conjuntiva en el lienzo).")
    x = leer(R / "resultados_xai.json")
    if x:
        L += ["\n## 4. Explicabilidad (modelo final)\n",
              "Columnas de la figura: imagen | Grad-CAM (CNN) | LIME (CNN) | LIME (modelo colorimétrico).\n",
              f"- Grad-CAM (CNN): {pct(x['gradcam']['media'])} de la relevancia positiva dentro de la conjuntiva, "
              f"frente a {pct(x['area_mascara']['media'])} si fuera uniforme → la CNN mira sobre todo el fondo/borde.",
              f"- LIME: los superpíxeles se generan solo dentro de la conjuntiva, así que su fracción "
              f"({pct(x['lime']['media'])} CNN, {pct(x['lime_color']['media'])} color) es ~100 % por construcción "
              f"y NO sirve como prueba de sanidad; "
              f"sí muestra QUÉ zonas de la conjuntiva pesan más.",
              "- Las imágenes de la figura pertenecen al entrenamiento del modelo final: ilustran el método, no lo evalúan.",
              "\n![XAI](figuras/xai_gradcam_lime.png)\n"]
    ex = leer(R / "externa" / "resultados_externa.json")
    if ex and "color" in ex:
        c, k = ex["color"], ex.get("cnn", {})
        L += ["\n## 5. Validación externa: Eyes-defy-anemia (adultos de Italia e India, Hb de laboratorio)\n",
              f"{ex['n_con_etiqueta']} imágenes con Hb ({ex['n_anemia']} con anemia según OMS: Hb < 12 g/dL mujeres, "
              "< 13 g/dL hombres). Modelos entrenados SOLO con CP-AnemiC; umbral fijado en CP-AnemiC sin reajustar.\n",
              "| Modelo | AUC | Sensibilidad | Especificidad | ρ puntaje–Hb | AUC India | AUC Italia |",
              "|---|---|---|---|---|---|---|"]
        for nom, d in (("Color MLP (TFLite)", c), ("CNN", k)):
            if d:
                L.append(f"| {nom} | {d['auc']:.3f} | {pct(d['sens'])} | {pct(d['esp'])} | "
                         f"{d.get('spearman_puntaje_vs_hb', {}).get('rho', float('nan')):+.2f} | "
                         f"{d['por_pais'].get('India', float('nan')):.2f} | {d['por_pais'].get('Italy', float('nan')):.2f} |")
        if "desplazamiento_color" in ex:
            L += ["\n**¿Por qué falla?** Hay señal de color dentro del dataset externo, pero los colores absolutos cambian "
                  "entre datasets (otra cámara, otra luz, otra población):\n",
                  "| Característica | CP-AnemiC | Eyes-defy-anemia | Diferencia (en DE de CP-AnemiC) | ρ con Hb en Eyes |",
                  "|---|---|---|---|---|"]
            for nom, d in ex["desplazamiento_color"].items():
                rho = ex.get("spearman_caracteristica_vs_hb", {}).get(nom, float("nan"))
                L.append(f"| {nom} | {d['cp_anemic']:.1f} | {d['externo']:.1f} | {d['dif_en_DE']:+.2f} | {rho:+.2f} |")
            cal = ex["calibracion_sin_etiquetas_logistica"]
            L += [f"\n- El mismo método entrenado y evaluado DENTRO de Eyes-defy-anemia: AUC {ex['auc_entrenado_dentro_del_externo_cv']:.3f}.",
                  "\nRegresión logística sobre las 6 características estandarizadas, entrenada SOLO con CP-AnemiC "
                  "(umbral para sensibilidad ≥ 85 % fijado en CP-AnemiC), evaluada dentro de cada sitio:\n",
                  "| Sitio (prevalencia) | Sin calibrar: AUC | Sens. / Esp. | Calibrada al sitio: AUC | Sens. / Esp. |",
                  "|---|---|---|---|---|"]
            for p in ("Italy", "India"):
                u_, c_ = cal.get(f"{p}_sin_calibrar"), cal.get(f"{p}_calibrado")
                if u_ and c_:
                    L.append(f"| {p} ({pct(cal[f'{p}_prevalencia'])}) | {u_['auc']:.3f} | {pct(u_['sens_esp'][0])} / "
                             f"{pct(u_['sens_esp'][1])} | {c_['auc']:.3f} | {pct(c_['sens_esp'][0])} / {pct(c_['sens_esp'][1])} |")
            L += ["\n- Lectura corregida (v1.3.0): un modelo LINEAL estandarizado sí ordena bien en otra cámara (Italia "
                  "≈ 0.92), mientras que el MLP y el Random Forest no se transfieren. La calibración sin etiquetas no mejora "
                  "el ordenamiento dentro de cada sitio: corrige el PUNTO DE CORTE, recuperando la sensibilidad objetivo "
                  "a costa de la especificidad. Supone que la mezcla de casos del sitio se parece a la de CP-AnemiC.",
                  f"- La cifra «0.38 → 0.68» de v1.2.0 comparaba una logística sin estandarizar (AUC "
                  f"{cal['logistica_sin_estandarizar']:.3f}, dominada por la escala de las características) con un AUC que "
                  "mezcla ambos países; no debe usarse."]
    sg = leer(R / "resultados_segmentacion.json")
    if sg:
        s256 = leer(R / "resultados_segmentacion_256.json")
        L += ["\n## 6. Segmentación automática de la conjuntiva (LinkNet + MobileNetV2, RF03 / CP-02)\n",
              f"Eyes-defy-anemia, {sg['n']} fotos con máscara manual; validación cruzada de 5 particiones por paciente.\n",
              "| Métrica | Valor |", "|---|---|",
              f"| IoU medio (mediana; p10) | {sg['iou_media']:.3f} ({sg['iou_mediana']:.3f}; {sg['iou_p10']:.3f}) |",
              f"| Dice medio | {sg['dice_media']:.3f} |",
              f"| Fotos con IoU ≥ 0.80 (criterio CP-02) | {pct(sg['fraccion_iou_ge_0.80'])} |",
              f"| IoU Italia / India | {sg['iou_por_pais'].get('Italy', float('nan')):.3f} / {sg['iou_por_pais'].get('India', float('nan')):.3f} |",
              f"| Correlación del color, máscara automática vs manual | "
              f"{min(sg['correlacion_color_auto_vs_manual'].values()):.2f}–{max(sg['correlacion_color_auto_vs_manual'].values()):.2f} |",
              f"| AUC de anemia (dentro de Eyes) con máscara manual / automática | "
              f"{sg.get('auc_color_mascara_manual', float('nan')):.3f} / {sg.get('auc_color_mascara_automatica', float('nan')):.3f} |",
              f"| TFLite | {sg['tflite_kb'] / 1024:.1f} MB; {sg['tflite_ms_mediana_cpu_pc']:.0f} ms en CPU de PC |"]
        if s256:
            L.append(f"\nComparación: a 256 px el IoU medio fue {s256['iou_media']:.3f}.")
        L.append("\nLectura: no alcanza el IoU ≥ 0.80 de CP-02, pero el error de borde casi no afecta a la tarea: el detector "
                 "de anemia rinde igual con la máscara automática que con la manual. Las fallas graves (segmentar el iris) "
                 "ocurren con el párpado poco bajado y se filtran con la confianza de la segmentación.")
    cm = leer(R / "resultados_calibracion_multidominio.json")
    if cm:
        L += ["\n## 7. Modelo calibrable por dispositivo (regresión logística multidominio)\n",
              "Entrenado con CP-AnemiC, Eyes-Italia y Eyes-India, cada dominio estandarizado con sus propias fotos "
              "(= calibración sin etiquetas). Evaluación dejando un dominio fuera; umbral único elegido con esas "
              "predicciones fuera de dominio para sensibilidad ≥ 85 %.\n",
              "| Dominio de prueba (prevalencia) | AUC | Sensibilidad | Especificidad |", "|---|---|---|---|"]
        for k, d in cm["multidominio_dejar_uno_fuera"].items():
            L.append(f"| {k} ({pct(d['prevalencia'])}) | {d['auc']:.3f} | {pct(d['sens'])} | {pct(d['esp'])} |")
        L.append("\nLectura: el ordenamiento se transfiere bien a Italia y de forma moderada a India y a niños; el umbral "
                 "común sacrifica mucha especificidad cuando la prevalencia del sitio es muy distinta (Italia 19 %). "
                 "En campo, el umbral debería ajustarse con un pequeño piloto local con hemoglobina.")
    (R / "RESULTADOS.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
