#!/usr/bin/env bash
# Experimentos CNN de la versión 1.0 (desde codigo_tesis). Registros en resultados/logs/.
set -u
export PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python.exe
FILTRO="oneDNN|TensorSpec|absl|flatbuffer|^  [0-9]+:"
for exp in "--preproc clahe" "--preproc ninguno" "--entrada silueta" "--mezclar"; do
  nombre=$(echo "$exp" | tr -d ' -')
  $PY scripts/03_entrenar_cnn.py $exp --sin-modelo-final "$@" 2>&1 | grep -vE "$FILTRO" > "resultados/logs/cnn_$nombre.log"
  echo "FIN $nombre"; grep -E "pliegue|auc_oof" "resultados/logs/cnn_$nombre.log"
done
