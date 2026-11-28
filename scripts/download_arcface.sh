#!/usr/bin/env bash
# Descarga el modelo ArcFace preentrenado (InsightFace buffalo_s, licencia sólo para
# investigación no comercial) y registra su hash para trazabilidad.
set -euo pipefail
DEST=${1:-models_ext}
URL=https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_s.zip
mkdir -p "$DEST"
if [ ! -f "$DEST/w600k_mbf.onnx" ]; then
  curl -fsSL --retry 3 -o /tmp/buffalo_s.zip "$URL"
  unzip -o -q /tmp/buffalo_s.zip -d /tmp/buffalo_s
  find /tmp/buffalo_s -name w600k_mbf.onnx -exec cp {} "$DEST/" \;
fi
test -f "$DEST/w600k_mbf.onnx"
sha256sum "$DEST/w600k_mbf.onnx" | tee "$DEST/w600k_mbf.onnx.sha256"
