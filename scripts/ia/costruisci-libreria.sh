#!/bin/bash
# SPDX-License-Identifier: MIT
# Costruisce libneuron-ia (llama.cpp fissato + involucro C di native/neuron-ia) per UN sistema.
#   bash scripts/ia/costruisci-libreria.sh <cartella-llama.cpp> <cartella-uscita> [arm64|x86_64]
# Il sorgente di llama.cpp e l'uscita stanno FUORI da sourcecode/ (regola: nel sorgente solo codice):
# per esempio Neuron/IA-MOTORE/llama.cpp-1.1.1-dev e Neuron/IA-MOTORE/uscita-62e9a6c/macos-arm64.
# Il terzo argomento serve solo su Mac (arm64 con Metal, x86_64 solo CPU). Serve cmake.
set -euo pipefail
cd "$(dirname "$0")/../.."
LLAMA="${1:?manca la cartella di llama.cpp}"
OUT="${2:?manca la cartella di uscita}"
ARCH="${3:-}"
LLAMA="$(cd "$LLAMA" && pwd)"
mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd)"
VERS="$(basename "$LLAMA" | sed 's/^llama\.cpp-//')"
# l'impronta del commit sta nella cartella .git del sorgente scaricato, se c'è
if [ -d "$LLAMA/.git" ]; then VERS="$VERS $(git -C "$LLAMA" rev-parse --short=7 HEAD)"; fi
GEN=()
command -v ninja >/dev/null 2>&1 && GEN=(-G Ninja)
EXTRA=()
if [ "$(uname)" = "Darwin" ]; then
  EXTRA+=(-DCMAKE_OSX_DEPLOYMENT_TARGET=13.3)
  [ -n "$ARCH" ] && EXTRA+=(-DCMAKE_OSX_ARCHITECTURES="$ARCH")
  [ "$ARCH" = "x86_64" ] && EXTRA+=(-DGGML_METAL=OFF -DGGML_ACCELERATE=ON)
fi
B="$OUT/cmake-build"
cmake -S native/neuron-ia -B "$B" ${GEN[@]+"${GEN[@]}"} -DCMAKE_BUILD_TYPE=Release \
  -DNEURON_LLAMA_DIR="$LLAMA" -DNEURON_LLAMA_VERSIONE="$VERS" ${EXTRA[@]+"${EXTRA[@]}"} >"$OUT/cmake.log" 2>&1 || { tail -20 "$OUT/cmake.log"; exit 1; }
cmake --build "$B" --target neuron-ia --config Release -j "$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)" >"$OUT/build.log" 2>&1 || { tail -30 "$OUT/build.log"; exit 1; }
TROVATA=0
for f in "$B"/libneuron-ia.dylib "$B"/libneuron-ia.so "$B"/neuron-ia.dll "$B"/Release/neuron-ia.dll; do
  if [ -f "$f" ]; then
    cp "$f" "$OUT/"; TROVATA=1
    echo "pronta: $OUT/$(basename "$f")"
    ( cd "$OUT" && shasum -a 256 "$(basename "$f")" 2>/dev/null || sha256sum "$(basename "$f")" )
  fi
done
[ "$TROVATA" = 1 ] || { echo "!!! la libreria non è stata prodotta (vedi $OUT/build.log)"; exit 1; }
