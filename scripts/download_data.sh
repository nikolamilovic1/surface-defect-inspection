#!/usr/bin/env bash
# Download KolektorSDD2 (853 MB) from its authors, verify the checksum, and unpack it to data/KolektorSDD2.
# License: CC BY-NC-SA 4.0, © Kolektor Group / ViCoS, University of Ljubljana.
set -euo pipefail
cd "$(dirname "$0")/.."
URL="https://data.vicos.si/datasets/KSDD/KolektorSDD2.zip"
SHA256="edcdb486809b24f1d17b785e30c52fafc5999554dd5fe18ddf77b61ceb6f36a8"
mkdir -p data/raw
if [ ! -f data/raw/KolektorSDD2.zip ]; then
  curl -L --fail -o data/raw/KolektorSDD2.zip "$URL"
fi
echo "$SHA256  data/raw/KolektorSDD2.zip" | sha256sum --check
rm -rf data/KolektorSDD2.tmp && mkdir -p data/KolektorSDD2.tmp
unzip -q data/raw/KolektorSDD2.zip -d data/KolektorSDD2.tmp
rm -rf data/KolektorSDD2 && mv data/KolektorSDD2.tmp data/KolektorSDD2
echo "data/KolektorSDD2: $(ls data/KolektorSDD2/train | grep -c _GT) training and $(ls data/KolektorSDD2/test | grep -c _GT) test masks"
