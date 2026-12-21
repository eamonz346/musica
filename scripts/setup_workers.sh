#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
echo "==> Initializing Musica isolated uv workers under ${ROOT_DIR}/workers"

for w in ml_demucs ml_piano ml_basicpitch ml_mt3 ml_lyrics gpl_synth_worker; do
  if [ -f "${ROOT_DIR}/workers/${w}/pyproject.toml" ]; then
    echo "--> Syncing worker: ${w}"
    (cd "${ROOT_DIR}/workers/${w}" && uv sync)
  fi
done

SF_DIR="${ROOT_DIR}/assets/soundfonts"
mkdir -p "${SF_DIR}"
if [ ! -f "${SF_DIR}/MuseScore_General.sf2" ]; then
  echo "--> Downloading MIT-licensed MuseScore_General.sf2 SoundFont..."
  curl -fL "https://ftp.osuosl.org/pub/musescore/soundfont/MuseScore_General/MuseScore_General.sf2" \
    -o "${SF_DIR}/MuseScore_General.sf2" || echo "WARN: SoundFont download skipped (check network)"
fi

echo "==> Done! Check /api/v1/system/capabilities after starting backend."
