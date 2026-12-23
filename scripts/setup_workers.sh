#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
echo "==> Initializing Musica v2.0 isolated uv workers under ${ROOT_DIR}/workers"

for w in ml_demucs ml_piano ml_basicpitch ml_mt3 ml_lyrics ml_seedvc ml_rvc gpl_synth_worker; do
  if [ -f "${ROOT_DIR}/workers/${w}/pyproject.toml" ]; then
    echo "--> Syncing worker: ${w}"
    (cd "${ROOT_DIR}/workers/${w}" && uv sync)
  fi
done

# Non-invasive clone of official Apache-2.0 Plachtaa/seed-vc repository for ml_seedvc black-box CLI
SEEDVC_UPSTREAM="${ROOT_DIR}/workers/ml_seedvc/_upstream/seed-vc"
if [ ! -f "${SEEDVC_UPSTREAM}/inference.py" ]; then
  echo "--> Cloning official Apache-2.0 Plachtaa/seed-vc upstream repository..."
  mkdir -p "$(dirname "${SEEDVC_UPSTREAM}")"
  git clone --depth 1 https://github.com/Plachtaa/seed-vc.git "${SEEDVC_UPSTREAM}"
fi

# Non-invasive clone of official MIT IAHispano/Applio repository for ml_rvc black-box CLI (zero fairseq!)
RVC_UPSTREAM="${ROOT_DIR}/workers/ml_rvc/_upstream/Applio"
if [ ! -f "${RVC_UPSTREAM}/core.py" ]; then
  echo "--> Cloning official MIT IAHispano/Applio (RVC v2) upstream repository..."
  mkdir -p "$(dirname "${RVC_UPSTREAM}")"
  git clone --depth 1 https://github.com/IAHispano/Applio.git "${RVC_UPSTREAM}"
fi

# Copy only anonymous s1..s4 reference clips (never celebrity/character samples) into assets/vc_references/
VC_REF_DIR="${ROOT_DIR}/assets/vc_references"
mkdir -p "${VC_REF_DIR}" "${ROOT_DIR}/assets/rvc_models"
if [ -d "${SEEDVC_UPSTREAM}/examples/reference" ]; then
  for ref_wav in "${SEEDVC_UPSTREAM}"/examples/reference/s[1-4]p[1-2].wav; do
    [ -e "${ref_wav}" ] || continue
    base_name="$(basename "${ref_wav}")"
    if [ ! -f "${VC_REF_DIR}/seedvc_${base_name}" ]; then
      cp "${ref_wav}" "${VC_REF_DIR}/seedvc_${base_name}"
    fi
  done
fi

# Warmup & pre-download Seed-VC + RVC v2 base weights when --skip-weights is not passed
if [[ "${1:-}" != "--skip-weights" ]]; then
  if [ -x "${ROOT_DIR}/workers/ml_seedvc/.venv/bin/python" ]; then
    echo "--> Warming up Seed-VC checkpoints (HuggingFace)..."
    "${ROOT_DIR}/workers/ml_seedvc/.venv/bin/python" "${ROOT_DIR}/workers/ml_seedvc/run.py" --warmup || \
      echo "WARN: Seed-VC weight warmup skipped (will retry automatically on first inference)"
  fi
  if [ -x "${ROOT_DIR}/workers/ml_rvc/.venv/bin/python" ]; then
    echo "--> Warming up RVC v2 base models (ContentVec + RMVPE)..."
    "${ROOT_DIR}/workers/ml_rvc/.venv/bin/python" "${ROOT_DIR}/workers/ml_rvc/run.py" --warmup || \
      echo "WARN: RVC v2 base weight warmup skipped (will retry automatically on first inference)"
  fi
fi

SF_DIR="${ROOT_DIR}/assets/soundfonts"
mkdir -p "${SF_DIR}"
if [ ! -f "${SF_DIR}/MuseScore_General.sf2" ]; then
  echo "--> Downloading MIT-licensed MuseScore_General.sf2 SoundFont..."
  curl -fL "https://ftp.osuosl.org/pub/musescore/soundfont/MuseScore_General/MuseScore_General.sf2" \
    -o "${SF_DIR}/MuseScore_General.sf2" || echo "WARN: SoundFont download skipped (check network)"
fi

echo "==> Done! Check /api/v1/system/capabilities and /api/v1/system/timbres after starting backend."
