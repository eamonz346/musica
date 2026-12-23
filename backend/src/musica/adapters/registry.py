"""Central Adapter Registry & System Capability Discovery (100% Real Open-Source Engines)."""

from __future__ import annotations

import shutil
import subprocess

from musica.adapters.base import BaseAdapter
from musica.adapters.s1_preprocess import PreprocessAdapter
from musica.adapters.s2_demucs import DemucsAdapter
from musica.adapters.s3_transcribe import TranscriptionAdapter
from musica.adapters.s4_theory import TheoryPostProcessAdapter
from musica.adapters.s5_ai_review import AIReviewAdapter
from musica.adapters.s6_export import ScoreExportAdapter
from musica.adapters.s7_remake import HybridRemakeAdapter, find_soundfonts
from musica.ai_providers import AIProviderStore
from musica.config import Settings
from musica.domain.models import SystemCapabilities
from musica.timbre_service import build_timbre_catalog


def _probe_gpu() -> tuple[bool, str | None]:
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return False, None
    try:
        out = subprocess.check_output(
            [nvidia_smi, "--query-gpu=name,memory.total", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            timeout=3,
            text=True,
        ).strip()
        if out:
            return True, out.splitlines()[0]
    except Exception:
        pass
    return False, None


class AdapterRegistry:
    """Resolves real Stage 1-7 non-invasive adapters and exposes live system capabilities."""

    def __init__(
        self,
        adapter_overrides: dict[int, BaseAdapter] | None = None,
        *,
        ai_store: AIProviderStore | None = None,
    ) -> None:
        self._ai_store = ai_store
        self._adapters: dict[int, BaseAdapter] = {
            1: PreprocessAdapter(),
            2: DemucsAdapter(),
            3: TranscriptionAdapter(),
            4: TheoryPostProcessAdapter(),
            5: AIReviewAdapter(ai_store=ai_store),
            6: ScoreExportAdapter(),
            7: HybridRemakeAdapter(),
        }
        if adapter_overrides:
            self._adapters.update(adapter_overrides)

    def get_stage_adapter(self, stage: int, _settings: Settings) -> BaseAdapter:
        return self._adapters[stage]

    def system_capabilities(self, settings: Settings) -> SystemCapabilities:
        gpu_ok, gpu_name = _probe_gpu()
        adapters = [
            self.get_stage_adapter(stage, settings).healthcheck(settings)
            for stage in range(1, 8)
        ]
        store = self._ai_store or AIProviderStore(settings.db_path)
        gemini_cfg = store.resolve("gemini", settings)
        gpt_cfg = store.resolve("gpt63a", settings)
        ai_providers = {
            "gemini": gemini_cfg.configured,
            "gpt63a": gpt_cfg.configured,
        }
        ai_provider_models: dict[str, str] = {}
        if gemini_cfg.model:
            ai_provider_models["gemini"] = gemini_cfg.model
        if gpt_cfg.model:
            ai_provider_models["gpt63a"] = gpt_cfg.model
        sfs = sorted(find_soundfonts(settings).keys())
        cat = build_timbre_catalog(settings)
        return SystemCapabilities(
            gpu_available=gpu_ok,
            gpu_name=gpu_name,
            ai_providers=ai_providers,
            ai_provider_models=ai_provider_models,
            available_soundfonts=sfs,
            rvc_available=cat.rvc_available,
            seed_vc_available=cat.seed_vc_available,
            adapters=adapters,
        )
