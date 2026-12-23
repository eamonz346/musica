"""FastAPI dependency wiring for app-scoped orchestrator, repository, and event bus."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from fastapi import Request

from musica.adapters.base import BaseAdapter
from musica.adapters.registry import AdapterRegistry
from musica.ai_providers import AIProviderStore
from musica.config import Settings
from musica.db.repository import JobRepository
from musica.orchestrator.engine import PipelineOrchestrator
from musica.orchestrator.events import EventBus


@dataclass
class AppContainer:
    settings: Settings
    repo: JobRepository
    ai_store: AIProviderStore
    events: EventBus
    registry: AdapterRegistry
    orchestrator: PipelineOrchestrator
    shutdown_event: asyncio.Event = field(default_factory=asyncio.Event)


def build_container(
    settings: Settings,
    adapter_overrides: dict[int, BaseAdapter] | None = None,
) -> AppContainer:
    settings.ensure_dirs()
    repo = JobRepository(settings.db_path, settings.jobs_dir)
    ai_store = AIProviderStore(settings.db_path)
    events = EventBus()
    registry = AdapterRegistry(adapter_overrides=adapter_overrides, ai_store=ai_store)
    orchestrator = PipelineOrchestrator(settings, repo, events, registry, ai_store=ai_store)
    return AppContainer(
        settings=settings,
        repo=repo,
        ai_store=ai_store,
        events=events,
        registry=registry,
        orchestrator=orchestrator,
    )


def get_container(request: Request) -> AppContainer:
    container: AppContainer = request.app.state.container
    return container
