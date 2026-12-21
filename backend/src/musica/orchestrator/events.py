"""Async pub-sub event bus powering SSE real-time job progress streaming."""

from __future__ import annotations

import asyncio
import contextlib
from collections import defaultdict, deque
from collections.abc import AsyncIterator

from musica.domain.models import JobEvent


class EventBus:
    """In-memory per-job broadcaster with bounded replay history."""

    def __init__(self, history_size: int = 64) -> None:
        self._history: dict[str, deque[JobEvent]] = defaultdict(lambda: deque(maxlen=history_size))
        self._subscribers: dict[str, set[asyncio.Queue[JobEvent]]] = defaultdict(set)

    async def publish(self, event: JobEvent) -> None:
        self._history[event.job_id].append(event)
        for queue in list(self._subscribers.get(event.job_id, ())):
            with contextlib.suppress(asyncio.QueueFull):
                queue.put_nowait(event)

    async def subscribe(self, job_id: str) -> AsyncIterator[JobEvent]:
        queue: asyncio.Queue[JobEvent] = asyncio.Queue(maxsize=128)
        # Replay recent history first
        for past in list(self._history.get(job_id, ())):
            queue.put_nowait(past)
        self._subscribers[job_id].add(queue)
        try:
            while True:
                yield await queue.get()
        finally:
            self._subscribers[job_id].discard(queue)
            if not self._subscribers[job_id]:
                self._subscribers.pop(job_id, None)
