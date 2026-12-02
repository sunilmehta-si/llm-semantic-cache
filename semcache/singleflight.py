"""Single-flight: when many identical requests miss at once, one goes to the model and the rest wait for it.

Without this, a cold cache in front of a popular question sends every concurrent copy to the GPU: 50 users asking
the same thing in the same second cost 50 generations, then all 50 write the same answer.

The call runs as its own task, so a caller that disconnects does not cancel the generation the others wait on.
"""
import asyncio


class SingleFlight:
    def __init__(self):
        self._tasks: dict[str, asyncio.Task] = {}

    async def do(self, key: str, fn) -> tuple[object, bool]:
        """Run fn() once per key at a time. Returns (result, shared), shared being True for callers that waited."""
        task = self._tasks.get(key)
        shared = task is not None
        if task is None:
            task = asyncio.ensure_future(fn())
            self._tasks[key] = task
            task.add_done_callback(lambda t, k=key: self._done(k, t))
        return await asyncio.shield(task), shared

    def _done(self, key: str, task: asyncio.Task):
        if self._tasks.get(key) is task:
            del self._tasks[key]
        if not task.cancelled():
            task.exception()  # retrieved, so a failure nobody awaited does not log "never retrieved"

    def in_flight(self) -> int:
        return len(self._tasks)
