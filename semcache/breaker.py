"""A circuit breaker per upstream.

closed:    requests go through; consecutive failures are counted.
open:      after `failures` consecutive failures, requests skip this upstream for `reset_after` seconds, so a dead
           model server costs one fast decision instead of a timeout per request.
half-open: after that, one trial request goes through. Success closes the breaker; failure opens it again.
           A trial that never reports either (its caller was cancelled: a streaming client that hung up before the
           model answered) is given up after another `reset_after` seconds, and a new trial goes through. Without
           that the breaker stayed half-open with its one trial taken, and the upstream was skipped until a restart.
"""
import time


class CircuitBreaker:
    def __init__(self, failures: int, reset_after: float, clock=time.monotonic):
        self.failures, self.reset_after, self.clock = failures, reset_after, clock
        self.count = 0
        self.opened_at: float | None = None
        self.trial = False
        self.trial_at = 0.0

    @property
    def state(self) -> str:
        if self.opened_at is None:
            return "closed"
        return "half-open" if self.clock() - self.opened_at >= self.reset_after else "open"

    def allow(self) -> bool:
        s = self.state
        if s == "closed":
            return True
        if s == "half-open" and (not self.trial or self.clock() - self.trial_at >= self.reset_after):
            self.trial, self.trial_at = True, self.clock()
            return True
        return False

    def wait(self) -> float:
        """Seconds until allow() may let a request through again; 0 when it would now."""
        if self.opened_at is None:
            return 0.0
        since = self.trial_at if self.trial else self.opened_at
        return max(0.0, self.reset_after - (self.clock() - since))

    def success(self):
        self.count, self.opened_at, self.trial = 0, None, False

    def failure(self):
        if self.opened_at is not None and not self.trial:
            return   # a request sent before the breaker opened: it says nothing new, and must not put off the trial
        self.count += 1
        if self.trial or self.count >= self.failures:
            self.opened_at, self.trial = self.clock(), False
