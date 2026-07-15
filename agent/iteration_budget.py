"""Per-agent iteration budget — thread-safe consume/refund counter.

Extracted from ``run_agent.py``.
"""
from __future__ import annotations
import threading

class IterationBudget:
    """Thread-safe iteration counter for an agent."""
    def __init__(self, max_total:int):
        self.max_total=max_total
        self._used=0
        self._lock=threading.Lock()

    def consume(self)->bool:
        """Try to consume one iteration. Returns True if allowed."""
        with self._lock:
            if self._used>=self.max_total:
                return False
            self._used+=1
            return True

    def refund(self)->None:
        """Give back one iteration (e.g. execute_code turns)."""
        with self._lock:
            if self._used>0:
                self._used-=1

    @property
    def used(self)->int:
        with self._lock:
            return self._used

    @property
    def remaining(self)->int:
        with self._lock:
            return max(0,self.max_total-self._used)

class ApiCallBudget:
    """Session-wide API-call ceiling."""
    def __init__(self,max_total:int):
        self.max_total=max_total if max_total and max_total>0 else 0
        self._used=0
        self._lock=threading.Lock()

    def consume(self)->bool:
        """Try to consume one API call. Returns True if allowed."""
        with self._lock:
            if self.max_total and self._used>=self.max_total:
                return False
            self._used+=1
            return True

    @property
    def used(self)->int:
        with self._lock:
            return self._used

    @property
    def remaining(self)->int:
        if not self.max_total:
            return 2**31
        with self._lock:
            return max(0,self.max_total-self._used)

__all__=["IterationBudget","ApiCallBudget"]
