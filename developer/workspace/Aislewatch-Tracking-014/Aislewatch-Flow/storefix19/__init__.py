"""Isolated storage recovery HTTP tests. Never launched by the store."""
from contextvars import ContextVar

_scratch_home = ContextVar("storagefix19_scratch", default=None)
