"""Opt-in, invocation-level tracing of investigation tools.

The collector is scoped to one execution context: it is inactive in ordinary
runs and records tool names only, not incident payloads or tool arguments.
"""
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from typing import ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")
_active_calls: ContextVar[list[str] | None] = ContextVar("sentinelops_tool_calls", default=None)


@contextmanager
def capture_tool_calls() -> Iterator[list[str]]:
    """Capture attempted tool invocations, including invocations that raise."""
    calls: list[str] = []
    token = _active_calls.set(calls)
    try:
        yield calls
    finally:
        _active_calls.reset(token)


def tracked_tool(tool: Callable[P, R]) -> Callable[P, R]:
    """Record an actual invocation without changing tool behavior."""
    @wraps(tool)
    def run(*args: P.args, **kwargs: P.kwargs) -> R:
        calls = _active_calls.get()
        if calls is not None:
            calls.append(tool.__name__)
        return tool(*args, **kwargs)

    return run
