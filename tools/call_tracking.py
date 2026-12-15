"""Opt-in, invocation-level tracing of investigation tools.

The collector is scoped to one execution context: it is inactive in ordinary
runs. The basic collector records names only; detailed argument capture is
explicitly opted into and remains in memory, including the caller and normal
return status. Separate execution capture records only
completion outcomes and error types.
"""
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from inspect import signature
from time import perf_counter
from typing import Any, ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")
_active_calls: ContextVar[list[str] | None] = ContextVar("sentinelops_tool_calls", default=None)


@dataclass
class ToolInvocation:
    name: str
    # Bound arguments include defaults. None indicates an invalid signature.
    arguments: dict[str, Any] | None
    caller: str | None = None
    returned: bool | None = None


_active_caller: ContextVar[str | None] = ContextVar("sentinelops_tool_caller", default=None)


@contextmanager
def tool_caller(node: str) -> Iterator[None]:
    """Attribute tracked tool calls to the actual executing graph node."""
    token = _active_caller.set(node)
    try:
        yield
    finally:
        _active_caller.reset(token)


_active_invocations: ContextVar[list[ToolInvocation] | None] = ContextVar(
    "sentinelops_tool_invocations", default=None,
)



@dataclass(frozen=True)
class ToolExecution:
    name: str
    returned: bool
    error_type: str | None
    duration_ms: float


_active_executions: ContextVar[list[ToolExecution] | None] = ContextVar(
    "sentinelops_tool_executions", default=None,
)


@contextmanager
def capture_tool_executions() -> Iterator[list[ToolExecution]]:
    """Capture actual completion outcomes, without storing results or arguments."""
    executions: list[ToolExecution] = []
    token = _active_executions.set(executions)
    try:
        yield executions
    finally:
        _active_executions.reset(token)


@contextmanager
def capture_tool_invocations() -> Iterator[list[ToolInvocation]]:
    """Capture argument bindings in memory, without exporting payloads."""
    invocations: list[ToolInvocation] = []
    token = _active_invocations.set(invocations)
    try:
        yield invocations
    finally:
        _active_invocations.reset(token)


@contextmanager
def capture_tool_calls() -> Iterator[list[str]]:
    """Capture attempted tool invocations, including invocations that raise."""
    calls: list[str] = []
    token = _active_calls.set(calls)
    try:
        yield calls
    finally:
        _active_calls.reset(token)


def tracked_tool[**P, R](tool: Callable[P, R]) -> Callable[P, R]:
    """Record an actual invocation without changing tool behavior."""
    tool_signature = signature(tool)

    @wraps(tool)
    def run(*args: P.args, **kwargs: P.kwargs) -> R:
        calls = _active_calls.get()
        if calls is not None:
            calls.append(tool.__name__)
        invocations = _active_invocations.get()
        invocation = None
        if invocations is not None:
            try:
                bound = tool_signature.bind(*args, **kwargs)
                bound.apply_defaults()
                arguments = dict(bound.arguments)
            except TypeError:
                # Preserve the real tool's exception behavior.
                arguments = None
            invocation = ToolInvocation(tool.__name__, arguments, _active_caller.get())
            invocations.append(invocation)
        executions = _active_executions.get()
        if executions is None and invocation is None:
            return tool(*args, **kwargs)

        started = perf_counter()
        try:
            result = tool(*args, **kwargs)
        except BaseException as exc:
            if invocation is not None:
                invocation.returned = False
            if executions is not None:
                executions.append(ToolExecution(
                    tool.__name__, False, type(exc).__name__, (perf_counter() - started) * 1000,
                ))
            raise
        if invocation is not None:
            invocation.returned = True
        if executions is not None:
            executions.append(ToolExecution(
                tool.__name__, True, None, (perf_counter() - started) * 1000,
            ))
        return result

    return run
