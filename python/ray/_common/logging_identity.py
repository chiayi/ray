"""Version-agnostic Ray runtime identity helpers for structured logging.

Routes runtime context lookups through a single adapter so Ray 2.x and Ray 3.0
can share logging filters, formatters, and library log naming without crashing
when version-specific identity APIs (such as worker_id or task_func_name on
Ray 3.0) are absent or raise NotImplementedError.
"""

import os
from typing import Any, Callable, Dict, Optional

import ray
from ray._common.logging_constants import LogKey


def _safe_runtime_attr(getter: Callable[[], Any]) -> Optional[Any]:
    """Call a runtime_context getter, returning None if unsupported or empty."""
    try:
        value = getter()
    except (NotImplementedError, AttributeError):
        return None
    if value is None or value == "":
        return None
    return value


def _is_worker_mode(runtime_context: Any) -> bool:
    """Return True when executing inside a Ray worker/actor process."""
    worker = getattr(runtime_context, "worker", None)
    if worker is not None:
        return getattr(worker, "mode", None) == ray.WORKER_MODE
    # Fallback for runtimes where worker mode is exposed via runtime_context directly.
    return bool(getattr(runtime_context, "is_worker", False))


def get_core_logging_context() -> Dict[str, Any]:
    """Return version-safe Ray core logging identity fields for the current process.

    Process-level IDs (job_id, node_id, and worker_id when supported) are populated
    on every record. On worker/actor processes, actor and active task metadata are
    added when present. Fields unavailable in the current Ray version (e.g.
    worker_id or task_func_name raising NotImplementedError on Ray 3.0) are omitted.
    """
    if not ray.is_initialized():
        return {}

    runtime_context = ray.get_runtime_context()
    context: Dict[str, Any] = {}

    process_getters = (
        (LogKey.JOB_ID.value, getattr(runtime_context, "get_job_id", None)),
        (LogKey.WORKER_ID.value, getattr(runtime_context, "get_worker_id", None)),
        (LogKey.NODE_ID.value, getattr(runtime_context, "get_node_id", None)),
    )
    for key, getter in process_getters:
        if getter is not None:
            value = _safe_runtime_attr(getter)
            if value is not None:
                context[key] = value

    if _is_worker_mode(runtime_context):
        worker_getters = (
            (LogKey.ACTOR_ID.value, getattr(runtime_context, "get_actor_id", None)),
            (LogKey.TASK_ID.value, getattr(runtime_context, "get_task_id", None)),
            (LogKey.TASK_NAME.value, getattr(runtime_context, "get_task_name", None)),
            (
                LogKey.TASK_FUNCTION_NAME.value,
                getattr(runtime_context, "get_task_function_name", None),
            ),
            (LogKey.ACTOR_NAME.value, getattr(runtime_context, "get_actor_name", None)),
        )
        for key, getter in worker_getters:
            if getter is not None:
                value = _safe_runtime_attr(getter)
                if value is not None:
                    context[key] = value

    return context


def get_process_log_identifier() -> str:
    """Return a stable per-process filename identifier across Ray 2.x and 3.0.

    Uses worker_id on Ray 2.x (preserving existing filenames), falling back to
    actor_id and finally ``pid-<pid>`` when worker_id is unavailable (e.g. Ray 3.0).
    """
    if ray.is_initialized():
        runtime_context = ray.get_runtime_context()
        for getter_name in ("get_worker_id", "get_actor_id"):
            getter = getattr(runtime_context, getter_name, None)
            if getter is not None:
                value = _safe_runtime_attr(getter)
                if value is not None:
                    return str(value)
    return f"pid-{os.getpid()}"
