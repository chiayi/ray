"""Dedicated per-process rotating JSONL log handler for Ray structured logging.

Design properties:
- Writes one JSON record per line to a dedicated ``.jsonl`` file inside the local
  Ray session logs directory, keeping ``stdout``/``stderr`` plain text by default.
- Matches each worker/actor's stdout/stderr log stem (``<stem>.jsonl``) and uses
  ``driver-<job_id>-<pid>.jsonl`` for driver processes.
- Self-rotates by default via ``RotatingFileHandler`` to bound per-file disk usage.
- Enforces child-process isolation by guarding writes, flushes, and rotation with
  the creating process's PID so forked subprocesses (e.g. DataLoader or vLLM child
  processes) never write to or rotate the parent's JSONL file.
- Resolves the session log file lazily so drivers can configure logging before
  ``ray.init()`` finishes connecting to the cluster.
"""

import logging
import logging.handlers
import os
from typing import Iterable, Optional

import ray
from ray._common.filters import CoreContextFilter
from ray._common.formatters import JSONFormatter
from ray._common.logging_constants import LogKey
from ray._common.logging_identity import (
    get_core_logging_context,
    get_process_log_identifier,
)
from ray._common.ray_constants import (
    LOGGING_ROTATE_BACKUP_COUNT,
    LOGGING_ROTATE_BYTES,
)
from ray.util.annotations import PublicAPI

RAY_STRUCTURED_LOG_MAX_BYTES_ENV_VAR = "RAY_STRUCTURED_LOG_MAX_BYTES"
RAY_STRUCTURED_LOG_BACKUP_COUNT_ENV_VAR = "RAY_STRUCTURED_LOG_BACKUP_COUNT"


def _resolve_rotation_settings(
    max_bytes: Optional[int] = None,
    backup_count: Optional[int] = None,
) -> tuple:
    """Resolve per-file JSONL rotation limits with sensible bounded defaults."""
    if max_bytes is None:
        raw_max_bytes = os.environ.get(RAY_STRUCTURED_LOG_MAX_BYTES_ENV_VAR)
        if raw_max_bytes is not None:
            max_bytes = int(raw_max_bytes)
        else:
            raw_ray_rotation = os.environ.get("RAY_ROTATION_MAX_BYTES")
            if raw_ray_rotation is not None and int(raw_ray_rotation) > 0:
                max_bytes = int(raw_ray_rotation)
            else:
                max_bytes = LOGGING_ROTATE_BYTES

    if backup_count is None:
        raw_backup = os.environ.get(RAY_STRUCTURED_LOG_BACKUP_COUNT_ENV_VAR)
        if raw_backup is not None:
            backup_count = int(raw_backup)
        else:
            raw_ray_backup = os.environ.get("RAY_ROTATION_BACKUP_COUNT")
            if raw_ray_backup is not None and int(raw_ray_backup) >= 0:
                backup_count = int(raw_ray_backup)
            else:
                backup_count = LOGGING_ROTATE_BACKUP_COUNT

    return max_bytes, backup_count


def resolve_structured_log_path() -> Optional[str]:
    """Resolve the dedicated per-process ``.jsonl`` path in the session logs dir.

    Returns ``None`` if Ray has not finished initializing the local session node
    and runtime context yet.
    """
    if not ray.is_initialized():
        return None

    global_node = getattr(ray._private.worker, "_global_node", None)
    if global_node is None:
        return None

    logs_dir = global_node.get_logs_dir_path()
    if not logs_dir:
        return None

    worker = getattr(ray._private.worker, "global_worker", None)
    if worker is not None and worker.mode == ray.WORKER_MODE:
        # Prefer the exact .out filepath stem assigned by default_worker.py /
        # CoreWorker so worker-<...>.jsonl always matches worker-<...>.out/.err.
        out_path = worker.get_out_file_path()
        if out_path:
            stem, _ = os.path.splitext(out_path)
            return f"{stem}.jsonl"

        context = get_core_logging_context()
        job_id = context.get(LogKey.JOB_ID.value) or os.environ.get("RAY_JOB_ID", "")
        identifier = get_process_log_identifier()
        parts = ["worker", identifier]
        if job_id:
            parts.append(str(job_id))
        parts.append(str(os.getpid()))
        return os.path.join(logs_dir, "-".join(parts) + ".jsonl")

    # Driver (SCRIPT_MODE) process.
    context = get_core_logging_context()
    job_id = context.get(LogKey.JOB_ID.value) or "unknown"
    return os.path.join(logs_dir, f"driver-{job_id}-{os.getpid()}.jsonl")


@PublicAPI(stability="alpha")
class StructuredJSONLHandler(logging.Handler):
    """Self-rotating, fork-safe JSONL handler for Ray structured Python logs.

    Can be attached directly to custom loggers or managed automatically by
    ``ray.init(logging_config=LoggingConfig(encoding="JSON"))``.

    Args:
        filepath: Optional explicit path to a ``.jsonl`` file. When omitted, the
            handler resolves the per-process path in Ray's session logs directory
            once Ray is initialized.
        max_bytes: Per-file rotation threshold in bytes. Defaults to
            ``RAY_STRUCTURED_LOG_MAX_BYTES``, ``RAY_ROTATION_MAX_BYTES`` (if > 0),
            or ``LOGGING_ROTATE_BYTES`` (512 MiB).
        backup_count: Number of rotated ``.jsonl.<n>`` backups to retain.
            Defaults to ``RAY_STRUCTURED_LOG_BACKUP_COUNT``,
            ``RAY_ROTATION_BACKUP_COUNT``, or ``LOGGING_ROTATE_BACKUP_COUNT`` (5).
        additional_log_standard_attrs: Optional standard Python LogRecord attribute
            names to include in JSON output when using the default formatter.
        add_core_context_filter: Whether to attach ``CoreContextFilter`` by default.
        level: Logging level threshold for this handler.
    """

    def __init__(
        self,
        filepath: Optional[str] = None,
        *,
        max_bytes: Optional[int] = None,
        backup_count: Optional[int] = None,
        additional_log_standard_attrs: Optional[Iterable[str]] = None,
        add_core_context_filter: bool = True,
        level: int = logging.NOTSET,
    ):
        super().__init__(level=level)
        self._owner_pid = os.getpid()
        self._explicit_filepath = filepath
        self._max_bytes, self._backup_count = _resolve_rotation_settings(
            max_bytes=max_bytes,
            backup_count=backup_count,
        )
        self._file_handler: Optional[logging.handlers.RotatingFileHandler] = None
        self._resolved_path: Optional[str] = filepath

        formatter = JSONFormatter()
        if additional_log_standard_attrs:
            formatter.set_additional_log_standard_attrs(
                list(additional_log_standard_attrs)
            )
        self.setFormatter(formatter)

        if add_core_context_filter:
            self.addFilter(CoreContextFilter())

    @property
    def owner_pid(self) -> int:
        return self._owner_pid

    @property
    def log_file_path(self) -> Optional[str]:
        return self._resolved_path

    def _is_owner_process(self) -> bool:
        return os.getpid() == self._owner_pid

    def ensure_initialized(self) -> Optional[str]:
        """Resolve the JSONL file path and prepare the rotating handler if ready."""
        if not self._is_owner_process():
            return None
        if self._file_handler is not None:
            return self._resolved_path

        path = self._explicit_filepath or resolve_structured_log_path()
        if not path:
            return None

        log_dir = os.path.dirname(path)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)

        self._resolved_path = path
        self._file_handler = logging.handlers.RotatingFileHandler(
            path,
            mode="a",
            maxBytes=self._max_bytes,
            backupCount=self._backup_count,
            encoding="utf-8",
            delay=True,
        )
        if self.formatter is not None:
            self._file_handler.setFormatter(self.formatter)
        self._file_handler.setLevel(self.level)
        return self._resolved_path

    def setFormatter(self, fmt: Optional[logging.Formatter]) -> None:
        super().setFormatter(fmt)
        if self._file_handler is not None:
            self._file_handler.setFormatter(fmt)

    def setLevel(self, level) -> None:
        super().setLevel(level)
        if self._file_handler is not None:
            self._file_handler.setLevel(level)

    def emit(self, record: logging.LogRecord) -> None:
        # Strict child-process isolation: forked children inherit handler objects
        # from the parent process and must never write to or rotate the parent's
        # JSONL file.
        if not self._is_owner_process():
            return

        if self._file_handler is None:
            self.ensure_initialized()
        if self._file_handler is None:
            return

        try:
            self._file_handler.emit(record)
        except Exception:
            self.handleError(record)

    def flush(self) -> None:
        if not self._is_owner_process():
            return
        self.acquire()
        try:
            if self._file_handler is not None:
                self._file_handler.flush()
        finally:
            self.release()

    def close(self) -> None:
        self.acquire()
        try:
            if self._file_handler is not None:
                if self._is_owner_process():
                    try:
                        self._file_handler.flush()
                    finally:
                        self._file_handler.close()
                self._file_handler = None
            super().close()
        finally:
            self.release()
