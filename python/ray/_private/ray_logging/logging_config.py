import logging
import os
import sys
import threading
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field, fields
from typing import Dict, List, Optional, Set

from ray._common.filters import CoreContextFilter
from ray._common.formatters import JSONFormatter, TextFormatter
from ray._common.logging_constants import LOGRECORD_STANDARD_ATTRS
from ray._private.log import PlainRayHandler
from ray._private.ray_constants import LOGGER_FORMAT
from ray._private.ray_logging import default_impl
from ray._private.ray_logging.structured_handler import StructuredJSONLHandler
from ray.util.annotations import PublicAPI

RAY_LOGGING_LEGACY_STDERR_JSON_ENV_VAR = "RAY_LOGGING_LEGACY_STDERR_JSON"


class _DynamicStderrHandler(logging.StreamHandler):
    """StreamHandler that always resolves ``sys.stderr`` dynamically at emit time.

    Avoids holding a stale stream reference when ``sys.stderr`` is later rebound
    (e.g. worker stdio setup or test capture frameworks like pytest ``capsys``).
    """

    def __init__(self, level: int = logging.NOTSET):
        logging.Handler.__init__(self, level=level)

    @property
    def stream(self):
        return sys.stderr

    @stream.setter
    def stream(self, _value):
        pass


class LoggingConfigurator(ABC):
    @abstractmethod
    def get_supported_encodings(self) -> Set[str]:
        raise NotImplementedError

    @abstractmethod
    def configure(self, logging_config: "LoggingConfig"):
        raise NotImplementedError

    def reset(self) -> None:
        """Tear down handlers installed by ``configure`` and restore prior state."""
        pass

    def on_session_ready(self) -> None:
        """Called once the Ray session/core_worker is connected."""
        pass


class DefaultLoggingConfigurator(LoggingConfigurator):
    def __init__(self):
        self._lock = threading.RLock()
        self._supported_encodings = {"TEXT", "JSON"}
        self._active_handlers: List[logging.Handler] = []
        self._saved_state: Optional[Dict[str, object]] = None

    def get_supported_encodings(self) -> Set[str]:
        return set(self._supported_encodings)

    def _is_default_ray_handler(self, handler: logging.Handler) -> bool:
        return getattr(handler, "_ray_default_handler", False) or isinstance(
            handler, PlainRayHandler
        )

    def _remove_active_handlers_locked(self) -> None:
        root_logger = logging.getLogger()
        ray_logger = logging.getLogger("ray")
        for handler in self._active_handlers:
            if handler in root_logger.handlers:
                root_logger.removeHandler(handler)
            if handler in ray_logger.handlers:
                ray_logger.removeHandler(handler)
            try:
                handler.flush()
            except Exception:
                pass
            try:
                handler.close()
            except Exception:
                pass
        self._active_handlers.clear()

    def _build_handlers(self, logging_config: "LoggingConfig") -> List[logging.Handler]:
        handlers: List[logging.Handler] = []

        if logging_config.encoding == "TEXT":
            formatter = TextFormatter()
            formatter.set_additional_log_standard_attrs(
                list(logging_config.additional_log_standard_attrs)
            )
            stderr_handler = _DynamicStderrHandler()
            stderr_handler.setLevel(logging_config.log_level)
            stderr_handler.setFormatter(formatter)
            stderr_handler.addFilter(CoreContextFilter())
            handlers.append(stderr_handler)
        elif logging_config.encoding == "JSON":
            if logging_config._uses_stderr_json():
                # 2.x compatibility mode: write JSON directly to stderr instead of
                # creating a dedicated .jsonl file.
                formatter = JSONFormatter()
                formatter.set_additional_log_standard_attrs(
                    list(logging_config.additional_log_standard_attrs)
                )
                stderr_handler = _DynamicStderrHandler()
                stderr_handler.setLevel(logging_config.log_level)
                stderr_handler.setFormatter(formatter)
                stderr_handler.addFilter(CoreContextFilter())
                handlers.append(stderr_handler)
            else:
                # Default JSON mode: write JSON records to a dedicated per-process
                # self-rotating .jsonl file and keep stderr human-readable plain text
                # (unless mirror_to_stderr=False).
                jsonl_handler = StructuredJSONLHandler(
                    additional_log_standard_attrs=logging_config.additional_log_standard_attrs,
                )
                jsonl_handler.setLevel(logging_config.log_level)
                jsonl_handler.ensure_initialized()
                handlers.append(jsonl_handler)

                if logging_config.mirror_to_stderr:
                    stderr_mirror = _DynamicStderrHandler()
                    stderr_mirror.setLevel(logging_config.log_level)
                    stderr_mirror.setFormatter(logging.Formatter(LOGGER_FORMAT))
                    handlers.append(stderr_mirror)
        else:
            raise ValueError(f"Unsupported encoding: {logging_config.encoding}")

        for handler in handlers:
            handler._ray_managed_handler = True
        return handlers

    def configure(self, logging_config: "LoggingConfig"):
        with self._lock:
            root_logger = logging.getLogger()
            ray_logger = logging.getLogger("ray")

            # Clean up any handlers from a previous configure() call first.
            if self._active_handlers:
                self._remove_active_handlers_locked()

            # Snapshot initial logger state once so reset() restores it faithfully
            # without clobbering user-attached handlers on either logger.
            if self._saved_state is None:
                removed_default_ray_handlers = [
                    h for h in ray_logger.handlers[:] if self._is_default_ray_handler(h)
                ]
                for h in removed_default_ray_handlers:
                    ray_logger.removeHandler(h)
                self._saved_state = {
                    "root_level": root_logger.level,
                    "ray_level": ray_logger.level,
                    "ray_propagate": ray_logger.propagate,
                    "removed_default_ray_handlers": removed_default_ray_handlers,
                }

            new_handlers = self._build_handlers(logging_config)
            self._active_handlers = new_handlers

            root_logger.setLevel(logging_config.log_level)
            ray_logger.setLevel(logging_config.log_level)
            ray_logger.propagate = False

            for handler in new_handlers:
                root_logger.addHandler(handler)
                ray_logger.addHandler(handler)

    def on_session_ready(self) -> None:
        with self._lock:
            for handler in self._active_handlers:
                if isinstance(handler, StructuredJSONLHandler):
                    handler.ensure_initialized()

    def get_active_jsonl_handler(self) -> Optional[StructuredJSONLHandler]:
        with self._lock:
            for handler in self._active_handlers:
                if isinstance(handler, StructuredJSONLHandler):
                    return handler
            return None

    def reset(self) -> None:
        with self._lock:
            if not self._active_handlers and self._saved_state is None:
                return

            self._remove_active_handlers_locked()

            if self._saved_state is not None:
                root_logger = logging.getLogger()
                ray_logger = logging.getLogger("ray")
                root_logger.setLevel(self._saved_state["root_level"])
                ray_logger.setLevel(self._saved_state["ray_level"])
                ray_logger.propagate = self._saved_state["ray_propagate"]
                for h in self._saved_state["removed_default_ray_handlers"]:
                    if h not in ray_logger.handlers:
                        ray_logger.addHandler(h)
                self._saved_state = None


_logging_configurator: LoggingConfigurator = default_impl.get_logging_configurator()


def reset_logging_config() -> None:
    """Reset any Ray-managed handlers installed by ``LoggingConfig._apply()``."""
    _logging_configurator.reset()


def notify_session_ready() -> None:
    """Notify the active configurator that Ray session/core_worker is connected."""
    _logging_configurator.on_session_ready()


# Class defines the logging configurations for a Ray job.
# To add a new logging configuration: (1) add a new field to this class; (2) Update the
# logic in the __post_init__ method in this class to add the validation logic;
# (3) Update the configure method in the DefaultLoggingConfigurator
# class to use the new field.
@PublicAPI(stability="alpha")
@dataclass
class LoggingConfig:
    encoding: str = "TEXT"
    log_level: str = "INFO"
    # The list of valid attributes are defined as LOGRECORD_STANDARD_ATTRS in
    # logging_constants.py.
    additional_log_standard_attrs: list = field(default_factory=list)
    # When encoding="JSON", keep human-readable plain-text Python logs on stderr
    # alongside the dedicated per-process .jsonl file. Set to False on large
    # clusters with external log backends to avoid double ingestion.
    mirror_to_stderr: bool = True
    # 2.x compatibility switch: when True (or when
    # RAY_LOGGING_LEGACY_STDERR_JSON=1), write JSON directly to stderr instead
    # of a dedicated per-process .jsonl file.
    legacy_stderr_json: bool = False

    def __post_init__(self):
        if self.encoding not in _logging_configurator.get_supported_encodings():
            raise ValueError(
                f"Invalid encoding type: {self.encoding}. "
                "Valid encoding types are: "
                f"{list(_logging_configurator.get_supported_encodings())}"
            )

        for attr in self.additional_log_standard_attrs:
            if attr not in LOGRECORD_STANDARD_ATTRS:
                raise ValueError(
                    f"Unknown python logging standard attribute: {attr}. "
                    "The valid attributes are: "
                    f"{set(LOGRECORD_STANDARD_ATTRS)}"
                )

        if not isinstance(self.mirror_to_stderr, bool):
            raise ValueError(
                f"mirror_to_stderr must be a bool, got {type(self.mirror_to_stderr)}"
            )
        if not isinstance(self.legacy_stderr_json, bool):
            raise ValueError(
                f"legacy_stderr_json must be a bool, got {type(self.legacy_stderr_json)}"
            )
        if self.legacy_stderr_json and self.encoding != "JSON":
            raise ValueError("legacy_stderr_json=True requires encoding='JSON'.")
        if not self.mirror_to_stderr and self.encoding != "JSON":
            raise ValueError(
                "mirror_to_stderr=False is only supported when encoding='JSON'."
            )
        if self.legacy_stderr_json and not self.mirror_to_stderr:
            raise ValueError(
                "mirror_to_stderr cannot be False when legacy_stderr_json=True."
            )

    def _uses_stderr_json(self) -> bool:
        """Return True when JSON logs should be written to stderr instead of .jsonl."""
        if self.encoding != "JSON":
            return False
        if self.legacy_stderr_json:
            return True
        return os.environ.get(RAY_LOGGING_LEGACY_STDERR_JSON_ENV_VAR) == "1"

    def to_dict(self) -> Dict[str, object]:
        """Serialize to a plain dict suitable for JSON transport.

        Returns:
            A dict that maps each field name to its value.
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, object]) -> "LoggingConfig":
        """Create a LoggingConfig from a dict, ignoring unknown keys.

        Args:
            d: A dict that maps field names to values, such as the output of
                :meth:`to_dict`.

        Returns:
            A LoggingConfig built from the keys of ``d`` that match a field.
        """
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})

    def _configure_logging(self):
        """Set up the logging configuration for the current process."""
        _logging_configurator.configure(self)

    def _apply(self):
        """Set up the logging configuration."""
        self._configure_logging()


LoggingConfig.__doc__ = """
    Logging configuration for a Ray job. These configurations are used to set up the
    root logger of the driver process and all Ray tasks and actor processes that belong
    to the job.

    When ``encoding="JSON"`` is selected, Python logs are written by default as
    single-line JSON records to a dedicated, self-rotating per-process ``.jsonl``
    file inside the local Ray session logs directory, while ``stderr`` continues to
    receive clean human-readable plain text.

    Args:
        encoding: Encoding type for the logs. The valid values are ``"TEXT"`` and
            ``"JSON"``.
        log_level: Log level for the logs. Defaults to ``"INFO"``.
        additional_log_standard_attrs: List of additional standard Python logger
            attributes to include in the log. Defaults to an empty list.
        mirror_to_stderr: When ``encoding="JSON"``, also mirror plain-text Python
            logs to ``stderr`` (and driver forwarding) so terminal output stays
            readable alongside ``print()`` and native CUDA/NCCL output. Set to
            ``False`` on large clusters using external log backends to avoid double
            ingestion. Defaults to ``True``.
        legacy_stderr_json: 2.x compatibility switch. When ``True`` (or when
            ``RAY_LOGGING_LEGACY_STDERR_JSON=1``), writes JSON directly to
            ``stderr`` instead of a dedicated ``.jsonl`` file. Defaults to ``False``.
    """  # noqa: E501
