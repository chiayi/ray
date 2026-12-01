import logging
from typing import Any, Dict

from ray._common.logging_constants import RAY_CORE_CONTEXT_KEYS, LogKey
from ray._common.logging_identity import get_core_logging_context


class CoreContextFilter(logging.Filter):
    TASK_LEVEL_LOG_KEYS = [
        LogKey.TASK_ID.value,
        LogKey.TASK_NAME.value,
        LogKey.TASK_FUNCTION_NAME.value,
    ]

    @classmethod
    def get_ray_core_logging_context(cls) -> Dict[str, Any]:
        """Get the ray core logging context as a dict.
        Only use this function if you need include the attributes to the log record
        yourself by bypassing the filter.
        """
        return get_core_logging_context()

    def filter(self, record):
        context = self.get_ray_core_logging_context()
        for key in RAY_CORE_CONTEXT_KEYS:
            value = context.get(key)
            if value is not None and value != "":
                setattr(record, key, value)
            elif hasattr(record, key):
                # Prevent user-provided `extra` fields from spoofing reserved
                # Ray runtime context keys that are not active on this record.
                delattr(record, key)
        return True
