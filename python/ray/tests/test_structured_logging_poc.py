"""Tests for the Ray structured logging PoC (dedicated JSONL, identity adapter,
formatter hardening, lifecycle safety, child-process isolation, and switches).
"""

import json
import logging
import os
import pathlib
import sys
from unittest import mock

import pytest

import ray
from ray._common.filters import CoreContextFilter
from ray._common.formatters import JSONFormatter
from ray._common.logging_identity import (
    get_core_logging_context,
    get_process_log_identifier,
)
from ray._private.log import PlainRayHandler
from ray._private.ray_logging import StructuredJSONLHandler
from ray._private.ray_logging.logging_config import (
    RAY_LOGGING_LEGACY_STDERR_JSON_ENV_VAR,
    LoggingConfig,
    _logging_configurator,
    reset_logging_config,
)
from ray._private.ray_logging.structured_handler import (
    RAY_STRUCTURED_LOG_BACKUP_COUNT_ENV_VAR,
    RAY_STRUCTURED_LOG_MAX_BYTES_ENV_VAR,
)


def _read_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        raw_lines = [line.rstrip("\r\n") for line in f if line.strip()]
    return [json.loads(line) for line in raw_lines], raw_lines


class _FakeRay3RuntimeContext:
    """Simulates a Ray 3.0 runtime context where worker_id and task_func_name
    raise NotImplementedError.
    """

    class _Worker:
        mode = ray.WORKER_MODE

    worker = _Worker()

    def get_job_id(self):
        return "driver-root-proc-001"

    def get_node_id(self):
        return "node-abc123"

    def get_worker_id(self):
        raise NotImplementedError("worker_id was removed in Ray 3.0")

    def get_actor_id(self):
        return "actor-xyz789"

    def get_actor_name(self):
        return "trainer-rank-0"

    def get_task_id(self):
        return "task-42"

    def get_task_name(self):
        return "Trainer.step"

    def get_task_function_name(self):
        raise NotImplementedError("task_func_name was removed in Ray 3.0")


class TestLoggingConfigValidation:
    def test_valid_switches_and_roundtrip(self):
        cfg = LoggingConfig(
            encoding="JSON",
            log_level="DEBUG",
            additional_log_standard_attrs=["name"],
            mirror_to_stderr=False,
            legacy_stderr_json=False,
        )
        restored = LoggingConfig.from_dict(cfg.to_dict())
        assert restored == cfg

        legacy_cfg = LoggingConfig(
            encoding="JSON",
            legacy_stderr_json=True,
        )
        assert LoggingConfig.from_dict(legacy_cfg.to_dict()) == legacy_cfg

    def test_invalid_switch_combinations(self):
        with pytest.raises(ValueError, match="legacy_stderr_json"):
            LoggingConfig(encoding="TEXT", legacy_stderr_json=True)

        with pytest.raises(ValueError, match="mirror_to_stderr"):
            LoggingConfig(encoding="TEXT", mirror_to_stderr=False)

        with pytest.raises(ValueError, match="mirror_to_stderr"):
            LoggingConfig(
                encoding="JSON", mirror_to_stderr=False, legacy_stderr_json=True
            )


class TestFormatterHardeningAndIdentityAdapter:
    def test_reserved_keys_cannot_be_overwritten_and_non_serializable_extra(self):
        formatter = JSONFormatter()
        custom_path = pathlib.Path("/tmp/checkpoint-1")

        class CustomObj:
            def __str__(self):
                return "CustomObj(rank=0)"

        factory = logging.getLogRecordFactory()
        record = factory(
            name="demo",
            level=logging.INFO,
            pathname="train.py",
            lineno=10,
            msg="step done",
            args=(),
            exc_info=None,
        )
        # Attempt to overwrite reserved timestamp_ns and pass non-JSON-serializable values.
        record.timestamp_ns = 0
        record.step = 42
        record.ckpt = custom_path
        record.obj = CustomObj()

        out = formatter.format(record)
        assert "\n" not in out
        parsed = json.loads(out)
        assert parsed["levelname"] == "INFO"
        assert parsed["message"] == "step done"
        assert parsed["timestamp_ns"] > 0
        assert parsed["step"] == 42
        assert parsed["ckpt"] == "/tmp/checkpoint-1"
        assert parsed["obj"] == "CustomObj(rank=0)"

    def test_core_context_filter_strips_spoofed_core_keys(self):
        ctx_filter = CoreContextFilter()
        record = logging.makeLogRecord(
            {
                "job_id": "spoofed-job",
                "actor_id": "spoofed-actor",
                "step": 7,
            }
        )
        with mock.patch("ray.is_initialized", return_value=False):
            assert ctx_filter.filter(record)
        assert not hasattr(record, "job_id")
        assert not hasattr(record, "actor_id")
        assert record.step == 7

    def test_catchable_exception_is_single_valid_json_line(self):
        formatter = JSONFormatter()
        try:
            raise RuntimeError("boom\nsecond line")
        except RuntimeError:
            exc_info = sys.exc_info()

        record = logging.LogRecord(
            name="demo",
            level=logging.ERROR,
            pathname="worker.py",
            lineno=99,
            msg="task failed\nwith details",
            args=(),
            exc_info=exc_info,
        )
        out = formatter.format(record)
        # Must be strictly a single JSONL line with no raw newlines.
        assert "\n" not in out
        assert "\r" not in out
        parsed = json.loads(out)
        assert "RuntimeError: boom\nsecond line" in parsed["exc_text"]
        assert parsed["message"] == "task failed\nwith details"

    def test_ray3_identity_adapter_omits_not_implemented_fields(self):
        fake_ctx = _FakeRay3RuntimeContext()
        with (
            mock.patch("ray.is_initialized", return_value=True),
            mock.patch("ray.get_runtime_context", return_value=fake_ctx),
        ):
            context = get_core_logging_context()
            assert context == {
                "job_id": "driver-root-proc-001",
                "node_id": "node-abc123",
                "actor_id": "actor-xyz789",
                "actor_name": "trainer-rank-0",
                "task_id": "task-42",
                "task_name": "Trainer.step",
            }
            assert "worker_id" not in context
            assert "task_func_name" not in context

            # Train v2 filename fallback uses actor_id when worker_id raises NotImplementedError.
            assert get_process_log_identifier() == "actor-xyz789"

    def test_ray3_train_v2_filename_fallback_without_actor_id(self):
        class _DriverRay3Ctx:
            def get_worker_id(self):
                raise NotImplementedError

            def get_actor_id(self):
                return ""

        with (
            mock.patch("ray.is_initialized", return_value=True),
            mock.patch("ray.get_runtime_context", return_value=_DriverRay3Ctx()),
        ):
            assert get_process_log_identifier() == f"pid-{os.getpid()}"


class TestStructuredHandlerUnit:
    def test_rotation_produces_valid_jsonl_backups(self, tmp_path):
        jsonl_path = tmp_path / "worker-test.jsonl"
        handler = StructuredJSONLHandler(
            filepath=str(jsonl_path),
            max_bytes=512,
            backup_count=3,
        )
        logger = logging.getLogger("test.structured.rotation")
        logger.setLevel(logging.INFO)
        logger.propagate = False
        logger.addHandler(handler)
        try:
            for i in range(40):
                logger.info(
                    "rotation test message payload %d %s",
                    i,
                    "x" * 60,
                    extra={"step": i},
                )
            handler.flush()
        finally:
            logger.removeHandler(handler)
            handler.close()

        rotated_files = sorted(tmp_path.glob("worker-test.jsonl*"))
        assert len(rotated_files) >= 2, f"Expected rotation files, got {rotated_files}"
        assert len(rotated_files) <= 4  # base + up to 3 backups
        total_records = 0
        for path in rotated_files:
            records, raw_lines = _read_jsonl(str(path))
            assert len(records) == len(raw_lines)
            for rec in records:
                assert "message" in rec
                assert "step" in rec
                total_records += 1
        assert total_records > 0

    @pytest.mark.skipif(not hasattr(os, "fork"), reason="Requires POSIX os.fork")
    def test_forked_child_does_not_write_to_parent_jsonl(self, tmp_path):
        jsonl_path = tmp_path / "parent.jsonl"
        child_stderr_path = tmp_path / "child.stderr"

        handler = StructuredJSONLHandler(filepath=str(jsonl_path))
        stderr_file = open(child_stderr_path, "w+", encoding="utf-8")
        stream_handler = logging.StreamHandler(stderr_file)
        stream_handler.setFormatter(logging.Formatter("%(levelname)s -- %(message)s"))

        logger = logging.getLogger("test.structured.fork")
        logger.setLevel(logging.INFO)
        logger.propagate = False
        logger.addHandler(handler)
        logger.addHandler(stream_handler)

        try:
            logger.info("parent before fork", extra={"source": "parent"})
            handler.flush()
            stderr_file.flush()

            pid = os.fork()
            if pid == 0:
                try:
                    logger.info("child after fork", extra={"source": "child"})
                    handler.flush()
                    stderr_file.flush()
                finally:
                    os._exit(0)
            else:
                _, status = os.waitpid(pid, 0)
                assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0

            logger.info("parent after fork", extra={"source": "parent"})
            handler.flush()
            stderr_file.flush()
        finally:
            logger.removeHandler(handler)
            logger.removeHandler(stream_handler)
            handler.close()
            stderr_file.close()

        records, _ = _read_jsonl(str(jsonl_path))
        messages = [r["message"] for r in records]
        assert messages == ["parent before fork", "parent after fork"]
        assert all(r["source"] == "parent" for r in records)

        # Child still wrote to stderr stream!
        stderr_text = child_stderr_path.read_text(encoding="utf-8")
        assert "child after fork" in stderr_text

    def test_lifecycle_preserves_user_handlers_and_resets_cleanly(self, tmp_path):
        root_logger = logging.getLogger()
        ray_logger = logging.getLogger("ray")

        user_root_records = []
        user_ray_records = []

        class _CaptureHandler(logging.Handler):
            def __init__(self, sink):
                super().__init__()
                self._sink = sink

            def emit(self, record):
                self._sink.append(record.getMessage())

        user_root_h = _CaptureHandler(user_root_records)
        user_ray_h = _CaptureHandler(user_ray_records)
        root_logger.addHandler(user_root_h)
        ray_logger.addHandler(user_ray_h)
        orig_root_level = root_logger.level
        orig_ray_level = ray_logger.level
        orig_ray_has_plain = any(
            isinstance(h, PlainRayHandler) for h in ray_logger.handlers
        )

        try:
            # Session 1: configure JSON
            cfg1 = LoggingConfig(encoding="JSON", log_level="DEBUG")
            cfg1._apply()
            assert user_root_h in root_logger.handlers
            assert user_ray_h in ray_logger.handlers
            managed_1 = [
                h
                for h in root_logger.handlers
                if getattr(h, "_ray_managed_handler", False)
            ]
            assert len(managed_1) == 2  # jsonl + stderr mirror

            # Re-configure without reset should replace, never accumulate.
            cfg2 = LoggingConfig(encoding="JSON", mirror_to_stderr=False)
            cfg2._apply()
            managed_2 = [
                h
                for h in root_logger.handlers
                if getattr(h, "_ray_managed_handler", False)
            ]
            assert len(managed_2) == 1  # jsonl only
            assert user_root_h in root_logger.handlers
            assert user_ray_h in ray_logger.handlers

            logging.getLogger("custom.app").info("app message")
            logging.getLogger("ray.custom").info("ray message")
            assert "app message" in user_root_records
            assert "ray message" in user_ray_records

            # Reset (called by ray.shutdown()) removes ONLY Ray-managed handlers.
            reset_logging_config()
            managed_after = [
                h
                for h in root_logger.handlers
                if getattr(h, "_ray_managed_handler", False)
            ]
            assert managed_after == []
            assert user_root_h in root_logger.handlers
            assert user_ray_h in ray_logger.handlers
            assert root_logger.level == orig_root_level
            assert ray_logger.level == orig_ray_level
            assert (
                any(isinstance(h, PlainRayHandler) for h in ray_logger.handlers)
                == orig_ray_has_plain
            )
        finally:
            reset_logging_config()
            root_logger.removeHandler(user_root_h)
            ray_logger.removeHandler(user_ray_h)


class TestStructuredLoggingE2E:
    def test_e2e_dedicated_jsonl_and_readable_stderr(self, shutdown_only):
        ctx = ray.init(
            num_cpus=2,
            logging_config=LoggingConfig(
                encoding="JSON",
                log_level="INFO",
                additional_log_standard_attrs=["name"],
            ),
        )
        logs_dir = os.path.join(ctx.address_info["session_dir"], "logs")

        # Driver structured log with custom fields + reserved-key spoof attempt.
        driver_logger = logging.getLogger("demo.driver")
        driver_logger.info(
            "driver started",
            extra={"experiment": "rl-poc", "job_id": "FAKE_JOB", "actor_id": "FAKE"},
        )

        @ray.remote
        def run_task():
            log = logging.getLogger("demo.task")
            print("plain print from task")
            log.info("task step complete", extra={"step": 1, "loss": 0.42})
            return (
                ray.get_runtime_context().get_task_id(),
                ray._private.worker.global_worker.get_out_file_path(),
            )

        @ray.remote
        class TrainerActor:
            def run_step(self):
                log = logging.getLogger("demo.actor")
                print(
                    "NCCL WARN simulated native stderr line",
                    file=sys.stderr,
                    flush=True,
                )
                log.info("actor step complete", extra={"step": 2, "lr": 1e-4})
                try:
                    raise ValueError("simulated recoverable error")
                except ValueError:
                    log.exception("caught error during step", extra={"step": 2})

                # Forked child process must NOT write to parent's .jsonl file.
                if hasattr(os, "fork"):
                    pid = os.fork()
                    if pid == 0:
                        try:
                            log.info("forked dataloader child log", extra={"step": 999})
                        finally:
                            os._exit(0)
                    else:
                        os.waitpid(pid, 0)

                return (
                    ray.get_runtime_context().get_actor_id(),
                    ray._private.worker.global_worker.get_out_file_path(),
                    ray._private.worker.global_worker.get_err_file_path(),
                )

        task_id, task_out = ray.get(run_task.remote())
        actor = TrainerActor.options(name="trainer-0").remote()
        actor_id, actor_out, actor_err = ray.get(actor.run_step.remote())

        # Capture driver JSONL path before shutdown resets handlers.
        driver_handler = _logging_configurator.get_active_jsonl_handler()
        assert driver_handler is not None
        driver_jsonl = driver_handler.log_file_path
        driver_handler.flush()

        ray.shutdown()

        # 1. Verify driver JSONL
        assert driver_jsonl is not None and os.path.exists(driver_jsonl)
        driver_records, _ = _read_jsonl(driver_jsonl)
        started = [r for r in driver_records if r["message"] == "driver started"]
        assert len(started) == 1
        rec = started[0]
        assert rec["experiment"] == "rl-poc"
        assert rec["job_id"] != "FAKE_JOB"
        assert "actor_id" not in rec  # spoofed actor_id stripped on driver
        assert rec["name"] == "demo.driver"
        assert "timestamp_ns" in rec

        # 2. Verify task JSONL stem matches .out file
        task_jsonl = os.path.splitext(task_out)[0] + ".jsonl"
        assert os.path.exists(task_jsonl)
        task_records, _ = _read_jsonl(task_jsonl)
        task_step = [r for r in task_records if r["message"] == "task step complete"]
        assert len(task_step) == 1
        assert task_step[0]["task_id"] == task_id
        assert task_step[0]["step"] == 1
        assert task_step[0]["loss"] == 0.42
        # print() stays in .out, not .jsonl
        assert all("plain print from task" not in r["message"] for r in task_records)

        # 3. Verify actor JSONL vs .err
        actor_jsonl = os.path.splitext(actor_out)[0] + ".jsonl"
        assert os.path.exists(actor_jsonl)
        actor_records, actor_raw_lines = _read_jsonl(actor_jsonl)
        assert len(actor_records) == len(actor_raw_lines)

        step_recs = [r for r in actor_records if r["message"] == "actor step complete"]
        assert len(step_recs) == 1
        assert step_recs[0]["actor_id"] == actor_id
        assert step_recs[0]["actor_name"] == "trainer-0"
        assert step_recs[0]["step"] == 2

        exc_recs = [
            r for r in actor_records if r["message"] == "caught error during step"
        ]
        assert len(exc_recs) == 1
        assert "ValueError: simulated recoverable error" in exc_recs[0]["exc_text"]

        # Forked child log & simulated NCCL line must NOT be in .jsonl!
        assert all(
            "forked dataloader child log" not in r["message"] for r in actor_records
        )
        assert all("NCCL WARN" not in r["message"] for r in actor_records)

        # Actor .err stays human-readable plain text (including NCCL + text mirror + child).
        err_text = pathlib.Path(actor_err).read_text(encoding="utf-8")
        assert "NCCL WARN simulated native stderr line" in err_text
        assert "actor step complete" in err_text
        assert "forked dataloader child log" in err_text
        # No raw JSON dumped into .err
        assert '"actor_id":' not in err_text
        assert os.path.dirname(actor_jsonl) == logs_dir

    def test_e2e_disable_stderr_mirror_switch(self, shutdown_only):
        ctx = ray.init(
            num_cpus=1,
            logging_config=LoggingConfig(
                encoding="JSON",
                mirror_to_stderr=False,
            ),
        )
        assert ctx is not None

        @ray.remote
        def silent_stderr_task():
            log = logging.getLogger("demo.nomirror")
            print("stdout print still works")
            log.info("jsonl only message", extra={"mode": "no_mirror"})
            return (
                ray._private.worker.global_worker.get_out_file_path(),
                ray._private.worker.global_worker.get_err_file_path(),
            )

        out_path, err_path = ray.get(silent_stderr_task.remote())
        ray.shutdown()

        jsonl_path = os.path.splitext(out_path)[0] + ".jsonl"
        records, _ = _read_jsonl(jsonl_path)
        assert any(
            r["message"] == "jsonl only message" and r["mode"] == "no_mirror"
            for r in records
        )

        err_text = pathlib.Path(err_path).read_text(encoding="utf-8")
        assert "jsonl only message" not in err_text

    def test_e2e_legacy_stderr_json_switch(self, shutdown_only):
        ctx = ray.init(
            num_cpus=1,
            logging_config=LoggingConfig(
                encoding="JSON",
                legacy_stderr_json=True,
            ),
        )
        assert ctx is not None

        @ray.remote
        def legacy_task():
            log = logging.getLogger("demo.legacy")
            log.info("legacy stderr json message", extra={"compat": "2x"})
            return (
                ray._private.worker.global_worker.get_out_file_path(),
                ray._private.worker.global_worker.get_err_file_path(),
            )

        out_path, err_path = ray.get(legacy_task.remote())
        ray.shutdown()

        jsonl_path = os.path.splitext(out_path)[0] + ".jsonl"
        assert not os.path.exists(jsonl_path)

        err_lines = pathlib.Path(err_path).read_text(encoding="utf-8").splitlines()
        json_lines = []
        for line in err_lines:
            line = line.strip()
            if line.startswith("{"):
                json_lines.append(json.loads(line))
        assert any(
            r["message"] == "legacy stderr json message" and r["compat"] == "2x"
            for r in json_lines
        )

    def test_e2e_legacy_env_var_override(self, monkeypatch, shutdown_only):
        monkeypatch.setenv(RAY_LOGGING_LEGACY_STDERR_JSON_ENV_VAR, "1")
        cfg = LoggingConfig(encoding="JSON")
        assert cfg._uses_stderr_json() is True

    def test_e2e_env_var_json_without_code_additions(self, monkeypatch, shutdown_only):
        """Setting RAY_LOGGING_CONFIG_ENCODING=JSON enables JSONL via plain ray.init()."""
        monkeypatch.setenv("RAY_LOGGING_CONFIG_ENCODING", "JSON")
        ray.init(num_cpus=1, include_dashboard=False)
        driver_h = _logging_configurator.get_active_jsonl_handler()
        assert driver_h is not None
        logging.getLogger("demo.env_only").info(
            "zero code change", extra={"via": "env"}
        )
        driver_h.flush()
        driver_jsonl = driver_h.log_file_path

        @ray.remote
        def env_worker_task():
            logging.getLogger("demo.env_worker").info(
                "worker via env", extra={"via": "env"}
            )
            return ray._private.worker.global_worker.get_out_file_path()

        out_path = ray.get(env_worker_task.remote())
        ray.shutdown()

        driver_records, _ = _read_jsonl(driver_jsonl)
        assert any(
            r["message"] == "zero code change" and r["via"] == "env"
            for r in driver_records
        )
        worker_jsonl = os.path.splitext(out_path)[0] + ".jsonl"
        worker_records, _ = _read_jsonl(worker_jsonl)
        assert any(
            r["message"] == "worker via env" and r["via"] == "env"
            for r in worker_records
        )

    def test_e2e_plain_ray_init_no_additions_unchanged(
        self, monkeypatch, shutdown_only
    ):
        """Plain ray.init() with no LoggingConfig and no env var creates no JSONL."""
        monkeypatch.delenv("RAY_LOGGING_CONFIG_ENCODING", raising=False)
        ray.init(num_cpus=1, include_dashboard=False)
        assert _logging_configurator.get_active_jsonl_handler() is None

        @ray.remote
        def plain_task():
            logging.getLogger("demo.plain").info("plain task")
            return ray._private.worker.global_worker.get_out_file_path()

        out_path = ray.get(plain_task.remote())
        ray.shutdown()
        assert not os.path.exists(os.path.splitext(out_path)[0] + ".jsonl")

    def test_e2e_worker_rotation_via_env_var(self, monkeypatch, shutdown_only):
        monkeypatch.setenv(RAY_STRUCTURED_LOG_MAX_BYTES_ENV_VAR, "600")
        monkeypatch.setenv(RAY_STRUCTURED_LOG_BACKUP_COUNT_ENV_VAR, "2")

        ray.init(
            num_cpus=1,
            logging_config=LoggingConfig(
                encoding="JSON",
                mirror_to_stderr=False,
            ),
        )

        @ray.remote
        def noisy_task():
            log = logging.getLogger("demo.rotate")
            for i in range(25):
                log.info("payload %d %s", i, "a" * 80, extra={"iter": i})
            return ray._private.worker.global_worker.get_out_file_path()

        out_path = ray.get(noisy_task.remote())
        ray.shutdown()

        stem = os.path.splitext(out_path)[0]
        jsonl_files = sorted(
            pathlib.Path(os.path.dirname(stem)).glob(os.path.basename(stem) + ".jsonl*")
        )
        assert len(jsonl_files) >= 2
        assert len(jsonl_files) <= 3  # active + up to 2 backups
        for path in jsonl_files:
            records, raw_lines = _read_jsonl(str(path))
            assert len(records) == len(raw_lines)
            assert all("iter" in r for r in records)

    def test_e2e_repeated_sessions_create_separate_driver_jsonl(self, shutdown_only):
        ctx1 = ray.init(
            num_cpus=1,
            logging_config=LoggingConfig(encoding="JSON"),
        )
        logging.getLogger("demo.session").info("session one")
        h1 = _logging_configurator.get_active_jsonl_handler()
        path1 = h1.log_file_path
        h1.flush()
        ray.shutdown()

        # Second session with plain default logging must not leak session 1's handler.
        ray.init(num_cpus=1)
        assert _logging_configurator.get_active_jsonl_handler() is None
        logging.getLogger("demo.session").info("session two plain")
        ray.shutdown()

        records1, _ = _read_jsonl(path1)
        msgs1 = [r["message"] for r in records1]
        assert "session one" in msgs1
        assert "session two plain" not in msgs1
        assert ctx1 is not None


if __name__ == "__main__":
    sys.exit(pytest.main(["-sv", __file__]))
