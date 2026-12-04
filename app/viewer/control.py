"""Bounded page commands; task inputs are transient and never control metadata."""
from __future__ import annotations

from threading import Event, Lock, Thread


class ControlConflict(RuntimeError):
    pass


class ConsoleControl:
    def __init__(self, launcher, *, dispatch=None):
        self.launcher = launcher
        self._dispatch = dispatch or self._thread
        self._lock = Lock()
        self._run_busy = self._stop_busy = False
        self._claimed = Event()
        self._claimed.set()
        self._cancelled = False
        self._result = {"phase": "idle", "error": None, "exit_code": None}
        launcher.report = self._report

    @staticmethod
    def _thread(job):
        Thread(target=job, daemon=True, name="console-control").start()

    def snapshot(self):
        with self._lock:
            return {**self._result, "run_busy": self._run_busy, "stop_busy": self._stop_busy}

    def _report(self, message):
        # Accept only fixed stages, never return launcher messages or task argv.
        if message.startswith("agent: started"):
            with self._lock:
                if not self._stop_busy and not self._cancelled:
                    self._result["phase"] = "running"

    @staticmethod
    def _arguments(payload):
        if not isinstance(payload, dict) or set(payload) != {"target", "tip"}:
            raise ValueError("target and tip required")
        for name, limit in (("target", 2048), ("tip", 16000)):
            value = payload[name]
            if not isinstance(value, str) or len(value) > limit or "\0" in value:
                raise ValueError("invalid input")
        if not payload["target"].strip():
            raise ValueError("target required")
        # '=' and '--' prevent input text from becoming CLI options; even an
        # empty tip is explicitly supplied so the worker never prompts.
        return ("--tip=" + payload["tip"], "--", payload["target"].strip())

    def submit(self, action, payload):
        arguments = self._arguments(payload) if action == "start" else None
        if action not in {"start", "end-agent", "stop-all"}:
            raise LookupError("unknown control action")
        if action != "start" and payload != {}:
            raise ValueError("stop takes no arguments")
        with self._lock:
            if self._stop_busy or (action == "start" and self._run_busy):
                raise ControlConflict("command already in progress")
            if action == "start":
                self._run_busy = True
                self._cancelled = False
                self._claimed = Event()
                self._result = {"phase": "starting", "error": None, "exit_code": None}
            else:
                self._stop_busy = True
                self._cancelled = True
                self._result = {"phase": "ending_agent" if action == "end-agent" else "stopping_all",
                                "error": None, "exit_code": None}
            claimed = self._claimed

        def job():
            error, code = None, None
            try:
                if action == "start":
                    code = self.launcher.run(arguments, background=True, on_claim=claimed.set)
                else:
                    # A stop submitted immediately after start must cancel the
                    # claimed run, never finish before that run can claim.
                    claimed.wait()
                    self.launcher.stop(agent_only=action == "end-agent")
            except Exception as exc:
                error = type(exc).__name__
            finally:
                if action == "start":
                    claimed.set()  # Also release stop when claiming failed.
                with self._lock:
                    if action == "start":
                        self._run_busy = False
                        if not self._stop_busy and not self._cancelled:
                            self._result = {"phase": "failed" if error or code not in (0, 130) else "ended",
                                            "error": error, "exit_code": code}
                    else:
                        self._stop_busy = False
                        self._result = {"phase": "failed" if error else "stopped",
                                        "error": error, "exit_code": None}
        try:
            self._dispatch(job)
        except Exception:
            with self._lock:
                if action == "start":
                    self._run_busy = False
                    claimed.set()
                else:
                    self._stop_busy = False
                self._result = {"phase": "failed", "error": "DispatchError", "exit_code": None}
            raise
        return self.snapshot()
