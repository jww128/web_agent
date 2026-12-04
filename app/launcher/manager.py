"""One Agent run, persistent dependencies, and explicit reverse-order shutdown.

The backend supplies process identity, dispatch, probes and a clock. Tests use
the same interface with a deterministic in-memory backend; no task data is read.
"""
from __future__ import annotations

import uuid

from web_agent.app.launcher.config import ProcessIdentity
from web_agent.app.paths import DEFAULT_PATHS


class Launcher:
    def __init__(self, config, store, backend, report=print):
        self.config, self.store, self.backend, self.report = config, store, backend, report

    def _alive(self, record):
        return bool(record and self.backend.alive(ProcessIdentity(**record["identity"])))

    def _check_run(self, state, token):
        if state["stopping"] or not state["run"] or state["run"]["token"] != token:
            raise RuntimeError("startup cancelled by stop command")

    def _claim(self):
        with self.store.locked():
            state = self.store.load()
            if self._alive(state["stopping"]):
                raise RuntimeError("stop command is still running")
            if self._alive(state["run"]) or self._alive(state["services"].get("agent")):
                raise RuntimeError("one Agent is already running; use status or stop")
            token = uuid.uuid4().hex
            state["run"] = {"token": token, "identity": self.backend.current().as_dict()}
            state["stopping"] = None
            self.store.save(state)
            return token

    def _release(self, token):
        with self.store.locked():
            state = self.store.load()
            if state["run"] and state["run"]["token"] == token:
                state["run"] = None
                self.store.save(state)

    def _ensure(self, spec, token):
        with self.store.locked():
            state = self.store.load()
            self._check_run(state, token)
            previous = state["services"].get(spec.name)
            if self._alive(previous):
                if previous.get("command") != list(spec.command):
                    raise RuntimeError(f"{spec.name}: managed configuration changed; stop before restarting")
                identity = ProcessIdentity(**previous["identity"])
                self.report(f"{spec.name}: checking managed process {identity.pid}")
            else:
                identity = self.backend.adopt(spec)
                adopted = identity is not None
                if identity is None:
                    identity = self.backend.spawn(spec.command, spec.directory, spec.name, self.store.directory)
                state["services"][spec.name] = {
                    "identity": identity.as_dict(), "command": list(spec.command), "adopted": adopted,
                }
                self.store.save(state)
                self.report(f"{spec.name}: {'adopted' if adopted else 'started'} process {identity.pid}")
        deadline = self.backend.now() + self.config.startup_timeout
        last_error = "not ready"
        while True:
            with self.store.locked():
                self._check_run(self.store.load(), token)
            if not self.backend.alive(identity):
                raise RuntimeError(f"{spec.name}: process exited before readiness")
            try:
                remaining = max(0.001, deadline - self.backend.now())
                self.backend.probe(spec.name, self.config, min(self.config.probe_timeout, remaining))
                self.backend.verify_listener(spec, identity)
                self.report(f"{spec.name}: ready")
                return
            except (OSError, ValueError, TimeoutError) as exc:
                # Only categories are reported, never HTTP response bodies.
                last_error = type(exc).__name__
            if self.backend.now() >= deadline:
                raise TimeoutError(f"{spec.name}: readiness timeout ({last_error}); dependencies retained")
            self.backend.sleep(min(self.config.poll_interval, max(0, deadline - self.backend.now())))

    def run(self, arguments=(), *, rag_enabled=True, background=False, on_claim=None):
        token = self._claim()
        agent = None
        try:
            if on_claim is not None:
                on_claim()
            if rag_enabled:
                for spec in self.config.specs():
                    self._ensure(spec, token)
            with self.store.locked():
                state = self.store.load()
                self._check_run(state, token)
                command = self.config.agent_command(arguments)
                environment = {
                    "WEB_AGENT_RAG_ENABLED": "true" if rag_enabled else "false",
                    "WEB_AGENT_RAG_ENDPOINT": self.config.rag_url,
                    "WEB_AGENT_LAUNCH_SESSION": token,
                }
                if background:
                    environment["WEB_AGENT_LAUNCH_BACKGROUND"] = "true"
                agent = self.backend.spawn(command, DEFAULT_PATHS.deployment_directory, "agent",
                                           self.store.directory, env=environment)
                # Task arguments stay in the original Agent path, not in this registry.
                state["services"]["agent"] = {"identity": agent.as_dict(), "adopted": False, "session_id": token}
                self.store.save(state)
            self.report(f"agent: started process {agent.pid}; dependencies stay running until stop")
            while self.backend.alive(agent):
                self.backend.sleep(self.config.poll_interval)
            return self.backend.exit_code(agent)
        except KeyboardInterrupt:
            if agent is not None:
                self._stop_process("agent", agent)
            self.report("Agent interrupted; RAG and Embedding retained. Use the stop command to close all services.")
            return 130
        finally:
            self._release(token)

    def _wait(self, identity, timeout):
        deadline = self.backend.now() + timeout
        while self.backend.alive(identity):
            if self.backend.now() >= deadline:
                return False
            self.backend.sleep(min(self.config.poll_interval, deadline - self.backend.now()))
        return True

    def _stop_process(self, name, identity):
        if not self.backend.alive(identity):
            return
        if name == "agent":
            deadline = self.backend.now() + self.config.agent_stop_timeout
            notified = False
            while self.backend.alive(identity) and self.backend.now() < deadline:
                if not notified:
                    try:
                        self.backend.interrupt(identity)
                        notified = True
                    except OSError:
                        # The worker may still be installing its stop listener.
                        pass
                if not self.backend.alive(identity):
                    return
                self.backend.sleep(min(self.config.poll_interval, deadline - self.backend.now()))
            if not self.backend.alive(identity):
                return
            self.report("agent: interrupt timed out; terminating (only existing commits are recoverable)")
        self.backend.terminate(identity)
        if not self._wait(identity, self.config.service_stop_timeout):
            raise TimeoutError(f"{name}: exit not confirmed; registry retained")

    def stop(self, *, agent_only=False):
        with self.store.locked():
            state = self.store.load()
            if self._alive(state["stopping"]):
                raise RuntimeError("stop command is already running")
            marker = {"token": uuid.uuid4().hex, "identity": self.backend.current().as_dict()}
            state["stopping"] = marker
            state["run"] = None  # Cancels a concurrent readiness wait before it can start Agent.
            self.store.save(state)
            records = dict(state["services"])
        errors = []
        try:
            for name in (("agent",) if agent_only else ("agent", "rag", "embedding")):
                record = records.get(name)
                if record is None:
                    continue
                try:
                    self._stop_process(name, ProcessIdentity(**record["identity"]))
                    with self.store.locked():
                        state = self.store.load()
                        if state["services"].get(name) == record:
                            del state["services"][name]
                            self.store.save(state)
                    self.report(f"{name}: stopped or recorded process already gone")
                except (OSError, RuntimeError) as exc:
                    errors.append(f"{name}: {type(exc).__name__}")
                    self.report(errors[-1])
                    # Preserve dependency order if an upstream process is still alive.
                    if self._alive(record):
                        break
        finally:
            with self.store.locked():
                state = self.store.load()
                if state["stopping"] == marker:
                    state["stopping"] = None
                    self.store.save(state)
        if errors:
            raise RuntimeError("stop incomplete; retry stop after checking process access: " + ", ".join(errors))

    def status(self):
        with self.store.locked():
            state = self.store.load()
        return {name: {"state": "running" if self._alive(record) else "exited_or_identity_changed",
                       "pid": record["identity"]["pid"], "adopted": record.get("adopted", False)}
                for name, record in state["services"].items()}
