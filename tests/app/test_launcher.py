"""6A lifecycle checks: fake processes, fake HTTP and temporary registry only."""
from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from web_agent.app.launcher import cli
from web_agent.app.launcher.config import LaunchConfig, ProcessIdentity
from web_agent.app.launcher.manager import Launcher
from web_agent.app.launcher.state import StateStore
from web_agent.app.launcher.windows import NativeWindows, WindowsBackend, event_name, python_runtime


class FakeBackend:
    def __init__(self):
        self.clock, self.next_pid = 0.0, 100
        self.owner = ProcessIdentity(50, "owner-1", "fixture-python")
        self.live = {50: self.owner}
        self.events, self.adopted = [], {}
        self.probe_error, self.on_probe, self.on_sleep = None, None, None
        self.graceful = True
        self.auto_finish = True
        self.agent_started = None
        self.agent_exit_code = 0

    def current(self):
        return self.owner

    def alive(self, identity):
        return self.live.get(identity.pid) == identity

    def now(self):
        return self.clock

    def sleep(self, duration):
        self.clock += duration
        if self.on_sleep:
            self.on_sleep()
        if self.auto_finish and self.agent_started and self.clock >= self.agent_started[1] + 1:
            self.live.pop(self.agent_started[0].pid, None)

    def spawn(self, command, directory, name, state_directory, env=None):
        self.next_pid += 1
        identity = ProcessIdentity(self.next_pid, f"born-{self.next_pid}", str(command[0]))
        self.live[identity.pid] = identity
        self.events.append(("spawn", name, tuple(command), env))
        if name == "agent":
            self.agent_started = identity, self.clock
        return identity

    def adopt(self, spec):
        return self.adopted.get(spec.name)

    def probe(self, name, config, timeout):
        self.events.append(("probe", name, timeout))
        if self.on_probe:
            self.on_probe(name)
        if self.probe_error == name:
            raise ValueError("SYNTHETIC_PRIVATE_RESPONSE")

    def verify_listener(self, spec, identity):
        if not self.alive(identity):
            raise RuntimeError("readiness listener changed")

    def interrupt(self, identity):
        self.events.append(("interrupt", identity.pid, self.clock))
        if self.graceful:
            self.live.pop(identity.pid, None)

    def terminate(self, identity):
        self.events.append(("terminate", identity.pid, self.clock))
        if self.alive(identity):
            self.live.pop(identity.pid)

    def exit_code(self, identity):
        return self.agent_exit_code


def setup(tmp_path, **overrides):
    config = replace(LaunchConfig(), startup_timeout=1, poll_interval=0.1, **overrides)
    store, backend, reports = StateStore(tmp_path), FakeBackend(), []
    return Launcher(config, store, backend, reports.append), store, backend, reports


def test_page_end_agent_retains_dependencies_and_rerun_reuses_them(tmp_path):
    manager, store, backend, _ = setup(tmp_path)
    backend.auto_finish = False
    backend.on_sleep = lambda: (setattr(backend, "on_sleep", None), manager.stop(agent_only=True))
    assert manager.run(("--tip=", "--", "fixture-target"), background=True) == 0
    assert set(store.load()["services"]) == {"rag", "embedding"}
    assert not any(row[0] == "terminate" for row in backend.events)
    backend.events.clear()
    backend.auto_finish = True
    assert manager.run(("--tip=", "--", "fixture-target"), background=True) == 0
    spawns = [row for row in backend.events if row[0] == "spawn"]
    assert [row[1] for row in spawns] == ["agent"]
    assert spawns[0][3]["WEB_AGENT_LAUNCH_BACKGROUND"] == "true"


def test_end_agent_during_dependency_readiness_cancels_agent_and_retains_dependency(tmp_path):
    manager, store, backend, _ = setup(tmp_path)
    backend.on_probe = lambda name: manager.stop(agent_only=True)
    with pytest.raises(RuntimeError, match="cancelled"):
        manager.run(background=True)
    assert set(store.load()["services"]) == {"embedding"}
    assert not any(row[:2] == ("spawn", "agent") for row in backend.events)


def test_page_agent_background_has_no_terminal_or_raw_output_log(tmp_path, monkeypatch):
    import subprocess
    executable = tmp_path / "fixture.exe"
    executable.touch()
    calls = []
    native = SimpleNamespace(identity=lambda pid: ProcessIdentity(pid, "fixture", str(executable)))
    backend = WindowsBackend(native=native, spawn=lambda command, **options:
        calls.append(options) or SimpleNamespace(pid=710, poll=lambda: None))
    monkeypatch.setattr("web_agent.app.launcher.windows.python_runtime", lambda path: path)
    backend.spawn((str(executable),), tmp_path, "agent", tmp_path,
                  env={"WEB_AGENT_LAUNCH_BACKGROUND": "true"})
    assert calls[0]["creationflags"] & 8
    assert all(calls[0][key] == subprocess.DEVNULL for key in ("stdin", "stdout", "stderr"))
    assert not (tmp_path / "logs").exists()


def record(store, name, identity, command=()):
    with store.locked():
        state = store.load()
        state["services"][name] = {"identity": identity.as_dict(), "command": list(command), "adopted": True}
        store.save(state)


@pytest.mark.parametrize("code", [0, 1, 130])
def test_run_orders_dependencies_forwards_arguments_and_retains_them(tmp_path, code):
    manager, store, backend, _ = setup(tmp_path)
    backend.agent_exit_code = code
    assert manager.run(["--resume", "fixture-task"]) == code
    spawns = [row for row in backend.events if row[0] == "spawn"]
    assert [row[1] for row in spawns] == ["embedding", "rag", "agent"]
    assert spawns[-1][2][-2:] == ("--resume", "fixture-task")
    assert spawns[-1][3]["WEB_AGENT_RAG_ENABLED"] == "true"
    assert spawns[-1][3]["WEB_AGENT_LAUNCH_SESSION"] == store.load()["services"]["agent"]["session_id"]
    assert [name for name, row in manager.status().items() if row["state"] == "running"] == ["embedding", "rag"]
    assert store.load()["run"] is None
    assert "--resume" not in (tmp_path / "state.json").read_text(encoding="utf-8")
    assert not any(row[0] == "terminate" for row in backend.events)


def test_explicit_no_rag_starts_only_agent(tmp_path):
    manager, _, backend, _ = setup(tmp_path)
    manager.run(["fixture", "--tip", ""], rag_enabled=False)
    assert [row[1] for row in backend.events if row[0] == "spawn"] == ["agent"]
    assert not any(row[0] == "probe" for row in backend.events)
    assert backend.events[0][3]["WEB_AGENT_RAG_ENABLED"] == "false"


@pytest.mark.parametrize("failed, retained", [("embedding", ["embedding"]), ("rag", ["embedding", "rag"])])
def test_readiness_failure_blocks_agent_and_retains_registered_dependencies(tmp_path, failed, retained):
    manager, store, backend, reports = setup(tmp_path)
    backend.probe_error = failed
    with pytest.raises(TimeoutError, match=failed):
        manager.run()
    assert list(store.load()["services"]) == retained
    assert store.load()["run"] is None
    assert not any(row[:2] == ("spawn", "agent") for row in backend.events)
    assert "SYNTHETIC_PRIVATE_RESPONSE" not in str(reports)


def test_keyboard_interrupt_stops_only_agent_and_retains_services(tmp_path):
    manager, store, backend, _ = setup(tmp_path)
    backend.auto_finish = False
    def interrupt():
        backend.on_sleep = None
        raise KeyboardInterrupt
    backend.on_sleep = interrupt
    assert manager.run() == 130
    assert manager.status()["rag"]["state"] == "running"
    assert manager.status()["embedding"]["state"] == "running"
    assert not backend.alive(ProcessIdentity(**store.load()["services"]["agent"]["identity"]))


def test_interruption_during_startup_retains_started_dependency(tmp_path):
    manager, store, backend, _ = setup(tmp_path)
    def interrupt(name):
        raise KeyboardInterrupt
    backend.on_probe = interrupt
    assert manager.run() == 130
    assert list(store.load()["services"]) == ["embedding"]


def test_adopted_services_are_registered_reused_and_explicitly_stopped(tmp_path):
    manager, store, backend, _ = setup(tmp_path)
    for index, name in enumerate(("embedding", "rag"), 200):
        identity = ProcessIdentity(index, f"existing-{index}", "fixture-service")
        backend.live[index] = backend.adopted[name] = identity
    manager.run()
    assert [row[1] for row in backend.events if row[0] == "spawn"] == ["agent"]
    assert all(store.load()["services"][name]["adopted"] for name in ("rag", "embedding"))
    manager.stop()
    assert [row[1] for row in backend.events if row[0] == "terminate"] == [201, 200]
    assert store.load()["services"] == {}
    manager.stop()  # Repeated stop is harmless.


@pytest.mark.parametrize("graceful", [True, False])
def test_stop_interrupts_agent_then_stops_dependencies_in_reverse_order(tmp_path, graceful):
    manager, store, backend, _ = setup(tmp_path)
    backend.auto_finish, backend.graceful = False, graceful
    def stop_from_another_command():
        backend.on_sleep = None
        Launcher(manager.config, store, backend).stop()
    backend.on_sleep = stop_from_another_command
    manager.run()
    control = [row for row in backend.events if row[0] in {"interrupt", "terminate"}]
    assert control[0][:2] == ("interrupt", 103)
    assert [row[1] for row in control if row[0] == "terminate"] == ([102, 101] if graceful else [103, 102, 101])
    if not graceful:
        assert control[1][2] - control[0][2] >= 15
    assert store.load()["services"] == {}


def test_stop_during_readiness_cancels_pending_agent_start(tmp_path):
    manager, store, backend, _ = setup(tmp_path)
    backend.on_probe = lambda name: Launcher(manager.config, store, backend).stop()
    with pytest.raises(RuntimeError, match="cancelled|listener changed"):
        manager.run()
    assert not any(row[:2] == ("spawn", "agent") for row in backend.events)
    assert store.load()["services"] == {}


@pytest.mark.parametrize("owner_alive", [True, False])
def test_single_agent_gate_survives_launcher_loss(tmp_path, owner_alive):
    manager, store, backend, _ = setup(tmp_path)
    if owner_alive:
        manager._claim()
    record(store, "agent", ProcessIdentity(300, "agent-birth", "fixture-python"))
    backend.live[300] = ProcessIdentity(300, "agent-birth", "fixture-python")
    with pytest.raises(RuntimeError, match="already running"):
        manager.run()
    assert backend.events == []


def test_reused_pid_is_never_stopped_and_stale_registry_is_cleared(tmp_path):
    manager, store, backend, _ = setup(tmp_path)
    record(store, "rag", ProcessIdentity(200, "old-birth", "fixture-service"))
    replacement = ProcessIdentity(200, "new-birth", "other-program")
    backend.live[200] = replacement
    manager.stop()
    assert backend.live[200] == replacement
    assert backend.events == []
    assert store.load()["services"] == {}


def test_changed_managed_configuration_requires_explicit_stop(tmp_path):
    manager, store, backend, _ = setup(tmp_path)
    identity = ProcessIdentity(200, "birth", "fixture-service")
    backend.live[200] = identity
    record(store, "embedding", identity, ("different-configuration",))
    with pytest.raises(RuntimeError, match="configuration changed"):
        manager.run()
    assert backend.events == []


def test_failed_agent_termination_preserves_dependencies_and_registry(tmp_path):
    manager, store, backend, _ = setup(tmp_path)
    backend.graceful = False
    for pid, name in enumerate(("embedding", "rag", "agent"), 200):
        identity = ProcessIdentity(pid, f"birth-{pid}", "fixture")
        backend.live[pid] = identity
        record(store, name, identity)
    def denied(identity):
        raise PermissionError("synthetic failure")
    backend.terminate = denied
    with pytest.raises(RuntimeError, match="stop incomplete"):
        manager.stop()
    assert list(store.load()["services"]) == ["embedding", "rag", "agent"]
    assert store.load()["stopping"] is None
    assert not any(row[0] == "probe" for row in backend.events)


def test_status_has_no_model_or_readiness_side_effects(tmp_path):
    manager, store, backend, _ = setup(tmp_path)
    record(store, "rag", backend.owner)
    assert manager.status()["rag"]["state"] == "running"
    assert backend.events == []


def test_abandoned_run_reuses_dependencies_after_owner_exits(tmp_path):
    manager, store, backend, _ = setup(tmp_path)
    manager.run()
    with store.locked():
        state = store.load()
        state["run"] = {"token": "abandoned", "identity": ProcessIdentity(400, "old-owner", "fixture").as_dict()}
        store.save(state)
    backend.events.clear()
    assert manager.run() == 0
    assert [row[1] for row in backend.events if row[0] == "spawn"] == ["agent"]


def test_failed_dependency_spawn_retains_earlier_services(tmp_path):
    manager, store, backend, _ = setup(tmp_path)
    spawn = backend.spawn
    def fail_rag(command, directory, name, state_directory, env=None):
        if name == "rag":
            raise OSError("synthetic spawn failure")
        return spawn(command, directory, name, state_directory, env)
    backend.spawn = fail_rag
    with pytest.raises(OSError):
        manager.run()
    assert list(store.load()["services"]) == ["embedding"]
    assert store.load()["run"] is None


def test_stop_retries_notification_until_agent_worker_is_ready(tmp_path):
    manager, store, backend, _ = setup(tmp_path)
    identity = ProcessIdentity(400, "agent", "fixture")
    backend.live[400] = identity
    record(store, "agent", identity)
    interrupt, attempts = backend.interrupt, []
    def delayed(identity):
        attempts.append(backend.now())
        if len(attempts) == 1:
            raise OSError("synthetic worker not ready")
        interrupt(identity)
    backend.interrupt = delayed
    manager.stop()
    assert len(attempts) == 2
    assert not any(row[0] == "terminate" for row in backend.events)


def test_dependency_exit_is_reported_without_auto_restart(tmp_path):
    manager, _, backend, _ = setup(tmp_path)
    manager.run()
    backend.events.clear()
    del backend.live[102]
    assert manager.status()["rag"]["state"] == "exited_or_identity_changed"
    assert backend.events == []


@pytest.mark.parametrize("patch", [dict(rag_port=8081), dict(probe_timeout=float("nan")),
                                   dict(embedding_dimensions=True), dict(rag_directory="relative"),
                                   dict(embedding_port=True)])
def test_config_rejects_invalid_paths_ports_and_budgets(patch):
    with pytest.raises(ValueError):
        replace(LaunchConfig(), **patch)


def test_config_toml_and_manifest_validation(tmp_path):
    config = tmp_path / "launch.toml"
    config.write_text("rag_port = 18091\n", encoding="utf-8")
    assert LaunchConfig.read(config).rag_port == 18091
    config.write_text("unexpected = 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown"):
        LaunchConfig.read(config)
    for invalid in ({"version": 5}, {"version": 1, "run": None, "stopping": None, "services": {"other": {}}}):
        (tmp_path / "state.json").write_text(json.dumps(invalid), encoding="utf-8")
        with pytest.raises(ValueError):
            StateStore(tmp_path).load()


def test_atomic_registry_failure_preserves_previous_state(tmp_path, monkeypatch):
    store = StateStore(tmp_path)
    original = store.load()
    store.save(original)
    def fail(*args):
        raise OSError("synthetic replace failure")
    monkeypatch.setattr("web_agent.app.launcher.state.os.replace", fail)
    with pytest.raises(OSError):
        store.save({**original, "version": 2})
    assert store.load() == original
    assert not list(tmp_path.glob("*.tmp"))


class FakeNative:
    def __init__(self, spec):
        self.process = ProcessIdentity(900, "fixture-created", spec.command[0])
        self.arguments, self.owners = spec.command, {900}

    def identity(self, pid):
        return self.process

    def argv(self, pid):
        return self.arguments

    def port_owners(self, port):
        return self.owners

    def alive(self, identity):
        return identity == self.process


@pytest.mark.parametrize("name", ["embedding", "rag"])
def test_existing_listener_must_match_executable_and_arguments(name, monkeypatch):
    monkeypatch.setattr("web_agent.app.launcher.windows.python_runtime", lambda path: path)
    spec = next(item for item in LaunchConfig().specs() if item.name == name)
    native = FakeNative(spec)
    backend = WindowsBackend(native=native)
    assert backend.adopt(spec) == native.process
    native.arguments = (*spec.command, "--unknown", "fixture")
    with pytest.raises(RuntimeError, match="different process"):
        backend.adopt(spec)
    native.owners = {900, 901}
    with pytest.raises(RuntimeError, match="ambiguous"):
        backend.adopt(spec)


def test_existing_venv_listener_is_identified_by_runtime_and_original_argv(tmp_path):
    scripts, home = tmp_path / "venv/Scripts", tmp_path / "base"
    scripts.mkdir(parents=True)
    (scripts.parent / "pyvenv.cfg").write_text(f"home = {home}\n", encoding="utf-8")
    config = replace(LaunchConfig(), rag_python=str(scripts / "python.exe"))
    spec = config.specs()[1]
    native = FakeNative(spec)
    native.process = replace(native.process, executable=str(home / "python.exe"))
    backend = WindowsBackend(native=native)
    assert backend.adopt(spec) == native.process
    native.arguments = (str(tmp_path / "other/Scripts/python.exe"), *spec.command[1:])
    with pytest.raises(RuntimeError):
        backend.adopt(spec)


def test_python_dispatch_uses_real_worker_with_original_venv_environment(tmp_path):
    scripts, home = tmp_path / "venv/Scripts", tmp_path / "base"
    scripts.mkdir(parents=True)
    home.mkdir()
    launcher, runtime = scripts / "python.exe", home / "python.exe"
    launcher.touch()
    runtime.touch()
    (scripts.parent / "pyvenv.cfg").write_text(f"home = {home}\n", encoding="utf-8")
    assert python_runtime(str(launcher)) == str(runtime)
    calls = []
    native = SimpleNamespace(identity=lambda pid: ProcessIdentity(pid, "fixture", str(runtime)))
    backend = WindowsBackend(native=native, spawn=lambda command, **options:
                             calls.append((command, options)) or SimpleNamespace(pid=700, poll=lambda: None))
    backend.spawn((str(launcher), "-m", "fixture.module"), tmp_path, "agent", tmp_path,
                  env={"FIXTURE_SETTING": "retained"})
    assert calls[0][0][0] == str(launcher)
    assert calls[0][1]["executable"] == str(runtime)
    assert calls[0][1]["env"]["__PYVENV_LAUNCHER__"] == str(launcher)
    assert calls[0][1]["env"]["FIXTURE_SETTING"] == "retained"


@pytest.mark.parametrize("replaced", [False, True])
def test_native_termination_holds_verified_handle_and_rejects_pid_reuse(replaced):
    native, calls = NativeWindows.__new__(NativeWindows), []
    identity = ProcessIdentity(200, "old", "fixture")
    @contextmanager
    def opened(pid, access):
        calls.append(("open", pid))
        yield "fixture-handle"
        calls.append(("close", pid))
    native._open = opened
    native._identity = lambda handle, pid: replace(identity, created="new") if replaced else identity
    native.api = SimpleNamespace(WaitForSingleObject=lambda handle, timeout: 258,
                                 TerminateProcess=lambda handle, code: calls.append(("terminate", handle)) or True)
    native.terminate(identity)
    assert any(row[0] == "terminate" for row in calls) is not replaced
    assert calls[0] == ("open", 200) and calls[-1] == ("close", 200)


def test_ready_http_service_must_belong_to_registered_identity():
    spec = LaunchConfig().specs()[0]
    native = FakeNative(spec)
    backend = WindowsBackend(native=native)
    assert backend.verify_listener(spec, native.process) is None
    native.owners = {901}
    with pytest.raises(RuntimeError, match="registered process"):
        backend.verify_listener(spec, native.process)


def test_readiness_http_calls_share_one_time_budget():
    clock, requests = [0.0], []
    class Http:
        def request(self, url, **kwargs):
            requests.append(kwargs["timeout"])
            clock[0] += 2
            return {"status": "ok"} if url.endswith("/health") else {"data": [{"id": "fixture"}]}
    backend = WindowsBackend(native=object(), http=Http())
    backend.now = lambda: clock[0]
    with pytest.raises(TimeoutError):
        backend.probe("embedding", LaunchConfig(), timeout=3)
    assert requests == [3, 1]


@pytest.mark.parametrize("status", ["ready", "empty", "error", "disabled"])
def test_rag_readiness_accepts_empty_and_never_uses_health_endpoint(status):
    calls = []
    def factory(settings):
        assert settings.endpoint.endswith("/query")
        def query(text, limit):
            calls.append((text, limit))
            return SimpleNamespace(status=status, hits=("SYNTHETIC_PRIVATE_RESPONSE",))
        return SimpleNamespace(query=query)
    backend = WindowsBackend(native=object(), rag_factory=factory)
    if status in {"ready", "empty"}:
        assert backend.probe("rag", LaunchConfig()) is None
    else:
        with pytest.raises(ValueError, match="protocol"):
            backend.probe("rag", LaunchConfig())
    assert calls == [("Neutral service readiness check.", 1)]


@pytest.mark.parametrize("vector", [[1.0, 0.0], [0.0, 0.0], [float("nan"), 0], [True, 0], [1]])
def test_embedding_readiness_checks_health_model_and_dimensions(vector):
    requests = []
    class Http:
        def request(self, url, **kwargs):
            requests.append(url)
            if url.endswith("/health"):
                return {"status": "ok"}
            if url.endswith("/v1/models"):
                return {"data": [{"id": "fixture-model"}]}
            return {"data": [{"embedding": vector}]}
    backend = WindowsBackend(native=object(), http=Http())
    config = replace(LaunchConfig(), embedding_dimensions=2)
    if vector == [1.0, 0.0] and type(vector[0]) is float:
        assert backend.probe("embedding", config) is None
    else:
        with pytest.raises(ValueError):
            backend.probe("embedding", config)
    assert len(requests) == 3


def test_spawn_uses_detached_dependencies_and_original_agent_terminal(tmp_path, monkeypatch):
    spec = LaunchConfig().specs()[0]
    native, calls = FakeNative(spec), []
    child = SimpleNamespace(pid=900, poll=lambda: None)
    def spawn(command, **options):
        calls.append((command, options))
        return child
    monkeypatch.setattr(Path, "is_file", lambda self: self.suffix == ".exe")
    monkeypatch.setattr(Path, "is_dir", lambda self: True)
    backend = WindowsBackend(native=native, spawn=spawn)
    backend.spawn(spec.command, tmp_path, "embedding", tmp_path)
    backend.spawn(spec.command, tmp_path, "agent", tmp_path, env={"FIXTURE_SETTING": "yes"})
    assert calls[0][1]["creationflags"] & 8
    assert not calls[1][1]["creationflags"] & 8
    assert "stdin" not in calls[1][1]
    assert calls[1][1]["env"]["FIXTURE_SETTING"] == "yes"
    assert event_name(native.process).endswith("900-fixture-created")


def test_cli_forwards_original_arguments_and_independent_stop(tmp_path, capsys):
    backend, store = FakeBackend(), StateStore(tmp_path)
    assert cli.main(["run", "--no-rag", "--", "--resume", "fixture-task"], backend=backend, store=store) == 0
    assert backend.events[0][2][-2:] == ("--resume", "fixture-task")
    assert cli.main(["status"], backend=backend, store=store) == 0
    assert cli.main(["stop"], backend=backend, store=store) == 0
    assert "All registered services stopped" in capsys.readouterr().out
