"""Windows process and HTTP adapters. No OS calls or clients are created on import."""
from __future__ import annotations

from contextlib import contextmanager
import ctypes
from ctypes import wintypes
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import time
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from web_agent.app.launcher.config import ProcessIdentity
from web_agent.rag.client import RagClient, RagSettings


def event_name(identity):
    return f"Local\\WebAgent6A-{identity.pid}-{identity.created}"


def python_runtime(executable):
    """Resolve only an explicit interpreter's non-secret venv metadata.

    CPython 3.13 PC/venvlauncher.c dispatches home/python.exe with the original
    argv and __PYVENV_LAUNCHER__. Doing that directly avoids registering a
    redirector instead of the actual worker. No environment file is read.
    """
    path = Path(executable)
    if path.name.lower() not in {"python.exe", "pythonw.exe"}:
        return str(path)
    for config in (path.parent / "pyvenv.cfg", path.parent.parent / "pyvenv.cfg"):
        if not config.is_file():
            continue
        values = {}
        for line in config.read_text(encoding="utf-8-sig").splitlines():
            key, separator, value = line.partition("=")
            if separator:
                values[key.strip()] = value.strip()
        home = values.get("home")
        if not home or not Path(home).is_absolute():
            raise ValueError("invalid interpreter home in pyvenv.cfg")
        return str(Path(home) / path.name)
    return str(path)


class NativeWindows:
    def __init__(self):
        if os.name != "nt":
            raise OSError("6A launcher currently supports Windows only")
        self.api = ctypes.WinDLL("kernel32", use_last_error=True)
        signatures = {
            "OpenProcess": ([wintypes.DWORD, wintypes.BOOL, wintypes.DWORD], wintypes.HANDLE),
            "CloseHandle": ([wintypes.HANDLE], wintypes.BOOL),
            "GetProcessTimes": ([wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4, wintypes.BOOL),
            "QueryFullProcessImageNameW": ([wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR,
                                            ctypes.POINTER(wintypes.DWORD)], wintypes.BOOL),
            "WaitForSingleObject": ([wintypes.HANDLE, wintypes.DWORD], wintypes.DWORD),
            "TerminateProcess": ([wintypes.HANDLE, wintypes.UINT], wintypes.BOOL),
            "CreateEventW": ([ctypes.c_void_p, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR], wintypes.HANDLE),
            "OpenEventW": ([wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR], wintypes.HANDLE),
            "SetEvent": ([wintypes.HANDLE], wintypes.BOOL),
        }
        for name, (arguments, result) in signatures.items():
            function = getattr(self.api, name)
            function.argtypes, function.restype = arguments, result

    @contextmanager
    def _open(self, pid, access=0x1000 | 0x100000):
        handle = self.api.OpenProcess(access, False, pid)
        if not handle:
            if ctypes.get_last_error() in (87, 1168):
                yield None
                return
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            yield handle
        finally:
            self.api.CloseHandle(handle)

    def _identity(self, handle, pid):
        times = [wintypes.FILETIME() for _ in range(4)]
        if not self.api.GetProcessTimes(handle, *(ctypes.byref(value) for value in times)):
            raise ctypes.WinError(ctypes.get_last_error())
        buffer, length = ctypes.create_unicode_buffer(32768), wintypes.DWORD(32768)
        if not self.api.QueryFullProcessImageNameW(handle, 0, buffer, ctypes.byref(length)):
            raise ctypes.WinError(ctypes.get_last_error())
        created = str((times[0].dwHighDateTime << 32) | times[0].dwLowDateTime)
        return ProcessIdentity(pid, created, os.path.normcase(os.path.abspath(buffer.value)))

    def identity(self, pid):
        with self._open(pid) as handle:
            if handle is None or self.api.WaitForSingleObject(handle, 0) == 0:
                return None
            return self._identity(handle, pid)

    @contextmanager
    def _verified(self, identity, access=0x1000 | 0x100000):
        # Holding the handle through the operation prevents PID reuse in this interval.
        with self._open(identity.pid, access) as handle:
            if (handle is None or self.api.WaitForSingleObject(handle, 0) == 0
                    or self._identity(handle, identity.pid) != identity):
                yield None
            else:
                yield handle

    def alive(self, identity):
        with self._verified(identity) as handle:
            return handle is not None

    def terminate(self, identity):
        with self._verified(identity, 0x1000 | 0x100000 | 1) as handle:
            if handle is not None and not self.api.TerminateProcess(handle, 1):
                raise ctypes.WinError(ctypes.get_last_error())

    def interrupt(self, identity):
        with self._verified(identity) as process:
            if process is None:
                return
            handle = self.api.OpenEventW(2, False, event_name(identity))
            if not handle:
                raise ctypes.WinError(ctypes.get_last_error())
            try:
                if not self.api.SetEvent(handle):
                    raise ctypes.WinError(ctypes.get_last_error())
            finally:
                self.api.CloseHandle(handle)

    def argv(self, pid):
        # Only a verified listener is queried, never a machine-wide command-line dump.
        import pythoncom
        import win32com.client
        pythoncom.CoInitialize()
        try:
            rows = list(win32com.client.GetObject("winmgmts:").ExecQuery(
                f"SELECT CommandLine FROM Win32_Process WHERE ProcessId={int(pid)}"))
            if len(rows) != 1 or not rows[0].CommandLine:
                raise OSError("cannot identify existing listener command")
            shell = ctypes.WinDLL("shell32", use_last_error=True)
            shell.CommandLineToArgvW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(ctypes.c_int)]
            shell.CommandLineToArgvW.restype = ctypes.POINTER(wintypes.LPWSTR)
            count = ctypes.c_int()
            result = shell.CommandLineToArgvW(rows[0].CommandLine, ctypes.byref(count))
            if not result:
                raise ctypes.WinError(ctypes.get_last_error())
            try:
                return tuple(result[index] for index in range(count.value))
            finally:
                self.api.LocalFree.argtypes = [ctypes.c_void_p]
                self.api.LocalFree.restype = ctypes.c_void_p
                self.api.LocalFree(result)
        finally:
            pythoncom.CoUninitialize()

    def port_owners(self, port):
        class Row(ctypes.Structure):
            _fields_ = [(name, wintypes.DWORD) for name in
                        ("state", "local_address", "local_port", "remote_address", "remote_port", "pid")]
        api = ctypes.WinDLL("iphlpapi", use_last_error=True).GetExtendedTcpTable
        api.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD), wintypes.BOOL,
                        wintypes.ULONG, ctypes.c_int, wintypes.ULONG]
        api.restype = wintypes.DWORD
        size = wintypes.DWORD()
        result = api(None, ctypes.byref(size), False, socket.AF_INET, 3, 0)
        if result not in (0, 122):
            raise OSError(result, "cannot inspect TCP listeners")
        # Table size may change between calls.
        for _ in range(3):
            buffer = ctypes.create_string_buffer(max(size.value, 4))
            result = api(buffer, ctypes.byref(size), False, socket.AF_INET, 3, 0)
            if result == 122:
                continue
            if result:
                raise OSError(result, "cannot inspect TCP listeners")
            count = wintypes.DWORD.from_buffer(buffer).value
            if 4 + count * ctypes.sizeof(Row) > len(buffer):
                raise OSError("invalid TCP listener table")
            owners = set()
            for index in range(count):
                row = Row.from_buffer(buffer, 4 + index * ctypes.sizeof(Row))
                address = socket.inet_ntoa(int(row.local_address).to_bytes(4, "little"))
                if socket.ntohs(row.local_port & 65535) == port and address in {"127.0.0.1", "0.0.0.0"}:
                    owners.add(row.pid)
            return owners
        raise OSError("TCP listeners changed during inspection")

    def listen_for_interrupt(self):
        import _thread
        import threading
        identity = self.identity(os.getpid())
        handle = self.api.CreateEventW(None, True, False, event_name(identity))
        if not handle:
            raise ctypes.WinError(ctypes.get_last_error())
        def wait():
            try:
                if self.api.WaitForSingleObject(handle, 0xFFFFFFFF) == 0:
                    _thread.interrupt_main()
            finally:
                self.api.CloseHandle(handle)
        threading.Thread(target=wait, name="launcher-stop", daemon=True).start()


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class JsonHttp:
    def request(self, url, *, timeout, body=None):
        request = Request(url, data=None if body is None else json.dumps(body, allow_nan=False).encode("utf-8"),
                          headers={"Content-Type": "application/json"})
        opener = build_opener(ProxyHandler({}), NoRedirect())
        with opener.open(request, timeout=timeout) as response:
            raw = response.read(2 * 1024 * 1024 + 1)
            if response.status != 200 or len(raw) > 2 * 1024 * 1024:
                raise ValueError("invalid readiness response")
        return json.loads(raw)


class WindowsBackend:
    def __init__(self, *, native=None, http=None, spawn=None, rag_factory=RagClient):
        self.native = native if native is not None else NativeWindows()
        self.http = http if http is not None else JsonHttp()
        self._spawn = subprocess.Popen if spawn is None else spawn
        self.rag_factory = rag_factory
        self.children = {}

    now = staticmethod(time.monotonic)
    sleep = staticmethod(time.sleep)

    def current(self):
        return self.native.identity(os.getpid())

    def alive(self, identity):
        child = self.children.get(identity.pid)
        if child is not None and child.poll() is not None:
            return False
        return self.native.alive(identity)

    def adopt(self, spec):
        owners = self.native.port_owners(spec.port)
        if not owners:
            return None
        if len(owners) != 1:
            raise RuntimeError(f"{spec.name}: ambiguous existing listeners")
        identity = self.native.identity(next(iter(owners)))
        argv = self.native.argv(identity.pid) if identity is not None else ()
        expected_runtime = python_runtime(spec.command[0])
        actual_runtime = identity.executable if identity is not None else ""
        same_runtime = os.path.normcase(os.path.abspath(expected_runtime)) == os.path.normcase(os.path.abspath(actual_runtime))
        same_argv0 = bool(argv) and os.path.normcase(os.path.abspath(argv[0])) == os.path.normcase(os.path.abspath(spec.command[0]))
        if identity is None or not same_runtime or not same_argv0 or not spec.matches(spec.command[0], argv):
            raise RuntimeError(f"{spec.name}: port occupied by a different process or configuration")
        if not self.native.alive(identity) or self.native.port_owners(spec.port) != {identity.pid}:
            raise RuntimeError(f"{spec.name}: listener changed during verification")
        return identity

    def verify_listener(self, spec, identity):
        if not self.native.alive(identity) or self.native.port_owners(spec.port) != {identity.pid}:
            raise RuntimeError(f"{spec.name}: readiness listener does not match the registered process")

    def spawn(self, command, directory, name, state_directory, env=None):
        if not Path(command[0]).is_file() or not Path(directory).is_dir():
            raise OSError(f"{name}: executable or working directory missing")
        options = dict(cwd=str(directory), env=None if env is None else {**os.environ, **env},
                       creationflags=0x00000200, close_fds=True)
        runtime = python_runtime(command[0])
        if os.path.normcase(os.path.abspath(runtime)) != os.path.normcase(os.path.abspath(command[0])):
            if not Path(runtime).is_file():
                raise OSError(f"{name}: base interpreter missing")
            options["executable"] = runtime
            options["env"] = {**os.environ, **(env or {}), "__PYVENV_LAUNCHER__": str(command[0])}
        if name == "agent":
            if env and env.get("WEB_AGENT_LAUNCH_BACKGROUND") == "true":
                # Complete page arguments replace stdin. Task output stays in the
                # existing filtered observation path, never in a second raw log.
                options.update(stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL)
                options["creationflags"] |= 0x00000008
            child = self._spawn(list(command), **options)
        else:
            # Detached services survive terminal closure and do not inherit Ctrl+C.
            options["creationflags"] |= 0x00000008
            logs = Path(state_directory) / "logs"
            logs.mkdir(parents=True, exist_ok=True)
            with (logs / f"{name}.log").open("ab") as output:
                child = self._spawn(list(command), stdin=subprocess.DEVNULL, stdout=output,
                                    stderr=subprocess.STDOUT, **options)
        self.children[child.pid] = child
        identity = self.native.identity(child.pid)
        if identity is None:
            raise OSError(f"{name}: process exited during spawn")
        return identity

    def exit_code(self, identity):
        child = self.children.get(identity.pid)
        if child is None:
            return 1
        code = child.poll()
        return code if code is not None else 1

    def interrupt(self, identity):
        self.native.interrupt(identity)

    def terminate(self, identity):
        self.native.terminate(identity)

    def probe(self, name, config, timeout=None):
        timeout = config.probe_timeout if timeout is None else timeout
        deadline = self.now() + timeout
        def remaining():
            value = deadline - self.now()
            if value <= 0:
                raise TimeoutError("readiness check timed out")
            return value
        if name == "rag":
            result = self.rag_factory(RagSettings(enabled=True, endpoint=config.rag_url,
                                                 timeout_seconds=remaining())).query("Neutral service readiness check.", limit=1)
            if result.status not in {"ready", "empty"}:
                raise ValueError("RAG readiness protocol failed")
            return
        health = self.http.request(config.embedding_url + "/health", timeout=remaining())
        if not isinstance(health, dict) or health.get("status") != "ok":
            raise ValueError("Embedding not healthy")
        models = self.http.request(config.embedding_url + "/v1/models", timeout=remaining())
        rows = models.get("data") if isinstance(models, dict) else None
        if (not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict)
                or not isinstance(rows[0].get("id"), str) or not rows[0]["id"]):
            raise ValueError("Embedding model identity missing")
        result = self.http.request(config.embedding_url + "/v1/embeddings", timeout=remaining(),
                                   body={"model": rows[0]["id"], "input": "Neutral service readiness check."})
        try:
            vector = result["data"][0]["embedding"]
        except (KeyError, IndexError, TypeError):
            raise ValueError("invalid Embedding response") from None
        if (not isinstance(vector, list) or len(vector) != config.embedding_dimensions
                or any(type(value) not in (int, float) or not math.isfinite(value) for value in vector)
                or not any(vector)):
            raise ValueError("invalid Embedding dimensions or values")
