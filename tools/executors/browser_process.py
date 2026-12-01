"""Own a Playwright worker and the browser processes it starts."""

import multiprocessing
import os
import signal
import time


def _entry(connection, serve):
    with connection:
        if os.name != "nt":
            os.setsid()
            connection.send("isolated")
        # The parent opens this gate only after it can retire the whole tree.
        try:
            connection.recv()
        except EOFError:
            return
        serve(connection)


class BrowserProcess:
    def __init__(self, serve):
        context = multiprocessing.get_context("spawn")
        self.connection, child = context.Pipe()
        self.process = context.Process(target=_entry, args=(child, serve), daemon=True)
        self._job = None
        self._isolated = False
        try:
            self.process.start()
        finally:
            child.close()
            if self.process.pid is None:
                self.connection.close()

    def open(self, timeout):
        if os.name == "nt":
            import win32job

            self._job = win32job.CreateJobObject(None, "")
            limits = win32job.QueryInformationJobObject(
                self._job, win32job.JobObjectExtendedLimitInformation,
            )
            limits["BasicLimitInformation"]["LimitFlags"] |= win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            win32job.SetInformationJobObject(
                self._job, win32job.JobObjectExtendedLimitInformation, limits,
            )
            win32job.AssignProcessToJobObject(self._job, self.process.sentinel)
        elif not self.connection.poll(timeout) or self.connection.recv() != "isolated":
            raise TimeoutError("浏览器工作进程未能建立独立进程组")
        self._isolated = True
        self.connection.send("start")

    def close(self, timeout=5):
        self.connection.close()
        self.process.join(timeout=0.25)
        if not self._isolated:
            # The worker never received permission to start Playwright.
            if self.process.is_alive():
                self.process.kill()
        elif os.name == "nt":
            import win32job

            if self._tree_alive():
                win32job.TerminateJobObject(self._job, 1)
        else:
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

        deadline = time.monotonic() + timeout
        while True:
            self.process.join(timeout=0)
            if not self.process.is_alive() and not self._tree_alive():
                if self._job is not None:
                    self._job.Close()
                self.process.close()
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.025)

    def _tree_alive(self):
        if not self._isolated:
            return False
        if os.name == "nt":
            import win32job

            return bool(win32job.QueryInformationJobObject(
                self._job, win32job.JobObjectBasicAccountingInformation,
            )["ActiveProcesses"])
        try:
            os.killpg(self.process.pid, 0)
        except ProcessLookupError:
            return False
        return True
