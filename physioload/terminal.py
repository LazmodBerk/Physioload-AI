"""Plain-text progress and logs for terminals, VS Code notebooks and Colab."""
from __future__ import annotations

import subprocess
import sys

from tqdm import tqdm as _TextTqdm


class _LineProgress(_TextTqdm):
    """Non-TTY kernels cannot reliably move the terminal cursor.

    Emit throttled complete lines instead of widget MIME or ANSI cursor codes.
    tqdm still computes the actual percentage, rate and ETA.
    """

    def display(self, msg=None, pos=None):
        if msg == "":
            return False
        self.fp.write((str(self) if msg is None else msg) + "\n")
        self.fp.flush()
        return True

    def moveto(self, n):
        # No ANSI cursor movement in notebook output streams.
        pass


def tqdm(iterable=None, **kwargs):
    """Use an ASCII text bar, never tqdm.auto/notebook widgets."""
    stream = kwargs.setdefault("file", sys.stdout)
    kwargs.setdefault("ascii", " #")
    kwargs.setdefault("dynamic_ncols", False)
    kwargs.setdefault("ncols", 120)
    kwargs.setdefault("mininterval", 2.0)
    is_tty = bool(getattr(stream, "isatty", lambda: False)())
    if not is_tty:
        # Avoid thousands of progress snapshots in long notebook cells.
        kwargs["mininterval"] = max(5.0, kwargs["mininterval"])
        kwargs.setdefault("maxinterval", 10.0)
        return _LineProgress(iterable, **kwargs)
    return _TextTqdm(iterable, **kwargs)


def print_table(*tables):
    """Print pandas summaries as plain aligned text; CSV outputs are unchanged."""
    for table in tables:
        if getattr(table, "ndim", None) == 1 and hasattr(table, "to_string"):
            print(table.to_string(max_rows=40, name=True), flush=True)
        else:
            print(table.to_string(max_rows=40) if hasattr(table, "to_string") else str(table), flush=True)


def run_streamed(command):
    """Forward live stdout/stderr (including CR-separated rsync progress).

    Notebook frontends do not consistently capture inherited subprocess FDs.
    A pipe plus flushed Python stdout makes the child output visible.
    """
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1,
    ) as process:
        try:
            assert process.stdout is not None
            for line in process.stdout:
                if line.strip():
                    print(line.rstrip("\r\n"), flush=True)
            status = process.wait()
        except BaseException:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            raise
        if status:
            raise subprocess.CalledProcessError(status, command)
