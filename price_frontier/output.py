from __future__ import annotations

import sys
from collections.abc import Generator
from contextlib import contextmanager
from typing import NoReturn, TextIO

import typer
from rich.console import Console

# Default Rich consoles resolve sys.stdout/stderr at print time, so the
# --out redirect_stdout in main() captures table output correctly.

console = Console()


err_console = Console(stderr=True)


def fail(message: str) -> NoReturn:
    """Exit with a clean one-line error.

    typer.BadParameter is for argument validation and renders every failure as
    "Invalid value for <flag>", which is wrong for a bad URL or a 5xx.
    """
    err_console.print(f"error: {message}", style="red", markup=False)
    raise typer.Exit(1)


@contextmanager
def _result_stream(path: str | None) -> Generator[TextIO]:
    """Where the table/JSON result goes: stdout, or the --out file.

    Only the result emission runs under this stream; status notices (the
    --plot "wrote ..." lines) and the interactive Pareto prompt stay on
    stdout so they remain visible when the result itself is filed away.
    """
    if path is None:
        yield sys.stdout
        return
    with open(path, "w", encoding="utf-8") as handle:
        yield handle
