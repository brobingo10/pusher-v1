"""Optional progress events. Numerical calls outside the CLI remain silent."""

from contextlib import contextmanager
from contextvars import ContextVar

_display = ContextVar("pusher_display", default=None)


@contextmanager
def reporting(display):
    token = _display.set(display)
    try:
        yield
    finally:
        _display.reset(token)


def log(message):
    if display := _display.get():
        display.log(message)


@contextmanager
def task(label, total=None, *, initial=0, detail=False):
    """Yield an advance function. An unknown total displays elapsed time only."""
    display = _display.get()
    if not detail:
        log(label)
    if not display or not display.progress:
        yield lambda amount=1, **kwargs: None
        return
    progress = display.progress
    ident = progress.add_task(label, total=total, completed=initial)

    def advance(amount=1, **kwargs):
        progress.update(ident, advance=amount, **kwargs)

    try:
        yield advance
    finally:
        progress.remove_task(ident)


def track(items, label, *, total=None, detail=False):
    with task(label, len(items) if total is None else total, detail=detail) as advance:
        for item in items:
            yield item
            advance()
