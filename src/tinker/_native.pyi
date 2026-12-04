"""Interface of the native extension module built from ``native/``."""

from __future__ import annotations

import asyncio

def set_log_loop(loop: asyncio.AbstractEventLoop, /) -> None:
    """Register ``loop`` as the event loop that emits native log records.

    Native code logs to the ``tinker._native`` logger. Each record is queued for
    ``loop`` and emitted on its thread, so no native thread waits for the
    interpreter to log. Records logged before a loop is registered go to stderr, so
    call this before starting any native work that logs. Can be called from any
    thread; calling it again replaces the registered loop.
    """
