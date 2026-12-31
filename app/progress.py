"""
Progress messages from the worker thread, and the Stop request.

report() does nothing until a listener is set, but it always honours Stop, so
every place that reports progress is also a place where a job can be stopped.
"""
import threading

prefix = ""          # ticker being worked on
stage = ""           # which forest is being trained
step = ""            # test number while testing, e.g. "12/210"
_listener = None
_stop = threading.Event()


class Cancelled(BaseException):
    """
    Raised in the worker thread after Stop. It derives from BaseException so the
    "except Exception" fallbacks (other API host, stale cache) do not swallow it.
    """


def request_stop():
    _stop.set()


def clear_stop():
    """Call before starting a new job."""
    _stop.clear()


def stop_requested():
    return _stop.is_set()


def check():
    if _stop.is_set():
        raise Cancelled()


def set_listener(listener):
    global _listener
    _listener = listener


def report(text):
    check()
    if _listener is not None:
        _listener(f"{prefix}: {text}" if prefix else text)