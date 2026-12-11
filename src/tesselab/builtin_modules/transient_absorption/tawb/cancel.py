"""Cooperative cancellation. Long calculations call check() between optimisation steps; the user's Cancel
button calls request(). A cancelled calculation raises Cancelled and leaves no partial result behind."""
import threading

_flag = threading.Event()


class Cancelled(Exception):
    """Raised inside a calculation when the user pressed Cancel."""


def request():
    _flag.set()


def reset():
    _flag.clear()


def requested():
    return _flag.is_set()


def check():
    if _flag.is_set():
        raise Cancelled("Cancelled by the user.")
