"""Windows DPI context and pixel sizing for standalone Tk windows."""
from contextlib import contextmanager
import ctypes
import sys


@contextmanager
def desktop_dpi():
    """Give Tk 8.6 native pixels at the system DPI for the GUI thread's lifetime."""
    previous = None
    if sys.platform == "win32":
        user32 = ctypes.windll.user32
        try:
            current = user32.GetThreadDpiAwarenessContext
            current.restype = ctypes.c_void_p
            equals = user32.AreDpiAwarenessContextsEqual
            equals.argtypes = (ctypes.c_void_p, ctypes.c_void_p)
            switch = user32.SetThreadDpiAwarenessContext
            switch.argtypes = (ctypes.c_void_p,)
            switch.restype = ctypes.c_void_p
        except AttributeError:
            pass
        else:
            # Preserve an existing system/per-monitor or GDI-scaled host context.
            if equals(current(), -1):  # DPI_AWARENESS_CONTEXT_UNAWARE
                previous = switch(-2)  # DPI_AWARENESS_CONTEXT_SYSTEM_AWARE
    try:
        yield
    finally:
        if previous is not None:
            switch(previous)


def pixel_scale(window):
    return window.winfo_fpixels("1i") / 96
