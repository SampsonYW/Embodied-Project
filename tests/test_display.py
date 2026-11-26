import ctypes
import sys

import pytest

from embodied_project.extensions.display import desktop_dpi


@pytest.mark.skipif(sys.platform != "win32", reason="Windows thread DPI contexts")
@pytest.mark.parametrize(("host", "expected"), [(-1, -2), (-2, -2), (-4, -4), (-5, -5)])
def test_desktop_dpi_preserves_host_and_restores_thread(host, expected):
    api = ctypes.windll.user32
    if not hasattr(api, "SetThreadDpiAwarenessContext"):
        pytest.skip("Thread-aware scaling API unavailable")
    switch = api.SetThreadDpiAwarenessContext
    switch.argtypes = [ctypes.c_void_p]
    switch.restype = ctypes.c_void_p
    current = api.GetThreadDpiAwarenessContext
    current.restype = ctypes.c_void_p
    equal = api.AreDpiAwarenessContextsEqual
    equal.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    prior = switch(host)
    if not prior:
        pytest.skip("Requested host context unavailable")
    try:
        with desktop_dpi():
            assert equal(current(), expected)
        assert equal(current(), host)
    finally:
        switch(prior)
