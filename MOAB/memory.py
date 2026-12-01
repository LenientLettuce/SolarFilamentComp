"""Enforce a resident-memory ceiling without imposing a commit limit."""

import ctypes
import os
from ctypes import wintypes


def limit_working_set(max_bytes=10_000_000_000):
    if os.name != "nt":
        raise RuntimeError("MOAB's paging-friendly working-set limit requires Windows.")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    size = ctypes.c_size_t
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.SetProcessWorkingSetSizeEx.argtypes = [wintypes.HANDLE, size, size, wintypes.DWORD]
    kernel.SetProcessWorkingSetSizeEx.restype = wintypes.BOOL
    kernel.GetProcessWorkingSetSizeEx.argtypes = [
        wintypes.HANDLE, ctypes.POINTER(size), ctypes.POINTER(size), ctypes.POINTER(wintypes.DWORD)]
    kernel.GetProcessWorkingSetSizeEx.restype = wintypes.BOOL
    process = kernel.GetCurrentProcess()
    minimum, maximum, flags = size(), size(), wintypes.DWORD()

    def read_limits():
        if not kernel.GetProcessWorkingSetSizeEx(
            process, ctypes.byref(minimum), ctypes.byref(maximum), ctypes.byref(flags)
        ):
            raise ctypes.WinError(ctypes.get_last_error())

    hard_max_enable = 0x4
    read_limits()
    if not kernel.SetProcessWorkingSetSizeEx(process, minimum.value, max_bytes, hard_max_enable):
        raise ctypes.WinError(ctypes.get_last_error())
    read_limits()
    if maximum.value > max_bytes or not flags.value & hard_max_enable:
        raise RuntimeError("Windows did not enable the requested working-set ceiling.")
    return maximum.value
