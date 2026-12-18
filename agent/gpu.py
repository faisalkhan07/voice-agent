"""Windows helper: let faster-whisper and llama.cpp find the CUDA libraries installed by pip.

pip packages like nvidia-cublas-cu12 put their DLLs in site-packages/nvidia/<name>/bin,
which Windows doesn't search by default. This adds those folders to the DLL search path.
"""
import os
import site
import sys
from pathlib import Path

_done = False


def add_nvidia_dlls():
    global _done
    if _done or sys.platform != "win32":
        return
    for sp in site.getsitepackages() + [site.getusersitepackages()]:
        for bin_dir in Path(sp).glob("nvidia/*/bin"):
            os.add_dll_directory(str(bin_dir))
            os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ["PATH"]
    _done = True
