"""cx_Freeze build script.  Run:  python setup.py build_exe"""
import os
import sys

from cx_Freeze import Executable, setup
from kivy_deps import angle, glew, sdl2

# Large packages can nest too deeply for the default limit of 1000 while cx_Freeze scans them.
sys.setrecursionlimit(5000)

include_files = [("icon.ico", "icon.ico")]
if os.path.exists("icon.png"):               # optional window icon
    include_files.append(("icon.png", "icon.png"))

# Kivy's window and graphics DLLs sit outside the Python packages, so copy them by hand.
for dep in (sdl2, glew, angle):
    for folder in dep.dep_bins:
        include_files.append((folder, os.path.relpath(folder, sys.prefix)))
        include_files += [(os.path.join(folder, name), name)        # also beside the exe
                          for name in os.listdir(folder) if name.lower().endswith(".dll")]

build_exe_options = {
    "packages": ["app", "kivy", "kivy_deps", "numpy", "pandas", "requests", "certifi",
                 "sklearn", "scipy", "numba", "llvmlite", "fast_hdbscan", "talib", "faiss"],
    "excludes": ["tkinter"],
    "include_files": include_files,
    "include_msvcr": True,
    "build_exe": "build/CryptoForecast",
}

setup(
    name="CryptoForecast",
    version="1.0.0",
    description="Crypto Forecast for Windows",
    options={"build_exe": build_exe_options},
    executables=[Executable("main.py", base="gui", target_name="CryptoForecast.exe",
                            icon="icon.ico")],
)