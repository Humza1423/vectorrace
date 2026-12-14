import platform
import subprocess
from pathlib import Path

from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup

flags = ["-O3", "-ffp-contract=off"]
if platform.system() == "Darwin":
    sdk = Path(subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip())
    headers = sdk / "usr/include/c++/v1"
    if (headers / "cstddef").is_file():
        flags.extend(["-isystem", str(headers)])
setup(
    ext_modules=[
        Pybind11Extension(
            "vectorbench.race._native",
            ["native/search.cpp", "native/bindings.cpp"],
            cxx_std=20,
            extra_compile_args=flags,
        )
    ]
)
