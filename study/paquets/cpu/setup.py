"""Build the C ABI library directly from the source distribution at wheel build time."""
from pathlib import Path
import platform as host
from runpy import run_path
from shutil import copy2
from tempfile import TemporaryDirectory
import sys

from setuptools import Distribution, setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_py import build_py

ROOT = Path(__file__).resolve().parent


class CpuDistribution(Distribution):
    def has_ext_modules(self):
        return True


class CompileCpu(build_py):
    def run(self):
        super().run()
        compile_cpu = run_path(str(ROOT / "compiler_moteur.py"))["compile_cpu"]
        with TemporaryDirectory(prefix="sabr-cpp-") as work:
            library = compile_cpu(ROOT / "src" / "engine.cpp", work)
            copy2(library, Path(self.build_lib) / "better_sabr_txo_cpu" / library.name)


class CpuWheel(bdist_wheel):
    def get_tag(self):
        # ctypes loads a C ABI library without linking it to the Python interpreter.
        _, _, platform = super().get_tag()
        if sys.platform == "darwin" and platform.endswith("_universal2"):
            platform = platform.removesuffix("universal2") + host.machine()
        return "py3", "none", platform


setup(distclass=CpuDistribution, cmdclass={"build_py": CompileCpu, "bdist_wheel": CpuWheel})
