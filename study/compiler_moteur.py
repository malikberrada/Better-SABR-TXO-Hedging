"""Compile le moteur CPU depuis engine.cpp et model.h, puis vérifie la bibliothèque."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent
NATIVE = ROOT / "reference" / "sabrcurve" / "native"


def msvc_status(env, target):
    compiler = shutil.which("cl.exe", path=env.get("PATH", ""))
    missing = [] if compiler else ["cl.exe dans PATH"]
    requirements = (("INCLUDE", ("math.h",)), ("INCLUDE", ("vcruntime.h",)),
                    ("LIB", ("kernel32.lib",)), ("LIB", ("libucrt.lib", "ucrt.lib")),
                    ("LIB", ("libcmt.lib", "msvcrt.lib")))
    for variable, filenames in requirements:
        dirs = [p.strip().strip('"') for p in env.get(variable, "").split(";")]
        if not any((Path(p) / name).is_file() for p in dirs if p for name in filenames):
            missing.append(f"{' ou '.join(filenames)} dans {variable}")
    arch = env.get("VSCMD_ARG_TGT_ARCH", "").lower()
    if not arch and compiler:
        arch = Path(compiler).parent.name.lower()
    arch = {"amd64": "x64", "win32": "x86"}.get(arch, arch)
    if arch in {"x64", "x86", "arm64", "arm"} and arch != target:
        missing.append(f"cible {target} (compilateur {arch})")
    return compiler, missing


def vs_tools_dirs(env, visible_cl):
    roots = []
    if env.get("VSINSTALLDIR"):
        roots.append(Path(env["VSINSTALLDIR"]))
    if visible_cl:
        roots.extend(Path(visible_cl).parents)
    pfiles = env.get("PROGRAMFILES(X86)") or env.get("PROGRAMFILES")
    vswhere = Path(pfiles) / "Microsoft Visual Studio/Installer/vswhere.exe" if pfiles else None
    if not vswhere or not vswhere.is_file():
        vswhere = shutil.which("vswhere.exe", path=env.get("PATH", ""))
    if vswhere:
        result = subprocess.run(
            [str(vswhere), "-products", "*", "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
             "-sort", "-prerelease", "-property", "installationPath", "-utf8"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False,
        )
        if result.returncode == 0:
            roots.extend(Path(p.strip()) for p in result.stdout.decode("utf-8-sig").splitlines() if p.strip())
    for root in dict.fromkeys(roots):
        tools = root / "Common7" / "Tools"
        if (tools / "VsDevCmd.bat").is_file():
            yield tools


def load_vs_environment(tools, work, target, base):
    # A previous developer shell may have been initialised for another target.
    # Reinitialise only this child process, preserving the caller's PowerShell and venv.
    reset = {"INCLUDE", "LIB", "LIBPATH", "VSINSTALLDIR", "VCINSTALLDIR", "VCTOOLSINSTALLDIR",
             "VCTOOLSVERSION", "VISUALSTUDIOVERSION", "WINDOWSSDKDIR", "WINDOWSSDKVERSION",
             "UNIVERSALCRTSDKDIR", "UCRTVERSION"}
    env = {k: v for k, v in base.items() if k not in reset and not k.startswith(("VSCMD_", "__VSCMD_"))}
    env["PATH"] = base.get("__VSCMD_PREINIT_PATH") or base.get("PATH", "")
    env["BETTER_SABR_VS_TOOLS"] = str(tools)
    if not env.get("COMSPEC"):
        env["COMSPEC"] = str(Path(env["SYSTEMROOT"]) / "System32" / "cmd.exe")

    # Paths never enter the batch source. The shell switches directory through a
    # quoted variable. Only the nested cmd uses Unicode output, for the 'set' dump.
    helper = work / "charger_msvc.cmd"
    lines = ["@echo off", 'pushd "%BETTER_SABR_VS_TOOLS%" || exit /b 1',
             f"call VsDevCmd.bat -no_logo -arch={target} 1>&2",
             "if errorlevel 1 exit /b 1", '"%COMSPEC%" /d /u /c set']
    helper.write_bytes(("\r\n".join(lines) + "\r\n").encode("ascii"))
    result = subprocess.run([env["COMSPEC"], "/d", "/v:off", "/c", helper.name],
                            cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode:
        return {}, f"VsDevCmd.bat a renvoyé le code {result.returncode}"
    configured = {}
    for line in result.stdout.decode("utf-16-le").lstrip("\ufeff").splitlines():
        name, equals, value = line.partition("=")
        if name and equals:
            configured[name.upper()] = value
    return configured, None


def gnu_command(compiler, source, library, flags):
    return [compiler, "-O3", "-std=c++17", "-ffp-contract=off", *flags, str(source), "-o", library]


def find_msvc(base, target, work):
    compiler, missing = msvc_status(base, target)
    if not missing:
        return compiler, base, []
    notes = ["Session actuelle — " + ", ".join(missing)]
    for tools in vs_tools_dirs(base, compiler):
        configured, error = load_vs_environment(tools, work, target, base)
        if error:
            notes.append(f"{tools} — {error}")
            continue
        compiler, missing = msvc_status(configured, target)
        if not missing:
            return compiler, configured, []
        notes.append(f"{tools} — " + ", ".join(missing))
    return None, None, notes


def windows_command(work, source):
    target = {"win-amd64": "x64", "win32": "x86", "win-arm64": "arm64"}[sysconfig.get_platform().lower()]
    base = {k.upper(): v for k, v in os.environ.items()}
    compiler, configured, notes = find_msvc(base, target, work)
    if compiler:
        # Windows resolves the top-level executable before applying a child's PATH.
        return [compiler, "/nologo", "/O2", "/EHsc", "/std:c++17", "/fp:precise", "/LD",
                str(source), "/link", "/OUT:sabrcurve.dll"], configured

    arch = {"x64": ("x86_64", "amd64"), "x86": ("i386", "i486", "i586", "i686"),
            "arm64": ("aarch64", "arm64")}[target]
    for command in ("g++", "clang++"):
        gcc = shutil.which(command)
        if not gcc:
            continue
        machine = subprocess.run([gcc, "-dumpmachine"], capture_output=True, text=True).stdout.strip().lower()
        if machine.startswith(arch) and ("mingw" in machine or "windows-gnu" in machine):
            return gnu_command(gcc, source, "sabrcurve.dll",
                               ["-shared", "-static-libgcc", "-static-libstdc++"]), base
    raise SystemExit("\n".join([
        f"Environnement C++ Windows incomplet pour Python {target}.", *notes,
        "Dans Visual Studio Installer, choisir Modifier > Développement Desktop en C++.",
        "Vérifier les outils MSVC et un SDK Windows 10 ou 11, puis relancer compiler_moteur.py.",
    ]))


def verify_build(directory):
    sys.path.insert(0, str(ROOT / "reference"))
    from sabrcurve import backend
    from sabrcurve.checks import check
    from sabrcurve.progress import Progress
    from threadpoolctl import threadpool_limits

    backend.ROOT = directory
    with threadpool_limits(1):
        result = check(backend="cpu", progress=Progress("off"))
    print(f"Contrôles numériques CPU réussis. Écart maximal au prix de Black {result['black_max_price_error']:.3g}.")


def compile_cpu(source, work):
    """Compile the supplied translation unit and return the new C ABI library."""
    source = Path(source).resolve()
    work = Path(work).resolve()
    if os.name == "nt":
        library = "sabrcurve.dll"
        command, env = windows_command(work, source)
    else:
        compiler = shutil.which("g++") or shutil.which("clang++")
        if not compiler:
            raise SystemExit("Installer un compilateur C++17, g++ ou clang++.")
        mac = sys.platform == "darwin"
        library = "libsabrcurve.dylib" if mac else "libsabrcurve.so"
        command = gnu_command(compiler, source, library, ["-fPIC", "-dynamiclib" if mac else "-shared"])
        env = None
    print(f"Compilation de {source.name} avec {command[0]}", flush=True)
    subprocess.run(command, cwd=work, env=env, check=True)
    return work / library


def main():
    with TemporaryDirectory(dir=NATIVE) as temporary:
        work = Path(temporary)
        library = compile_cpu(NATIVE / "engine.cpp", work)
        # The child exits and releases the DLL before the validated file is moved.
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--verifier-dossier", str(work)],
                       cwd=ROOT, check=True)
        library.replace(NATIVE / library.name)
    print(f"Moteur CPU disponible dans {NATIVE / library.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verifier-dossier", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        if args.verifier_dossier:
            verify_build(args.verifier_dossier)
        else:
            main()
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"Échec de la commande (code {exc.returncode}). Voir le diagnostic ci-dessus.") from None
