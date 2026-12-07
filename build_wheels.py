"""Construire les deux wheels Better-SABR à partir de leurs archives source."""
import argparse
from datetime import datetime
import hashlib
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zipfile import ZipFile

REPO = Path(__file__).resolve().parent
ROOT = REPO / 'study'
PYTHON = sys.executable
THIRD_PARTY = ("numpy", "scipy", "scikit-learn", "threadpoolctl", "joblib")
SOURCE_SUFFIXES = {".py", ".cpp", ".h", ".cu", ".npz", ".gz", ".json", ".csv", ".txt",
                   ".sha256", ".md", ".in", ".toml"}


def stage_sources(work):
    """Stage only the release manifest. Local builds, caches and virtualenvs are never inputs."""
    projects = {name: work / name for name in ("cpu", "etude")}
    app = projects["etude"] / "better_sabr"
    study_manifest = []
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        rel = PurePosixPath(name)
        if rel.is_absolute() or ".." in rel.parts or rel.suffix not in SOURCE_SUFFIXES:
            raise ValueError(f"Entrée inattendue dans les sources : {name}")
        data = (ROOT / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Empreinte différente pour {name}")
        if rel.parts[0] == "paquets":
            _, project, *rest = rel.parts
            target = projects[project].joinpath(*rest)
        elif name == Path(__file__).name:
            continue
        else:
            target = app / name
            study_manifest.append(line)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    for name in ("README.md", "requirements.txt", "DATA.md"):
        shutil.copyfile(REPO / name, app / name)
    for name in ("__init__.py", "__main__.py", "README.md", "requirements.txt", "DATA.md"):
        digest = hashlib.sha256((app / name).read_bytes()).hexdigest()
        study_manifest.append(f"{digest}  {name}")
    (app / "SHA256SUMS").write_bytes(("\n".join(study_manifest) + "\n").encode("utf-8"))
    cpu = projects["cpu"]
    (cpu / "src").mkdir()
    for name in ("engine.cpp", "model.h"):
        shutil.copyfile(app / "reference/sabrcurve/native" / name, cpu / "src" / name)
    shutil.copyfile(app / "compiler_moteur.py", cpu / "compiler_moteur.py")
    for project in projects.values():
        shutil.copyfile(app / "README.md", project / "README.md")
    requirements = (app / "requirements.txt").read_text(encoding="utf-8")
    (projects["etude"] / "requirements.txt").write_text(
        requirements.rstrip() + "\nbetter-sabr-txo-cpu==0.10.0\n", encoding="utf-8")
    return projects.values()


def build_command(args, cwd):
    env = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    # Set a stable wheel timestamp for this research release.
    env.setdefault("SOURCE_DATE_EPOCH", "1796515200")
    process = subprocess.run(args, cwd=cwd, env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
    if process.returncode:
        print(process.stdout, file=sys.stderr)
        raise SystemExit(process.returncode)
    for line in process.stdout.splitlines():
        if "Compilation de engine.cpp" in line:
            print(line.strip(), flush=True)


def publish(source, destination):
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / source.name
    with NamedTemporaryFile(dir=destination, delete=False) as temporary:
        temp = Path(temporary.name)
    try:
        shutil.copy2(source, temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return path


def check_wheels(wheels):
    if len(wheels) != 2:
        raise ValueError(f"Deux wheels Better-SABR attendus, {len(wheels)} obtenus.")
    for path in wheels:
        with ZipFile(path) as wheel:
            names = wheel.namelist()
            native = [n for n in names if n.lower().endswith((".dll", ".so", ".dylib", ".exe", ".pyd"))]
            if path.name.startswith("better_sabr_txo_cpu-"):
                if (len(native) != 1 or native[0] not in {
                    "better_sabr_txo_cpu/sabrcurve.dll", "better_sabr_txo_cpu/libsabrcurve.so",
                    "better_sabr_txo_cpu/libsabrcurve.dylib"
                } or path.name.endswith("-any.whl")):
                    raise ValueError(f"Contenu ou plateforme du wheel CPU incorrect : {path.name}")
            elif (not path.name.startswith("better_sabr_txo-") or native
                  or not path.name.endswith("-py3-none-any.whl")
                  or "better_sabr/evidence/trades_1.npz" not in names):
                raise ValueError(f"Contenu du wheel de l'étude incorrect : {path.name}")


def build_project_wheels(work, out):
    projects = stage_sources(work)
    archives = work / "archives"
    wheels = work / "wheels"
    archives.mkdir()
    wheels.mkdir()
    for project in projects:
        print(f"Création de l'archive source {project.name}.", flush=True)
        build_command([PYTHON, "-c", "import sys; from setuptools.build_meta import build_sdist; "
                       "build_sdist(sys.argv[1])", str(archives)], project)
    sdists = sorted(archives.glob("*.tar.gz"))
    if len(sdists) != 2:
        raise ValueError("Les deux archives source sont requises.")
    print("Construction des wheels par pip depuis les deux archives source.", flush=True)
    build_command([PYTHON, "-m", "pip", "wheel", "-v", "--no-index", "--no-deps",
                   "--no-build-isolation", "--no-cache-dir", "--wheel-dir", str(wheels),
                   *map(str, sdists)], work)
    built = sorted(wheels.glob("*.whl"))
    check_wheels(built)
    for sdist in sdists:
        publish(sdist, out / "sources")
    for path in built:
        publish(path, out)
    return built


def build_dependencies(work, out):
    # joblib is scikit-learn's remaining run-time dependency in the reference environment.
    wheelhouse = work / "scientifiques"
    wheelhouse.mkdir()
    subprocess.run([PYTHON, "-m", "pip", "wheel", "--no-cache-dir", "--no-deps", "--require-hashes",
                    "--wheel-dir", str(wheelhouse), "-r", str(ROOT / "requirements-sources.txt")],
                   check=True)
    wheels = sorted(wheelhouse.glob("*.whl"))
    names = {p.name.split("-", 1)[0].replace("_", "-") for p in wheels}
    if names != set(THIRD_PARTY) or len(wheels) != len(THIRD_PARTY):
        raise ValueError("Cinq wheels de dépendances attendus.")
    for path in wheels:
        publish(path, out / "dependances")
    return wheels


def reproduce(work, project_wheels, dependencies, dist, cache, out, month):
    if dependencies:
        subprocess.run([PYTHON, "-m", "pip", "install", "--no-index", "--no-deps",
                        "--force-reinstall", *map(str, dependencies)], cwd=work, check=True)
    else:
        subprocess.run([PYTHON, "-m", "pip", "install", "-r", str(REPO / "requirements.txt")],
                       cwd=work, check=True)
    subprocess.run([PYTHON, "-m", "pip", "install", "--force-reinstall", "--no-index",
                    "--no-deps", *map(str, project_wheels)], cwd=work, check=True)
    out.mkdir(exist_ok=True, parents=True)
    cmd = [PYTHON, "-I", "-m", "better_sabr"]
    exported = [dist / p.name for p in project_wheels]
    exported.extend(dist / "dependances" / p.name for p in dependencies)
    entry, last = "201901", "202612"
    position_args = []
    if month:
        entry = month
        year, m = int(month[:4]), int(month[4:])
        last = min(f"{year + m // 12:04d}{m % 12 + 1:02d}", "202612")
        position_args = ["--mois", month]
    for args in (["verifier", "--wheels", *map(str, exported), "--rapport", str(out / "wheels_installes.json")],
                 ["telecharger", "--cache", str(cache), "--debut", entry, "--fin", last],
                 ["publie", "--out", str(out / "publie")],
                 ["positions", "--cache", str(cache), "--out", str(out / "cotations"), *position_args],
                 ["sabr-classique", "--out", str(out / "sabr_classique.json")]):
        print(f"Exécution du wheel : {args[0]}", flush=True)
        subprocess.run([*cmd, *args], cwd=work, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=Path, default=Path("dist_wheels"))
    parser.add_argument("--reproduire", action="store_true", help="Installer les wheels puis exécuter les vérifications.")
    parser.add_argument("--cache", type=Path, default=Path("cache_taifex"))
    parser.add_argument("--out", type=Path, default=Path("verification_wheels"))
    parser.add_argument("--dependances-source", action="store_true",
                        help="Construire aussi les cinq dépendances scientifiques depuis leurs distributions source.")
    parser.add_argument("--mois", help="Limiter les cotations brutes aux ouvertures du mois AAAAMM.")
    args = parser.parse_args()
    if args.mois:
        try:
            datetime.strptime(args.mois, "%Y%m")
            if len(args.mois) != 6 or not "201901" <= args.mois <= "202612" or not args.reproduire:
                raise ValueError
        except ValueError:
            parser.error("--mois exige --reproduire et un mois entre 201901 et 202612.")
    with TemporaryDirectory(prefix="sabr-wheels-") as directory:
        work = Path(directory)
        dist = args.dist.resolve()
        wheels = build_project_wheels(work, dist)
        for path in wheels:
            print(f"{path.name}  SHA-256 {hashlib.sha256(path.read_bytes()).hexdigest()}", flush=True)
        deps = build_dependencies(work, dist) if args.dependances_source else []
        if args.reproduire:
            run_dir = work / "execution"
            run_dir.mkdir()
            reproduce(run_dir, wheels, deps, dist, args.cache.resolve(), args.out.resolve(), args.mois)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.returncode) from None
