"""Télécharger les cotations TAIFEX et reproduire l'étude depuis les wheels installés."""
import argparse
import hashlib
from importlib import metadata
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
COMMANDS = ("reproduce", "verifier", "telecharger", "publie", "positions", "sabr-classique",
            "marche", "diagnostic-bartlett", "prospectif")


def download(argv):
    from sabrcurve.confirm_data import months
    from sabrcurve.confirm_run import fetch, sources_for
    from sabrcurve.dataio import DATA
    from sabrcurve.progress import Progress

    parser = argparse.ArgumentParser(prog="python -m better_sabr telecharger",
                                     description="Télécharger les CSV mensuels TXO et TX et vérifier leurs SHA-256.")
    parser.add_argument("--cache", type=Path, default=Path("cache_taifex"))
    parser.add_argument("--debut", default="201901", help="Premier mois AAAAMM, à partir de 200601.")
    parser.add_argument("--fin", default="202612", help="Dernier mois AAAAMM, jusqu'à 202612.")
    parser.add_argument("--jobs", type=int, choices=range(1, 17), default=4, metavar="1…16")
    args = parser.parse_args(argv)
    manifest = json.loads((DATA / "durable_sources.json").read_bytes())
    available = months("200601", "202612")
    if args.debut not in available or args.fin not in available or args.fin < args.debut:
        parser.error("Choisir deux mois ordonnés entre 200601 et 202612.")
    names = sources_for(months(args.debut, args.fin))
    cache = args.cache.resolve()
    checked = fetch(cache, names, args.jobs, Progress("plain"), manifest=manifest)
    print(f"{len(checked)} fichiers TAIFEX vérifiés par SHA-256 dans {cache}.")


def verify(argv):
    from sabrcurve import backend
    from sabrcurve.checks import check
    from sabrcurve.progress import Progress
    from threadpoolctl import threadpool_limits
    from reproduire import integrity

    parser = argparse.ArgumentParser(prog="python -m better_sabr verifier",
                                     description="Contrôler les fichiers installés et exercer le moteur CPU.")
    parser.add_argument("--wheels", type=Path, nargs="+", help="Comparer ces wheels aux empreintes enregistrées par pip.")
    parser.add_argument("--rapport", type=Path, help="Écrire le rapport JSON de cette vérification.")
    args = parser.parse_args(argv)
    app = metadata.distribution("better-sabr-txo")
    cpu = metadata.distribution("better-sabr-txo-cpu")
    installed_app = Path(app.locate_file("better_sabr")).resolve()
    installed_cpu = Path(cpu.locate_file("better_sabr_txo_cpu")).resolve()
    loaded = Path(backend.Cpu().lib._name).resolve()
    if ROOT != installed_app or loaded.parent != installed_cpu or app.version != cpu.version:
        raise RuntimeError(f"Origine des wheels incohérente : {ROOT}, {loaded}.")
    wheels = {}
    for path in args.wheels or []:
        distribution = metadata.distribution(path.name.split("-", 1)[0])
        origin = json.loads(distribution.read_text("direct_url.json") or "{}")
        archive = origin.get("archive_info", {})
        recorded = archive.get("hashes", {}).get("sha256") or archive.get("hash", "").removeprefix("sha256=")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != recorded:
            raise ValueError(f"Le wheel installé par pip diffère de {path.name}.")
        wheels[distribution.metadata["Name"]] = dict(fichier=path.name, version=distribution.version,
                                                     sha256_fichier=digest, sha256_installe_par_pip=recorded)
    integrity()
    with threadpool_limits(1):
        result = check(backend="cpu", progress=Progress("off"))
    print(f"better-sabr-txo {app.version} : {installed_app}")
    print(f"better-sabr-txo-cpu {cpu.version} : {loaded}")
    print(f"Contrôles numériques CPU réussis. Écart maximal au prix de Black {result['black_max_price_error']:.3g}.")
    if args.rapport:
        args.rapport.parent.mkdir(parents=True, exist_ok=True)
        report = dict(wheels=wheels, module_python=str(installed_app), moteur_cpu_charge=str(loaded),
                      controle_numerique_cpu=True, ecart_max_prix_black=result["black_max_price_error"])
        args.rapport.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(args.rapport)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("commande", choices=COMMANDS)
    if len(sys.argv) == 1:
        parser.print_help()
        return 2
    command = parser.parse_args(sys.argv[1:2]).commande
    # The installed wheel contains the manifest and models beside this entry point.
    sys.path.insert(0, str(ROOT))
    import reproduire
    argv = sys.argv[2:]
    if command == "reproduce":
        from replication import main as replicate
        return replicate(argv)
    if command == "telecharger":
        return download(argv)
    if command == "verifier":
        return verify(argv)
    if command == "positions":
        from rejouer_positions_taifex import main as positions
        return positions(argv)
    if command == "sabr-classique":
        from comparer_sabr_classique import main as compare
        return compare(argv)
    return reproduire.main([command, *argv])


if __name__ == "__main__":
    raise SystemExit(main())
