"""Run preparation and notebooks from the same Python environment."""

import argparse
import json
import platform
import sys
from importlib.metadata import version

from .config import OUTPUTS, ROOT, SEED
from .data import prepare


def run_notebooks(include_travel=False):
    import nbformat
    from nbclient import NotebookClient

    destination = OUTPUTS / "notebooks"
    destination.mkdir(parents=True, exist_ok=True)
    # Register a temporary kernel spec so execution uses this interpreter's packages.
    from tempfile import TemporaryDirectory
    from jupyter_client import AsyncKernelManager
    from jupyter_client.kernelspec import KernelSpecManager

    with TemporaryDirectory(prefix="pinkgiraffes-kernel-") as temp:
        from pathlib import Path
        spec = Path(temp) / "pinkgiraffes"
        spec.mkdir()
        (spec / "kernel.json").write_text(json.dumps({
            "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": "pinkgiraffes", "language": "python",
            "env": {"IPYTHONDIR": str(Path(temp) / "ipython"),
                    "MPLCONFIGDIR": str(Path(temp) / "matplotlib")},
        }), encoding="utf-8")
        specs = KernelSpecManager(kernel_dirs=[temp])
        for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
            if path.name.startswith("05_") and not include_travel:
                continue
            print(f"Running {path.name}", flush=True)
            notebook = nbformat.read(path, as_version=4)
            manager = AsyncKernelManager(kernel_name="pinkgiraffes", kernel_spec_manager=specs)
            client = NotebookClient(notebook, km=manager, timeout=600, resources={"metadata": {"path": str(ROOT)}})
            try:
                client.execute(cleanup_kc=True)
            finally:
                nbformat.write(notebook, destination / path.name)
    packages = ["pandas", "numpy", "scipy", "scikit-learn", "statsmodels", "matplotlib", "nbclient"]
    (OUTPUTS / "run_manifest.json").write_text(json.dumps({
        "python": platform.python_version(), "seed": SEED,
        "packages": {name: version(name) for name in packages}, "include_travel": include_travel,
    }, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Reproduce the pinkgiraffes analyses")
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Download/cache and prepare match data")
    prep.add_argument("--match-csv", help="Use an existing England CSV instead of downloading")
    run = commands.add_parser("run", help="Execute the analysis notebooks using prepared data")
    run.add_argument("--include-travel", action="store_true", help="Also execute the optional Wikidata analysis")
    run.add_argument("--export-report-figures", action="store_true",
                     help="Copy the nine generated report plots into figures/, backing up replaced files")
    commands.add_parser("fetch-stadiums", help="Refresh the optional Wikidata snapshot in data/raw/")
    args = parser.parse_args()
    if args.command == "prepare":
        matches = prepare(args.match_csv)
        print(f"Prepared {len(matches):,} matches in data/processed/matches.csv")
    elif args.command == "fetch-stadiums":
        from .travel import load_stadiums
        stadiums = load_stadiums(refresh=True)
        print(f"Cached {len(stadiums)} stadium coordinate records in data/raw/stadiums.csv")
    else:
        run_notebooks(args.include_travel)
        print("Results saved in outputs/")
        if args.export_report_figures:
            from .plotting import export_report_figures
            backup = export_report_figures()
            print("Exported the nine report plots (PNG and PDF) to figures/")
            if backup is not None:
                print(f"Previous plot files backed up in {backup}")


if __name__ == "__main__":
    main()
