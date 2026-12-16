"""Prépare l'archive à remettre (Moodle, moins de 100 Mo).

Usage : python scripts/make_submission.py [--sans-donnees] [--sortie ../equiterritoire_remise.zip]

Inclus : code, tests, scripts, configs, docs, notebooks, data/processed (données préparées) et artifacts (résultats).
Exclus : data/raw (données brutes, environ 320 Mo, à télécharger : voir README), .env (clé d'API), .venv, caches, .git.
Avec --sans-donnees : data/processed et artifacts sont aussi exclus (archive de code seulement).
"""
import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_DIRS = {".venv", "venv", ".git", "__pycache__", ".pytest_cache", ".ipynb_checkpoints", ".mypy_cache", ".ruff_cache"}
EXCLUDED_SUFFIXES = {".zip", ".bundle", ".pyc"}
LIMIT_MB = 95


def keep(path: Path, with_data: bool) -> bool:
    rel = path.relative_to(ROOT)
    parts = rel.parts
    if any(p in EXCLUDED_DIRS or p.endswith(".egg-info") for p in parts):
        return False
    if path.name == ".env" or path.suffix in EXCLUDED_SUFFIXES:          # jamais la clé d'API
        return False
    if parts[:2] == ("data", "raw"):
        return path.name == ".gitkeep"
    if not with_data and (parts[:2] == ("data", "processed") or parts[0] == "artifacts"):
        return path.name == ".gitkeep"
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sans-donnees", action="store_true", help="exclure data/processed et artifacts")
    ap.add_argument("--sortie", default=str(ROOT.parent / "equiterritoire_remise.zip"))
    args = ap.parse_args()
    out = Path(args.sortie).resolve()

    files = sorted(p for p in ROOT.rglob("*") if p.is_file() and p.resolve() != out and keep(p, not args.sans_donnees))
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in files:
            z.write(p, Path("equiterritoire") / p.relative_to(ROOT))

    size = out.stat().st_size / 1e6
    biggest = sorted(files, key=lambda p: p.stat().st_size, reverse=True)[:5]
    print(f"Archive : {out}  ({len(files)} fichiers, {size:.1f} Mo)")
    print("Plus gros fichiers (avant compression) :")
    for p in biggest:
        print(f"  {p.stat().st_size / 1e6:6.1f} Mo  {p.relative_to(ROOT)}")
    assert not any(p.name == ".env" for p in files), ".env ne doit jamais être remis"
    if size > LIMIT_MB:
        print(f"ATTENTION : plus de {LIMIT_MB} Mo. Relancez avec --sans-donnees, ou retirez les plus gros fichiers d'artifacts.")


if __name__ == "__main__":
    main()
