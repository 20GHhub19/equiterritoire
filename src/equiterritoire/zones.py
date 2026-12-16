"""Phase 3 : découper n'importe quel arrondissement ou ville liée de l'agglomération de Montréal.

Source : « Limites administratives de l'agglomération de Montréal (arrondissements et villes liées) », Ville de
Montréal, données ouvertes, GeoJSON WGS 84 (champs NOM, TYPE = Arrondissement / Ville liée, ABREV, CODEID…).
Fichier attendu : data/raw/limites-administratives-agglomeration.geojson

Chaque zone préparée a son dossier : data/processed/zones/<nom-court>/batiments.csv (+ batiments_complets.csv si
les portes ont été estimées, + batiments_meta.json). Villeray (rectangle de démonstration) reste dans
data/processed/batiments.csv, inchangé.
"""
import difflib
import json
import re
import unicodedata
from pathlib import Path

import geopandas as gpd

from equiterritoire import config

LIMITS = config.DATA_RAW / "limites-administratives-agglomeration.geojson"
ZONES_DIR = config.DATA_PROCESSED / "zones"
DEMO = "Villeray (démonstration)"


def _norm(text: str) -> str:
    s = re.sub(r"[\u2010-\u2015'’]", " ", str(text))           # tirets longs (« Rosemont–La Petite-Patrie ») = espace
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def slug(name: str) -> str:
    return _norm(name).replace(" ", "-")


def load_limits(path: Path = LIMITS) -> gpd.GeoDataFrame:
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Fichier des limites introuvable : {path}. Téléchargez « Limites administratives de l'agglomération "
            "de Montréal » (GeoJSON, WGS 84 ou MTM 8) sur donnees.montreal.ca et placez-le dans data/raw/.")
    gdf = gpd.read_file(path)
    # Un GeoJSON sans système déclaré est lu comme WGS 84. Des coordonnées en
    # centaines de milliers sont pourtant des mètres : c'est la version MTM 8.
    if gdf.crs is None or (gdf.crs.is_geographic and abs(gdf.total_bounds[0]) > 1000):
        minx = gdf.total_bounds[0]
        gdf = gdf.set_crs("EPSG:32188" if abs(minx) > 1000 else "EPSG:4326", allow_override=True)
    gdf = gdf.to_crs("EPSG:4326")
    name_col = next(c for c in ("NOM", "nom", "NOM_OFFICIEL", "name") if c in gdf.columns)
    return gdf.rename(columns={name_col: "NOM"})


def list_zones(path: Path = LIMITS) -> list[tuple[str, str]]:
    """[(nom, type)] triés par nom : arrondissements de Montréal et villes liées."""
    gdf = load_limits(path)
    kind = gdf["TYPE"] if "TYPE" in gdf.columns else ""
    return sorted(zip(gdf.NOM, kind), key=lambda z: _norm(z[0]))


def match_zone(text: str, names: list[str]) -> str | None:
    """« rosemont », « Ahuntsic », « Plateau » -> nom officiel le plus proche (ou None)."""
    if not text:
        return None
    q = _norm(text)
    by_norm = {_norm(n): n for n in names}
    contains = [n for k, n in by_norm.items() if q in k or k in q]
    if len(contains) == 1:
        return contains[0]
    if contains:                                   # plusieurs : le plus court contenant la requête
        return min(contains, key=len)
    close = difflib.get_close_matches(q, list(by_norm), n=1, cutoff=0.6)
    return by_norm[close[0]] if close else None


def zone_geometry(name: str, path: Path = LIMITS):
    gdf = load_limits(path)
    found = match_zone(name, list(gdf.NOM))
    if found is None:
        raise ValueError(f"Zone introuvable : « {name} ». Zones disponibles : {', '.join(sorted(gdf.NOM))}")
    return found, gdf.loc[gdf.NOM == found, "geometry"].union_all()


def zone_dir(name: str) -> Path:
    return ZONES_DIR / slug(name)


def prepared_zones() -> dict[str, Path]:
    """Zones prêtes à découper : {nom affiché : dossier}. Villeray (démonstration) en premier."""
    zones = {DEMO: config.DATA_PROCESSED}
    if ZONES_DIR.exists():
        for d in sorted(ZONES_DIR.iterdir()):
            if (d / "batiments.csv").exists():
                meta = d / "batiments_meta.json"
                label = json.loads(meta.read_text(encoding="utf-8")).get("zone", d.name) if meta.exists() else d.name
                zones[label] = d
    return zones
