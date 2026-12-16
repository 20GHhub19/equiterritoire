"""Étape 2 – Préparer les données : bâtiments résidentiels d'une zone de Montréal, avec leur nombre de portes.

Source : « Unités d'évaluation foncière », Ville de Montréal (données ouvertes, format GeoJSON).
Usage  : python -m equiterritoire.prepare                     -> data/processed/batiments.csv (portes observées)
         python -m equiterritoire.prepare --estimer-portes    -> data/processed/batiments_complets.csv
           (en plus : les unités résidentielles sans nombre de logements, estimé par la régression ; colonne
            portes_estimees = part estimée des portes de l'adresse)
         python -m equiterritoire.prepare --zone "Rosemont"   -> data/processed/zones/<zone>/batiments.csv
           (phase 3 : arrondissement ou ville liée, limites officielles ; combinable avec --estimer-portes)
         python -m equiterritoire.prepare --lister-zones      -> noms officiels disponibles
"""
import argparse
import json
from datetime import datetime

import geopandas as gpd
import pandas as pd
from shapely.geometry import box

from equiterritoire import config
from equiterritoire.estimation import estimate_missing_doors
from equiterritoire.trust import META, check_no_personal_data



def load_zone(path=config.RAW_GEOJSON, bbox=config.ZONE_BBOX, polygon=None) -> gpd.GeoDataFrame:
    """Lit seulement les unités du rectangle de la zone (évite de charger tout Montréal). Avec un polygone officiel
    (phase 3), on lit son rectangle englobant puis on garde les unités dont le point intérieur est dans le polygone."""
    if polygon is not None:
        bbox = polygon.bounds
    mask = gpd.GeoSeries([box(*bbox)], crs="EPSG:4326")
    gdf = gpd.read_file(path, bbox=mask)
    gdf.columns = [c.upper() if c != "geometry" else c for c in gdf.columns]
    if polygon is not None:
        pts = gdf.geometry.to_crs("EPSG:4326").representative_point()
        gdf = gdf[pts.within(polygon).to_numpy()]
    return gdf


def clean(gdf: gpd.GeoDataFrame, estimate: bool = False) -> tuple[gpd.GeoDataFrame, dict]:
    report = {"unites_lues": len(gdf)}
    gdf = gdf.copy()
    gdf["NOMBRE_LOGEMENT"] = pd.to_numeric(gdf["NOMBRE_LOGEMENT"], errors="coerce")
    report["logement_manquant"] = int(gdf["NOMBRE_LOGEMENT"].isna().sum())
    if estimate:                                              # phase 1 : prédire les portes manquantes
        gdf, est = estimate_missing_doors(gdf)
        report["estimation"] = est
    else:
        gdf["LOGEMENT_ESTIME"] = 0
    gdf = gdf[gdf["NOMBRE_LOGEMENT"].fillna(0) >= 1]          # on garde les unités avec au moins un logement
    report["unites_avec_logement"] = len(gdf)
    gdf["NOM_RUE"] = gdf["NOM_RUE"].astype(str).str.strip()
    gdf["CIVIQUE_DEBUT"] = pd.to_numeric(gdf["CIVIQUE_DEBUT"], errors="coerce")
    gdf = gdf.dropna(subset=["CIVIQUE_DEBUT"])

    # Les condos sont une ligne par unité : on regroupe par adresse pour obtenir un bâtiment = un point.
    gdf = gdf.to_crs(config.CRS_METRES)
    gdf["cx"], gdf["cy"] = gdf.geometry.centroid.x, gdf.geometry.centroid.y
    agg = (gdf.groupby(["NOM_RUE", "CIVIQUE_DEBUT"], as_index=False)
              .agg(portes=("NOMBRE_LOGEMENT", "sum"), portes_estimees=("LOGEMENT_ESTIME", "sum"),
                   etages=("ETAGE_HORS_SOL", "max"),
                   x=("cx", "mean"), y=("cy", "mean")))
    pts = gpd.GeoDataFrame(agg, geometry=gpd.points_from_xy(agg.x, agg.y), crs=config.CRS_METRES)
    wgs = pts.to_crs("EPSG:4326")
    pts["lon"], pts["lat"] = wgs.geometry.x, wgs.geometry.y
    pts["portes"] = pts["portes"].astype(int)
    pts["portes_estimees"] = pts["portes_estimees"].astype(int)
    if not estimate:
        pts = pts.drop(columns="portes_estimees")             # fichier par défaut : identique à la version évaluée
    report.update({"adresses": len(pts), "portes_total": int(pts["portes"].sum()),
                   "portes_par_adresse_mediane": float(pts["portes"].median())})
    return pts, report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--estimer-portes", action="store_true",
                        help="ajouter les unités résidentielles sans nombre de logements, estimé par la régression")
    parser.add_argument("--zone", help="arrondissement ou ville liée (nom officiel ou partie du nom), phase 3")
    parser.add_argument("--lister-zones", action="store_true", help="afficher les zones disponibles")
    args = parser.parse_args()
    if args.lister_zones:
        from equiterritoire.zones import list_zones
        for name, kind in list_zones():
            print(f"{name}  ({kind})")
        return
    zone_name, polygon, out_dir = config.ZONE_NOM, None, config.DATA_PROCESSED
    if args.zone:
        from equiterritoire.zones import zone_dir, zone_geometry
        zone_name, polygon = zone_geometry(args.zone)
        out_dir = zone_dir(zone_name)
        print(f"Zone officielle : {zone_name}")
    pts, report = clean(load_zone(polygon=polygon), estimate=args.estimer_portes)
    table = pts.drop(columns="geometry")
    forbidden = check_no_personal_data(table.columns)          # cours 11 : confidentialité
    if forbidden:
        raise ValueError(f"Colonnes non autorisées : {forbidden}")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / ("batiments_complets.csv" if args.estimer_portes else "batiments.csv")
    table.to_csv(out, index=False)
    if args.estimer_portes:
        print("Estimation des portes manquantes :", report["estimation"])
        print("Sauvegardé :", out.relative_to(config.ROOT), "(les portes estimées sont dans la colonne portes_estimees)")
        return
    raw_date = datetime.fromtimestamp(config.RAW_GEOJSON.stat().st_mtime).date().isoformat()
    meta = META if not args.zone else out_dir / "batiments_meta.json"
    meta.write_text(json.dumps({"source": "Ville de Montréal – Unités d'évaluation foncière (données ouvertes)",
                                "fichier_brut_date": raw_date, "zone": zone_name,
                                "bbox": list(polygon.bounds) if polygon is not None else config.ZONE_BBOX,
                                "limites": "officielles (limites administratives)" if polygon is not None else "rectangle",
                                "rapport": report}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Zone : {zone_name}")
    print("Rapport de préparation :", report)
    print("Sauvegardé :", out.relative_to(config.ROOT), "et", meta.relative_to(config.ROOT))


if __name__ == "__main__":
    main()
