"""Phase 4 : prévoir le nombre de portes d'une zone dans 1 à 5 ans, et donc le nombre de territoires nécessaires.

Source : « Permis de construction, transformation et démolition », Ville de Montréal (données ouvertes, CSV, depuis
1990). Fichier attendu : data/raw/permis-construction.csv. Colonnes utilisées : date_emission,
code_type_base_demande (CO = construction, DE = démolition, TR = transformation…), nb_logements, longitude, latitude,
arrondissement.

Méthode (prévision, cours 4 et 7) :
1. Série annuelle des logements nets autorisés dans la zone : + logements des permis de construction (CO),
   − logements des permis de démolition (DE). Les transformations (TR) sont ignorées par défaut : leur champ
   nb_logements ne dit pas s'il s'agit de logements ajoutés ou du total après travaux (hypothèse à vérifier).
2. Deux modèles simples, comparés sur le passé (« backtesting ») : la moyenne des 5 dernières années, et une
   tendance linéaire sur les 10 dernières années. Pour chaque année d'origine passée, chaque modèle prévoit le
   total des h années suivantes ; on compare au total réel (erreur absolue moyenne, MAE).
3. Le meilleur modèle prévoit l'avenir ; l'intervalle vient des erreurs passées (10e et 90e centiles).
4. Portes futures = portes d'aujourd'hui + logements nets prévus ; territoires = ⌈ portes futures ÷ cible ⌉.
Limites : un permis n'est pas un logement livré (délai d'un à trois ans) ; les conversions et les logements
non déclarés échappent aux permis ; une rupture (grand projet, zonage) n'est pas prévisible par la tendance.
"""
import argparse
import json
import math

import numpy as np
import pandas as pd

from equiterritoire import config

PERMITS = config.DATA_RAW / "permis-construction.csv"
COLUMNS = ["date_emission", "code_type_base_demande", "description_type_demande", "nb_logements", "longitude", "latitude", "loc_x", "loc_y", "arrondissement"]


def load_permits(path=PERMITS, polygon=None, arrondissement: str | None = None) -> pd.DataFrame:
    """Permis de la zone : par position (polygone, en longitude/latitude) ; à défaut de position, par arrondissement."""
    df = pd.read_csv(path, usecols=lambda c: c in COLUMNS, dtype=str, low_memory=False)
    df["date"] = pd.to_datetime(df.date_emission, errors="coerce")
    df["annee"] = df.date.dt.year
    df["nb_logements"] = pd.to_numeric(df.nb_logements, errors="coerce").fillna(0)
    for c in ("longitude", "latitude", "loc_x", "loc_y"):
        df[c] = pd.to_numeric(df[c], errors="coerce") if c in df else np.nan
    # Position manquante en degrés mais présente en mètres MTM 8 (loc_x, loc_y) : on convertit.
    need = df.longitude.isna() & df.loc_x.notna() & df.loc_y.notna()
    if need.any():
        from pyproj import Transformer
        lon, lat = Transformer.from_crs("EPSG:32188", "EPSG:4326", always_xy=True).transform(
            df.loc[need, "loc_x"].to_numpy(), df.loc[need, "loc_y"].to_numpy())
        df.loc[need, "longitude"], df.loc[need, "latitude"] = lon, lat
    df = df.dropna(subset=["annee"])
    if polygon is not None:
        import geopandas as gpd
        has_xy = df.longitude.notna() & df.latitude.notna()
        pts = gpd.points_from_xy(df.loc[has_xy, "longitude"], df.loc[has_xy, "latitude"])
        inside = pd.Series(False, index=df.index)
        inside.loc[has_xy] = gpd.GeoSeries(pts, crs="EPSG:4326").within(polygon).to_numpy()
        if arrondissement and "arrondissement" in df:
            from equiterritoire.zones import _norm
            same = df.arrondissement.fillna("").map(_norm).str.contains(_norm(arrondissement), regex=False)
            inside |= (~has_xy) & same
        df = df[inside]
    return df


def last_complete_year(permits: pd.DataFrame) -> int:
    """Dernière année complète : l'année en cours est exclue tant que décembre n'est pas atteint
    (une année partielle ferait croire à une baisse)."""
    last = permits.date.max() if "date" in permits else pd.Timestamp(year=int(permits.annee.max()), month=12, day=31)
    return int(last.year) if last.month == 12 else int(last.year) - 1


def net_dwellings_per_year(permits: pd.DataFrame, include_transformations: bool = False,
                           until: int | None = None) -> pd.Series:
    """Logements nets autorisés par année = constructions neuves − démolitions.
    - CO compte seulement si la description est « Construction » (les « Rénovation » classées CO
      portent des logements qui existent déjà) ;
    - DE : le fichier de la Ville publie déjà un nombre négatif ; on prend -|n| pour ne jamais
      ajouter une démolition, quel que soit le signe publié."""
    code = permits.code_type_base_demande.fillna("").str.upper()
    n = permits.nb_logements.abs()
    if "description_type_demande" in permits:
        desc = permits.description_type_demande.fillna("").str.lower()
        new_build = code.eq("CO") & (desc.eq("") | desc.str.contains("construction"))
    else:
        new_build = code.eq("CO")
    sign = np.select([new_build, code.eq("DE"), code.eq("TR") & include_transformations], [1, -1, 1], 0)
    net = (n * sign).groupby(permits.annee.astype(int)).sum()
    if until is not None:
        net = net[net.index <= until]
    years = range(int(net.index.min()), int(net.index.max()) + 1) if len(net) else []
    return net.reindex(years, fill_value=0).astype(float)


def _predict(series: pd.Series, origin: int, h: int, method: str) -> float:
    """Total prévu des h années après `origin`, avec les seules données jusqu'à `origin` inclus."""
    past = series[series.index <= origin]
    if method == "moyenne_5_ans":
        return float(past.tail(5).mean() * h)
    window = past.tail(10)
    slope, intercept = np.polyfit(window.index.to_numpy(float), window.to_numpy(), 1)
    future = np.arange(origin + 1, origin + h + 1, dtype=float)
    return float(np.sum(slope * future + intercept))


def backtest(series: pd.Series, h: int, first_origin: int | None = None) -> pd.DataFrame:
    """Prévisions passées : pour chaque année d'origine, total prévu des h années suivantes contre total réel."""
    last = int(series.index.max())
    start = first_origin or max(int(series.index.min()) + 10, last - h - 12)
    rows = []
    for origin in range(start, last - h + 1):
        actual = float(series[(series.index > origin) & (series.index <= origin + h)].sum())
        for method in ("moyenne_5_ans", "tendance_10_ans"):
            pred = _predict(series, origin, h, method)
            rows.append({"origine": origin, "methode": method, "prevu": pred, "reel": actual, "erreur": pred - actual})
    return pd.DataFrame(rows)


## cette fonction est testée dans scripts/test_forecast.py, elle permet de vérifier que 
# les données sont cohérentes et que la prévision est plausible. Le résultat attendu est un dictionnaire avec les clés suivantes :
# - "derniere_annee_de_permis" : l'année de la dernière année complète de permis dans la zone
# - "horizon_ans" : l'horizon de prévision en années
# - "portes_aujourdhui" : le nombre de portes dans la zone aujourd'hui
# - "logements_nets_prevus" : le nombre de logements nets prévus dans l'horizon de prévision
# - "portes_prevues" : le nombre de portes prévues dans l'horizon de prévision
# - "intervalle_80pct" : l'intervalle de confiance à 80% pour le nombre de portes prévues, basé sur les erreurs passées du meilleur modèle
# - "territoires_aujourdhui" : le nombre de territoires nécessaires aujourd'hui, basé sur le nombre de portes et la cible de portes par territoire
# - "territoires_prevus" : le nombre de territoires nécessaires dans l'horizon de prévision, basé sur le nombre de portes prévues et la cible de portes par territoire
# - "cible" : la cible de portes par territoire utilisée pour le calcul des territoires
# - "methode_retenue" : la méthode de prévision retenue, basée sur l'erreur moyenne absolue (MAE) des modèles testés
# - "mae_backtest_par_methode" : un dictionnaire avec les erreurs moyennes absolues (MAE) pour chaque méthode testée lors du backtest
# - "origines_testees" : le nombre d'années d'origine testées lors du backtest
# - "serie_annuelle" : un dictionnaire avec les années et le nombre de logements nets autorisés pour chaque année, basé sur les permis de construction et de démolition dans la zone  
def forecast(doors_now: int, series: pd.Series, h: int = 5, target: int = config.TARGET_DOORS_DEFAULT) -> dict:
    bt = backtest(series, h)
    mae = bt.assign(abs_err=bt.erreur.abs()).groupby("methode").abs_err.mean().round(1).to_dict()
    best = min(mae, key=mae.get)
    errors = bt[bt.methode == best].erreur
    last = int(series.index.max())
    added = _predict(series, last, h, best)
    lo, hi = (np.quantile(errors, [0.1, 0.9]) if len(errors) >= 5 else (np.nan, np.nan))
    future = doors_now + added
    interval = [doors_now + added - hi, doors_now + added - lo] if not np.isnan(lo) else None   # erreur = prévu − réel
    return {
        "derniere_annee_de_permis": last, "horizon_ans": h, "portes_aujourdhui": int(doors_now),
        "logements_nets_prevus": round(added), "portes_prevues": round(future),
        "intervalle_80pct": [round(v) for v in interval] if interval else None,
        "territoires_aujourdhui": math.ceil(doors_now / target), "territoires_prevus": math.ceil(future / target),
        "cible": target, "methode_retenue": best, "mae_backtest_par_methode": mae,
        "origines_testees": int(bt.origine.nunique()),
        "serie_annuelle": {int(k): float(v) for k, v in series.items()},
    }


def main():
    from equiterritoire.clustering import load_buildings
    parser = argparse.ArgumentParser()
    parser.add_argument("--zone", help="zone préparée (prepare --zone) ; par défaut Villeray (démonstration)")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--target", type=int, default=config.TARGET_DOORS_DEFAULT)
    parser.add_argument("--transformations", action="store_true", help="compter aussi les permis de transformation")
    args = parser.parse_args()
    from shapely.geometry import box
    from equiterritoire.zones import DEMO, match_zone, prepared_zones, zone_geometry
    zones = prepared_zones()
    name = match_zone(args.zone, list(zones)) if args.zone else DEMO
    if name is None:
        raise SystemExit(f"Zone non préparée : {args.zone}. Lancez d'abord : python -m equiterritoire.prepare --zone \"{args.zone}\"")
    polygon = box(*config.ZONE_BBOX) if name == DEMO else zone_geometry(name)[1]
    permits = load_permits(polygon=polygon, arrondissement=None if name == DEMO else name)
    until = last_complete_year(permits)
    series = net_dwellings_per_year(permits, args.transformations, until=until)
    doors = int(load_buildings(zones[name] / "batiments.csv").portes.sum())
    result = {"zone": name, "permis_dans_la_zone": int(len(permits)), **forecast(doors, series, args.horizon, args.target)}
    config.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    out = config.ARTIFACTS / f"prevision_{zones[name].name if name != DEMO else 'villeray'}.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Zone : {name} · {result['permis_dans_la_zone']} permis · dernière année complète : {result['derniere_annee_de_permis']}")
    print("Logements nets par année (5 dernières) :", {k: int(v) for k, v in series.tail(5).items()})
    print(f"Erreur moyenne sur le passé (total sur {args.horizon} ans), par méthode : {result['mae_backtest_par_methode']}")
    print(f"Méthode retenue : {result['methode_retenue']}")
    print(f"Portes : {result['portes_aujourdhui']} aujourd'hui → {result['portes_prevues']} dans {args.horizon} ans"
          + (f" (intervalle 80 % : {result['intervalle_80pct'][0]} à {result['intervalle_80pct'][1]})" if result["intervalle_80pct"] else ""))
    print(f"Territoires de {args.target} portes : {result['territoires_aujourdhui']} → {result['territoires_prevus']}")
    print("Sauvegardé :", out.relative_to(config.ROOT))


if __name__ == "__main__":
    main()
