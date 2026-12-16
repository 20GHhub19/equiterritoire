"""Phase 2 : une nouvelle adresse arrive (immeuble neuf, conversion) -> prédire son territoire et ne rééquilibrer
que là où c'est nécessaire, pour que les territoires déjà attribués restent stables.

1. Position : le GPS donne le point exact ; une adresse tapée est placée par interpolation entre les numéros
   voisins de la même rue (même parité de préférence). Si l'adresse existe déjà, on lui ajoute des portes.
2. Territoire prédit : celui de l'adresse existante la plus proche (« 1 plus proche voisin »). On n'utilise pas
   le centre le plus proche, car après le rééquilibrage certaines adresses ne sont plus dans le territoire de
   leur centre le plus proche : le plus proche voisin respecte exactement le découpage affiché.
3. Si ce territoire dépasse le plafond (1,25 × cible), on relance le rééquilibrage à partir du découpage actuel :
   seuls les territoires trop chargés cèdent des adresses en bordure, le reste ne bouge pas.
4. Rapport : territoire, charge avant / après, adresses déplacées et part du découpage inchangée.
"""
import numpy as np
import pandas as pd
from pyproj import Transformer

from equiterritoire import config
from equiterritoire.assistant import street_label
from equiterritoire.clustering import rebalance
from equiterritoire.locate import find_address

_TO_METRES = Transformer.from_crs("EPSG:4326", config.CRS_METRES, always_xy=True)
_TO_DEGREES = Transformer.from_crs(config.CRS_METRES, "EPSG:4326", always_xy=True)


def locate_new_address(df: pd.DataFrame, text: str) -> dict:
    """Adresse tapée -> position (x, y). Renvoie aussi si l'adresse existe déjà (index) ou a été interpolée."""
    found = find_address(df, text)
    if not found["trouve"]:
        return found
    import re
    number = int(re.search(r"\d+", text).group())
    street = street_label(df.loc[found["index"], "NOM_RUE"])
    same = df[df.NOM_RUE.map(street_label) == street]
    if found["exacte"]:
        row = df.loc[found["index"]]
        return {"trouve": True, "existante": True, "index": found["index"], "rue": row.NOM_RUE, "numero": number,
                "x": float(row.x), "y": float(row.y), "message": f"{found['adresse']} existe déjà : on lui ajoute des portes."}
    parity = same[same.CIVIQUE_DEBUT % 2 == number % 2]
    pool = parity if len(parity) >= 2 else same
    below, above = pool[pool.CIVIQUE_DEBUT < number], pool[pool.CIVIQUE_DEBUT > number]
    if len(below) and len(above):
        a, b = below.loc[below.CIVIQUE_DEBUT.idxmax()], above.loc[above.CIVIQUE_DEBUT.idxmin()]
        w = (number - a.CIVIQUE_DEBUT) / (b.CIVIQUE_DEBUT - a.CIVIQUE_DEBUT)
        x, y = a.x + w * (b.x - a.x), a.y + w * (b.y - a.y)
        how = f"placée entre le {int(a.CIVIQUE_DEBUT)} et le {int(b.CIVIQUE_DEBUT)} {street}"
    else:
        ref = (below if len(below) else above)
        r = ref.loc[(ref.CIVIQUE_DEBUT - number).abs().idxmin()]
        x, y = r.x, r.y
        how = f"placée au {int(r.CIVIQUE_DEBUT)} {street}, numéro existant le plus proche (bout de rue)"
    return {"trouve": True, "existante": False, "rue": same.iloc[0].NOM_RUE, "numero": number, "x": float(x), "y": float(y),
            "message": f"Nouvelle adresse {number} {street} : {how}."}


def point_from_gps(lat: float, lon: float) -> tuple[float, float]:
    x, y = _TO_METRES.transform(lon, lat)
    return float(x), float(y)


def add_address(df: pd.DataFrame, labels: np.ndarray, *, x: float, y: float, portes: int, target: int,
                rue: str = "Nouvelle adresse", numero: int = 0, existing_index=None) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """Ajoute une adresse (ou des portes à une adresse existante), prédit son territoire, rééquilibre si besoin."""
    df2, labels2 = df.copy(), labels.copy()
    if "ajoutee" not in df2.columns:
        df2["ajoutee"] = False
    if existing_index is not None:                        # adresse connue : on augmente ses portes
        pos = df2.index.get_loc(existing_index)
        df2.loc[existing_index, "portes"] = int(df2.loc[existing_index, "portes"]) + int(portes)
        df2.loc[existing_index, "ajoutee"] = True
        t = int(labels2[pos])
        neighbour_m = 0.0
    else:
        d = np.hypot(df2.x.to_numpy() - x, df2.y.to_numpy() - y)
        nearest = int(np.argmin(d))
        t, neighbour_m = int(labels2[nearest]), float(d[nearest])
        lon, lat = _TO_DEGREES.transform(x, y)
        new = {c: None for c in df2.columns}
        new.update({"NOM_RUE": rue, "CIVIQUE_DEBUT": int(numero), "portes": int(portes), "x": x, "y": y,
                    "lon": lon, "lat": lat, "ajoutee": True})
        if "portes_estimees" in df2.columns:
            new["portes_estimees"] = 0
        if "etages" in df2.columns:
            new["etages"] = np.nan
        df2 = pd.concat([df2, pd.DataFrame([new])], ignore_index=True)
        labels2 = np.append(labels2, t)
    upper = config_upper(target)
    load_before = int(df.portes.to_numpy()[labels == t].sum())
    load_after = int(df2.portes.to_numpy()[labels2 == t].sum())
    report = {"territoire": t, "distance_voisin_m": round(neighbour_m), "charge_avant": load_before,
              "charge_apres": load_after, "plafond": upper, "depasse": load_after > upper, "deplacees": []}
    if load_after > upper:
        labels3 = rebalance(df2, labels2, target)
        changed = np.where(labels3 != labels2)[0]
        report["deplacees"] = [{"adresse": f"{int(df2.CIVIQUE_DEBUT.iloc[i])} {street_label(df2.NOM_RUE.iloc[i])}",
                                "portes": int(df2.portes.iloc[i]), "de": int(labels2[i]), "vers": int(labels3[i])} for i in changed]
        report["charge_finale"] = int(df2.portes.to_numpy()[labels3 == t].sum())
        labels2 = labels3
    else:
        report["charge_finale"] = load_after
    new_pos = df2.index.get_loc(existing_index) if existing_index is not None else len(df2) - 1
    report["territoire_final"] = int(labels2[new_pos])
    moved_existing = sum(1 for m in report["deplacees"] if m["adresse"] != f"{int(numero)} {street_label(rue)}"
                         or existing_index is not None)
    report["adresses_existantes_deplacees"] = moved_existing
    report["part_inchangee"] = round(1 - moved_existing / len(df), 4)   # stabilité du découpage déjà attribué
    return df2, labels2, report


def config_upper(target: int, tol: float = 0.25) -> float:
    return round(target * (1 + tol), 2)
