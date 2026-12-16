"""Export vers NW Scheduler : boucler le parcours « NW Scheduler → Equiterritoire → NW Scheduler ».

NW Scheduler n'importe pas le GeoJSON, mais il importe deux fichiers CSV (format décrit dans sa documentation,
« Import from CSV file ») :
  - territoires : Category, Number, Area, Type, CustomNotes1, CustomNotes2, Boundary
    Boundary = une seule forme, points « [longitude,latitude] » séparés par des virgules, dernier point = premier ;
  - adresses : Category, TerritoryNumber, Type, Number, Street, City, Latitude, Longitude, Notes
    (NW Scheduler rattache chaque adresse au territoire par Category + TerritoryNumber, sinon par ses coordonnées).
Limite honnête : format conforme à la documentation, pas encore essayé dans le logiciel. Toujours importer d'abord
dans une copie de sauvegarde des données NW Scheduler.
"""
import io
import zipfile

import pandas as pd

from equiterritoire.assistant import street_label

CATEGORY = "Equiterritoire"
SIMPLIFY_DEG = 0.00003        # ≈ 3 m : contour allégé, forme inchangée à l'œil

README = """Import dans NW Scheduler (à faire sur une COPIE DE SAUVEGARDE de vos données)

1. Territoires > Import > Import from CSV file : choisir nws_territoires.csv
   (crée les territoires de la catégorie « {category} », avec leur contour, leur titre et leur fiche).
2. Puis importer nws_adresses.csv de la même façon : chaque adresse est rattachée à son territoire
   par Category + TerritoryNumber.
3. Vérifier quelques territoires sur la carte avant de les attribuer.

Proposition générée par Equiterritoire et validée par : {validator}
Taille visée : {target} portes par territoire · {n} territoires · {n_addresses} adresses
Format conforme à la documentation de NW Scheduler ; pas encore essayé dans le logiciel.
"""


def nws_boundary(geometry) -> str:
    """Contour au format NW Scheduler : une seule forme, longitude d'abord, fermée."""
    if geometry.geom_type == "MultiPolygon":            # NW Scheduler n'accepte qu'une forme : on garde la plus grande
        geometry = max(geometry.geoms, key=lambda g: g.area)
    geometry = geometry.simplify(SIMPLIFY_DEG, preserve_topology=True)
    coords = list(geometry.exterior.coords)
    if coords[0] != coords[-1]:
        coords.append(coords[0])
    return ",".join(f"[{x:.6f},{y:.6f}]" for x, y in coords)


def nws_territories(polys, cards: dict, validator: str, category: str = CATEGORY) -> pd.DataFrame:
    """Une ligne par territoire ; le titre et la fiche viennent du modèle de fondation quand ils existent."""
    rows = []
    for p in polys.itertuples():
        t = int(p.territoire)
        card = cards.get(t, (None,))[0]
        rows.append({"Category": category, "Number": t + 1,
                     "Area": card.titre if card else f"{int(p.portes)} portes",
                     "Type": "InPerson",
                     "CustomNotes1": card.description if card else "",
                     "CustomNotes2": f"{int(p.portes)} portes · {int(p.adresses)} adresses · validé par {validator}",
                     "Boundary": nws_boundary(p.geometry)})
    return pd.DataFrame(rows)


def nws_addresses(df: pd.DataFrame, labels, category: str = CATEGORY) -> pd.DataFrame:
    """Une ligne par adresse (pas de numéros d'appartement dans les données : le nombre de logements va en note)."""
    return pd.DataFrame({
        "Category": category, "TerritoryNumber": labels + 1, "Type": "House",
        "Number": df.CIVIQUE_DEBUT.astype(int).values, "Street": df.NOM_RUE.map(street_label).values,
        "City": "Montréal", "Latitude": df.lat.round(6).values, "Longitude": df.lon.round(6).values,
        "Notes": [f"{int(n)} logement{'s' if n > 1 else ''}" + (f" (dont {int(e)} estimé(s))" if e else "") + (" – adresse ajoutée" if a else "")
                  for n, e, a in zip(df.portes, df.get("portes_estimees", pd.Series(0, index=df.index)).fillna(0),
                                     df.get("ajoutee", pd.Series(False, index=df.index)).fillna(False))],
    }).sort_values(["TerritoryNumber", "Street", "Number"])


def nws_zip(polys, df, labels, cards: dict, validator: str, target: int) -> bytes:
    """Zip prêt pour NW Scheduler : territoires, adresses et mode d'emploi. CSV en UTF-8 avec BOM (accents sous Windows)."""
    territories, addresses = nws_territories(polys, cards, validator), nws_addresses(df, labels)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("nws_territoires.csv", territories.to_csv(index=False).encode("utf-8-sig"))
        z.writestr("nws_adresses.csv", addresses.to_csv(index=False).encode("utf-8-sig"))
        z.writestr("LISEZMOI.txt", README.format(category=CATEGORY, validator=validator, target=target,
                                                 n=len(territories), n_addresses=len(addresses)))
    return buffer.getvalue()
