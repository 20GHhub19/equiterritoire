"""Crée un FAUX GeoJSON au format « Unités d'évaluation foncière » pour tester le code sans les vraies données.
Ne jamais utiliser ces résultats dans le projet ! Usage : python tests/make_fake_uef.py"""
import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

from equiterritoire import config

rng = np.random.default_rng(1)
streets_ns = ["Rue De Gaspé", "Rue Henri-Julien", "Rue Drolet", "Rue Saint-Denis", "Rue Saint-André", "Rue Saint-Hubert", "Rue Chambord", "Rue Christophe-Colomb", "Rue De La Roche", "Avenue De Lorimier"]
streets_ew = ["Rue Jarry Est", "Rue De Castelnau Est", "Rue Villeray", "Rue De Liège Est", "Rue Gounod"]
rows, geoms = [], []
x0, y0 = 294700, 5044700          # coordonnées MTM8 approximatives du secteur
for i, s in enumerate(streets_ns):
    for j in range(80):
        x, y = x0 + i * 180, y0 + j * 18
        n = int(rng.choice([1, 2, 3, 3, 4, 6, 8, 24], p=[.2, .2, .2, .15, .1, .08, .05, .02]))
        rows.append({"ID_UEV": len(rows), "CIVIQUE_DEBUT": 7000 + 2 * j, "CIVIQUE_FIN": 7000 + 2 * j, "NOM_RUE": s,
                     "NOMBRE_LOGEMENT": n if rng.random() > 0.05 else None, "ETAGE_HORS_SOL": 2 + (n > 6) * 4,
                     "SUPERFICIE_BATIMENT": round(float(70 * n + rng.normal(0, 25)), 1),
                     "ANNEE_CONSTRUCTION": 1925, "CODE_UTILISATION": 1000, "CATEGORIE_UEF": "Régulier"})
        geoms.append(box(x - 6, y - 6, x + 6, y + 6))
for i, s in enumerate(streets_ew):
    for j in range(70):
        x, y = x0 - 60 + j * 25, y0 + 120 + i * 220
        rows.append({"ID_UEV": len(rows), "CIVIQUE_DEBUT": 100 + 2 * j, "CIVIQUE_FIN": 100 + 2 * j, "NOM_RUE": s,
                     "NOMBRE_LOGEMENT": int(rng.choice([0, 2, 3, 5])), "ETAGE_HORS_SOL": 3, "ANNEE_CONSTRUCTION": 1950,
                     "SUPERFICIE_BATIMENT": round(float(rng.uniform(80, 400)), 1),
                     "CODE_UTILISATION": 1000, "CATEGORIE_UEF": "Régulier"})
        geoms.append(box(x - 6, y - 6, x + 6, y + 6))
for j in range(6):                 # quelques commerces sans logement déclaré : ils ne doivent jamais être estimés
    x, y = x0 + 30 + j * 40, y0 - 40
    rows.append({"ID_UEV": len(rows), "CIVIQUE_DEBUT": 6900 + 2 * j, "CIVIQUE_FIN": 6900 + 2 * j, "NOM_RUE": "Rue Saint-Denis",
                 "NOMBRE_LOGEMENT": None, "ETAGE_HORS_SOL": 1, "ANNEE_CONSTRUCTION": 1960,
                 "SUPERFICIE_BATIMENT": 300.0, "CODE_UTILISATION": 5000, "CATEGORIE_UEF": "Régulier"})
    geoms.append(box(x - 6, y - 6, x + 6, y + 6))
gdf = gpd.GeoDataFrame(pd.DataFrame(rows), geometry=geoms, crs=config.CRS_METRES).to_crs("EPSG:4326")
config.RAW_GEOJSON.parent.mkdir(parents=True, exist_ok=True)
gdf.to_file(config.RAW_GEOJSON, driver="GeoJSON")
print("Faux fichier :", config.RAW_GEOJSON.relative_to(config.ROOT), len(gdf), "unités ; bornes :", [round(v, 4) for v in gdf.total_bounds])

import sys
if "--limites" in sys.argv:          # phase 3 : fausses limites (deux zones qui se partagent le secteur), jamais par défaut
    from equiterritoire.zones import LIMITS
    if LIMITS.exists() and "--forcer" not in sys.argv:
        print("Limites déjà présentes : non remplacées (ajouter --forcer pour écraser).")
    else:
        w, s_, e, n = gdf.total_bounds
        mid = (s_ + n) / 2
        zones = gpd.GeoDataFrame({"NOM": ["Test-Nord", "Test-Sud"], "TYPE": ["Arrondissement", "Ville liée"]},
                                 geometry=[box(w - 0.001, mid, e + 0.001, n + 0.001), box(w - 0.001, s_ - 0.001, e + 0.001, mid)],
                                 crs="EPSG:4326")
        zones.to_file(LIMITS, driver="GeoJSON")
        print("Fausses limites :", LIMITS.relative_to(config.ROOT), list(zones.NOM))

if "--permis" in sys.argv:           # phase 4 : faux permis 2000-2025 (constructions en hausse, quelques démolitions)
    from equiterritoire.forecast import PERMITS
    if PERMITS.exists() and "--forcer" not in sys.argv:
        print("Permis déjà présents : non remplacés (ajouter --forcer pour écraser).")
    else:
        rng = np.random.default_rng(0)
        w, s_, e, n = gdf.total_bounds
        rows = []
        for year in range(2000, 2026):
            for _ in range(rng.poisson(6 + (year - 2000) * 0.3)):
                rows.append({"date_emission": f"{year}-{rng.integers(1, 13):02d}-15", "code_type_base_demande": "CO",
                             "nb_logements": int(rng.choice([1, 2, 3, 6, 12])), "longitude": rng.uniform(w, e),
                             "latitude": rng.uniform(s_, n), "arrondissement": "Test-Nord"})
            for _ in range(rng.poisson(1)):
                rows.append({"date_emission": f"{year}-06-01", "code_type_base_demande": "DE", "nb_logements": int(rng.choice([1, 2])),
                             "longitude": rng.uniform(w, e), "latitude": rng.uniform(s_, n), "arrondissement": "Test-Nord"})
        pd.DataFrame(rows).to_csv(PERMITS, index=False)
        print("Faux permis :", PERMITS.relative_to(config.ROOT), len(rows), "lignes")

