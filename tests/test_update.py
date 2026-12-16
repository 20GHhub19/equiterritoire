"""Phase 1 et 2 : portes estimées seulement pour le résidentiel ; nouvelle adresse -> territoire du plus proche
voisin, rééquilibrage local seulement si le plafond est dépassé."""
import numpy as np
import pandas as pd

from equiterritoire.estimation import estimate_missing_doors, is_residential
from equiterritoire.update import add_address, locate_new_address

DF = pd.DataFrame({
    "NOM_RUE": ["Rue Drolet"] * 4 + ["Rue Gounod"] * 4,
    "CIVIQUE_DEBUT": [7000, 7002, 7004, 7010, 100, 102, 104, 106],
    "portes": [6, 6, 6, 6, 4, 4, 4, 4],
    "x": [0, 25, 50, 125, 200, 225, 250, 275], "y": [0.0] * 8,
    "lat": [45.54] * 8, "lon": [-73.62 + i * 0.0003 for i in range(8)],
})
LABELS = np.array([0, 0, 0, 0, 1, 1, 1, 1])


def test_only_residential_units_are_estimated():
    units = pd.DataFrame({
        "NOMBRE_LOGEMENT": [2, 3, 4, 6] * 10 + [None, None],
        "ETAGE_HORS_SOL": [2, 2, 3, 3] * 10 + [2, 1], "SUPERFICIE_BATIMENT": [120, 180, 250, 400] * 10 + [200, 300],
        "ANNEE_CONSTRUCTION": [1925] * 42, "CODE_UTILISATION": [1000] * 40 + [1000, 5000]})
    out, rep = estimate_missing_doors(units)
    assert rep["dont_residentielles_estimees"] == 1 and out.LOGEMENT_ESTIME.iloc[40] >= 1
    assert pd.isna(out.NOMBRE_LOGEMENT.iloc[41]) and out.LOGEMENT_ESTIME.iloc[41] == 0      # le commerce n'est pas inventé
    assert list(is_residential(["1000", "1999", "5000", "abc"])) == [True, True, False, False]


def test_new_address_is_interpolated_between_neighbours():
    r = locate_new_address(DF, "7006 rue Drolet")
    assert r["trouve"] and not r["existante"] and 50 < r["x"] < 125          # entre le 7004 (50 m) et le 7010 (125 m)
    assert locate_new_address(DF, "7002 rue Drolet")["existante"]


def test_small_addition_goes_to_nearest_territory_without_moving_anything():
    df2, lab2, rep = add_address(DF, LABELS, x=140, y=0, portes=2, target=30, rue="Rue Drolet", numero=7012)
    assert rep["territoire"] == 0 and not rep["depasse"] and rep["deplacees"] == [] and len(df2) == 9
    assert lab2[-1] == 0 and list(lab2[:8]) == list(LABELS)


def test_large_addition_triggers_local_rebalancing():
    # +12 portes près de la frontière : territoire 0 = 36 > plafond 37,5 ? non ; +20 -> 44 > 37,5 : rééquilibrage
    df2, lab2, rep = add_address(DF, LABELS, x=140, y=0, portes=20, target=30, rue="Rue Drolet", numero=7012)
    assert rep["depasse"] and rep["charge_finale"] <= rep["charge_apres"]
    assert rep["part_inchangee"] >= 0.75                                      # l'essentiel du découpage ne bouge pas
    assert rep["territoire_final"] == lab2[-1]
