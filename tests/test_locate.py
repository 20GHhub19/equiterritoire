"""Repérer une position : adresse tapée, adresse extraite de la demande, position GPS. Petit quartier inventé, sans clé."""
import pandas as pd

from equiterritoire.assistant import TerritoryRequest, parse_request_full
from equiterritoire.locate import find_address, nearest_address, start_from

DF = pd.DataFrame({
    "NOM_RUE": ["Rue Saint-Denis", "Rue Saint-Denis", "Rue Saint-Denis", "Rue Drolet (MTL)", "Rue Jarry Est"],
    "CIVIQUE_DEBUT": [7400, 7410, 7420, 7100, 500],
    "portes": [4, 6, 2, 3, 8],
    "lat": [45.5400, 45.5401, 45.5402, 45.5420, 45.5450],
    "lon": [-73.6200, -73.6201, -73.6202, -73.6150, -73.6100],
})


class FakeChain:
    def __init__(self, answer):
        self.answer = answer

    def invoke(self, _):
        return self.answer


def test_exact_and_abbreviated_address_are_found():
    r = find_address(DF, "7410 rue St-Denis")
    assert r["trouve"] and r["exacte"] and r["adresse"] == "7410 Rue Saint-Denis"
    assert find_address(DF, "7100 Drolet")["adresse"] == "7100 Rue Drolet"      # suffixe « (MTL) » ignoré


def test_missing_number_gives_nearest_address_on_same_street():
    r = find_address(DF, "7415 rue Saint-Denis")
    assert r["trouve"] and not r["exacte"] and r["adresse"].startswith(("7410", "7420"))


def test_unknown_street_or_no_number_is_refused():
    assert not find_address(DF, "1 rue Inexistante")["trouve"]
    assert not find_address(DF, "rue Saint-Denis")["trouve"]


def test_gps_inside_and_outside_zone():
    inside = nearest_address(DF, 45.54005, -73.62005)
    assert inside["trouve"] and inside["distance_m"] < 50
    assert not nearest_address(DF, 45.60, -73.50)["trouve"]          # plusieurs km : hors du quartier


def test_start_from_moves_departure_only():
    facts = {"depart": "7420 Rue Saint-Denis", "depart_rue": "Rue Saint-Denis", "portes": 12}
    moved = start_from(facts, DF, 1)
    assert moved["depart"] == "7410 Rue Saint-Denis" and moved["portes"] == 12


def test_request_returns_address_and_keeps_size_control():
    chain = FakeChain(TerritoryRequest(target_doors=5000, language="fr", address="7400 rue Saint-Denis"))
    r = parse_request_full(chain, "…")
    assert r["address"] == "7400 rue Saint-Denis" and r["target"] == 300 and r["warnings"]
