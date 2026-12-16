"""Le dossier de terrain réunit les deux composantes et signale clairement une fiche de secours."""
import pandas as pd

from equiterritoire.assistant import TerritoryCard
from equiterritoire.dossier import card_origin, readable_checks, territory_dossier_html

FACTS = {"territoire": 0, "adresses": 2, "portes": 9, "depart": "10 Rue Jarry Est", "depart_rue": "Rue Jarry Est",
         "plus_grande_adresse": {"adresse": "10 Rue Jarry Est", "portes": 6},
         "rues": [{"rue": "Rue Jarry Est", "de": 10, "a": 20, "portes": 9}]}
GEO = {"type": "Polygon", "coordinates": [[[-73.6, 45.5], [-73.59, 45.5], [-73.59, 45.51], [-73.6, 45.5]]]}


def test_origin_distinguishes_model_and_fallback():
    assert "modèle de fondation" in card_origin({"sans_chiffre": True, "modele": "m"})
    assert "secours" in card_origin({"bloquee": True})
    assert "secours" in card_origin({"erreur_service": "Timeout"})
    assert "secours" in card_origin({"modele_indisponible": True})


def test_readable_checks_ignore_token_counts():
    out = readable_checks({"sans_chiffre": False, "jetons_entree": 120})
    assert out == [("Aucun chiffre écrit par le modèle (les chiffres viennent du code)", False)]


def test_dossier_contains_card_figures_validator_and_escapes_text():
    card = TerritoryCard(titre="Jarry <b>", description="Partir de Jarry.", rues_citees=["Rue Jarry Est"])
    addresses = pd.DataFrame({"Rue": ["Rue Jarry Est"], "Numéro": [10], "Portes": [6]})
    page = territory_dossier_html(card, {"sans_chiffre": True}, FACTS, addresses, GEO, 80, "Marie")
    assert "Partir de Jarry." in page and "Validé par : Marie" in page and "<svg" in page
    assert "Jarry &lt;b&gt;" in page and "Jarry <b>" not in page


def test_dossier_map_shows_each_address_with_its_doors_and_start():
    card = TerritoryCard(titre="Jarry", description="Partir de Jarry.", rues_citees=["Rue Jarry Est"])
    addresses = pd.DataFrame({"Rue": ["Rue Jarry Est", "Rue Jarry Est"], "Numéro": [10, 20], "Portes": [6, 3],
                              "lat": [45.505, 45.506], "lon": [-73.595, -73.594]})
    page = territory_dossier_html(card, {}, FACTS, addresses, GEO, 80)
    assert page.count("<circle") == 2 and "10 Rue Jarry Est : 6 porte(s)" in page
    assert "#1E8449" in page                       # le départ (10 Rue Jarry Est) est en vert
