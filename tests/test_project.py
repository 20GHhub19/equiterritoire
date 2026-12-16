"""Tests sans clé d'API (faux modèle de fondation). Lancer : pytest -q
Prérequis : données préparées (vraies, ou fausses via python scripts/make_fake_uef.py puis python -m equiterritoire.prepare)."""
from pathlib import Path

import pandas as pd
import pytest

from equiterritoire import config
from equiterritoire.assistant import (TerritoryCard, TerritoryRequest, check_card, fallback_card, parse_request,
                           territory_facts, validate_request, write_card)
from equiterritoire.clustering import compare, grid_baseline, kmeans_balanced, kmeans_weighted, n_territories, territory_polygons

DATA = config.PROCESSED.with_suffix(".csv")
needs_data = pytest.mark.skipif(not DATA.exists(), reason="préparer les données d'abord")


class FakeChain:
    def __init__(self, answer=None, error=None):
        self.answer, self.error = answer, error

    def invoke(self, _):
        if self.error:
            raise self.error
        return self.answer


def test_number_of_territories():
    assert n_territories(800, 80) == 10 and n_territories(801, 80) == 11


def test_request_bounds_and_default():
    assert validate_request(TerritoryRequest(target_doors=5000))[0] == config.TARGET_DOORS_MAX
    assert validate_request(TerritoryRequest(target_doors=None))[0] == config.TARGET_DOORS_DEFAULT


def test_request_service_failure_uses_default():
    target, lang, warnings = parse_request(FakeChain(error=TimeoutError()), "80 portes")
    assert target == config.TARGET_DOORS_DEFAULT and warnings


@needs_data
def test_every_building_assigned_and_balance_improves():
    df = pd.read_csv(DATA)
    labels = kmeans_balanced(df, 80)
    assert len(labels) == len(df)
    table = compare(df, 80).set_index("methode")
    assert table.loc["kmeans_equilibre", "coef_variation"] <= table.loc["reference_grille", "coef_variation"]


@needs_data
def test_card_checks_catch_invented_and_foreign_streets():
    df = pd.read_csv(DATA)
    labels = kmeans_weighted(df, 80)
    facts = territory_facts(df, labels, 0)
    zone = sorted(df.NOM_RUE.unique())
    own = facts["rues"][0]["rue"]
    good = TerritoryCard(titre="t", description=f"Commencer par {own} puis continuer.", rues_citees=[own])
    assert all(check_card(good, facts, zone).values())
    invented = good.model_copy(update={"rues_citees": ["Rue Imaginaire"]})
    assert not check_card(invented, facts, zone)["rues_citees_existent"]
    foreign = next(s for s in zone if s not in {r["rue"] for r in facts["rues"]})
    elsewhere = good.model_copy(update={"description": f"Commencer par {own} puis {foreign}."})
    assert not check_card(elsewhere, facts, zone)["aucune_rue_hors_territoire"]
    digits = good.model_copy(update={"description": f"Il y a 42 portes sur {own}."})
    assert not check_card(digits, facts, zone)["sans_chiffre"]


@needs_data
def test_blocked_card_falls_back_to_code_only_card():
    df = pd.read_csv(DATA)
    labels = kmeans_weighted(df, 80)
    facts = territory_facts(df, labels, 0)
    bad = TerritoryCard(titre="t", description="Rue Imaginaire.", rues_citees=["Rue Imaginaire"])
    card, checks = write_card(FakeChain(bad), facts, sorted(df.NOM_RUE.unique()))
    assert checks["bloquee"] and card == fallback_card(facts)


@needs_data
def test_polygons_one_per_territory():
    df = pd.read_csv(DATA)
    labels = kmeans_balanced(df, 80)
    polys = territory_polygons(df, labels)
    assert len(polys) == len(set(labels)) and polys.portes.sum() == df.portes.sum()


# ---------- Cours 11 : IA digne de confiance ----------
from equiterritoire.assistant import explain_size
from equiterritoire.trust import ALLOWED_COLUMNS, check_no_personal_data, write_model_card, write_trace


def test_personal_columns_are_refused():
    assert check_no_personal_data(["NOM_RUE", "portes"]) == []
    assert check_no_personal_data(["NOM_RUE", "nom_occupant", "statut_visite"]) == ["nom_occupant", "statut_visite"]


@needs_data
def test_prepared_data_has_only_allowed_columns():
    assert set(pd.read_csv(DATA).columns) <= ALLOWED_COLUMNS


def test_trace_records_versions(tmp_path, monkeypatch):
    import equiterritoire.trust as trust
    monkeypatch.setattr(trust, "TRACES", tmp_path / "traces.jsonl")
    rec = write_trace("test", cible=80)
    line = (tmp_path / "traces.jsonl").read_text(encoding="utf-8").strip()
    assert rec["versions"]["algorithme"] and '"cible": 80' in line


def test_model_card_lists_limits_and_excluded_uses(tmp_path, monkeypatch):
    import equiterritoire.trust as trust
    monkeypatch.setattr(trust, "MODEL_CARD", tmp_path / "fiche.json")
    card = write_model_card(100, 800, 80, [{"methode": "x"}])
    assert card["limites"] and "attribution automatique sans validation humaine" in card["usages_exclus"]


def test_explain_size_is_faithful_to_facts():
    facts = {"portes": 120, "plus_grande_adresse": {"adresse": "7070 Rue Test", "portes": 30}}
    text = explain_size(facts, 80)
    assert "+50%" in text.replace(" ", "") and "30 portes" in text and "25%" in text.replace(" ", "")


# ---------- Cours 7 : tests de comportement (métamorphiques) ; cours 8 : sortie brute + jetons ----------
from sklearn.metrics import adjusted_rand_score
from equiterritoire.assistant import unpack
from equiterritoire.clustering import evaluate


@needs_data
def test_metamorphic_row_order_does_not_change_quality():
    """Invariance : mélanger l'ordre des lignes ne doit pas changer la qualité du découpage."""
    df = pd.read_csv(DATA)
    shuffled = df.sample(frac=1, random_state=3).reset_index(drop=True)
    a, b = evaluate(df, kmeans_balanced(df, 80), 80), evaluate(shuffled, kmeans_balanced(shuffled, 80), 80)
    assert a["territoires"] == b["territoires"]
    assert abs(a["part_a_25pct_de_la_cible"] - b["part_a_25pct_de_la_cible"]) <= 0.15


@needs_data
def test_metamorphic_larger_target_gives_fewer_territories():
    """Direction attendue : une cible plus grande donne moins de territoires."""
    df = pd.read_csv(DATA)
    assert len(set(kmeans_balanced(df, 120))) < len(set(kmeans_balanced(df, 60)))


@needs_data
def test_metamorphic_doubling_doors_and_target_keeps_count():
    """Changement d'échelle : doubler toutes les portes ET la cible ne change pas le nombre de territoires."""
    df = pd.read_csv(DATA)
    double = df.assign(portes=df.portes * 2)
    assert len(set(kmeans_balanced(double, 160))) == len(set(kmeans_balanced(df, 80)))


def test_unpack_reads_tokens_and_rejects_schema_errors():
    card = TerritoryCard(titre="t", description="d", rues_citees=["Rue A"])

    class Raw:
        usage_metadata = {"input_tokens": 410, "output_tokens": 95}
    parsed, usage = unpack({"raw": Raw(), "parsed": card, "parsing_error": None})
    assert parsed == card and usage == {"jetons_entree": 410, "jetons_sortie": 95}
    with pytest.raises(ValueError):
        unpack({"raw": Raw(), "parsed": None, "parsing_error": "champ manquant"})


def test_sans_chiffre_accepte_les_rues_numerotees():
    """Rosemont : « 8e Avenue » est un nom de rue, pas un chiffre inventé ; « 80 portes » reste bloqué."""
    from equiterritoire.assistant import TerritoryCard, check_card
    facts = {"rues": [{"rue": "8e Avenue"}, {"rue": "Rue Beaubien Est"}]}
    zone = ["8e Avenue", "Rue Beaubien Est", "9e Avenue"]
    ok = TerritoryCard(titre="t", description="Commencez sur la 8e Avenue, puis la rue Beaubien.", rues_citees=["8e Avenue"])
    bad = TerritoryCard(titre="t", description="Commencez sur la 8e Avenue : 80 portes.", rues_citees=["8e Avenue"])
    assert check_card(ok, facts, zone)["sans_chiffre"]
    assert not check_card(bad, facts, zone)["sans_chiffre"]
