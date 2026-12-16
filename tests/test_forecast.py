"""Phase 4 : série des logements nets, prévision comparée sur le passé, nombre de territoires prévu."""
import pandas as pd

from equiterritoire.forecast import backtest, forecast, net_dwellings_per_year


def test_net_dwellings_add_constructions_and_subtract_demolitions():
    permits = pd.DataFrame({"annee": [2020, 2020, 2021, 2021], "code_type_base_demande": ["CO", "DE", "CO", "TR"],
                            "nb_logements": [12, 2, 6, 4]})
    s = net_dwellings_per_year(permits)
    assert s.to_dict() == {2020: 10.0, 2021: 6.0}                     # TR ignoré par défaut
    assert net_dwellings_per_year(permits, include_transformations=True)[2021] == 10.0


def test_steady_series_is_forecast_without_error():
    series = pd.Series(20.0, index=range(2000, 2026))
    bt = backtest(series, h=5)
    assert bt.erreur.abs().max() < 1e-6
    r = forecast(1000, series, h=5, target=80)
    assert r["logements_nets_prevus"] == 100 and r["portes_prevues"] == 1100
    assert r["territoires_aujourdhui"] == 13 and r["territoires_prevus"] == 14


def test_growing_series_prefers_trend_and_interval_contains_forecast():
    series = pd.Series([float(5 + 2 * i) for i in range(26)], index=range(2000, 2026))
    r = forecast(5000, series, h=3, target=80)
    assert r["methode_retenue"] == "tendance_10_ans"
    lo, hi = r["intervalle_80pct"]
    assert lo <= r["portes_prevues"] <= hi


def test_demolitions_negatives_renovations_et_annee_partielle():
    """Format réel de la Ville : DE déjà négatif, « Rénovation » classée CO, année en cours partielle."""
    import pandas as pd
    from equiterritoire.forecast import last_complete_year, net_dwellings_per_year
    p = pd.DataFrame({"code_type_base_demande": ["CO", "CO", "DE", "DE", "CO"],
                      "description_type_demande": ["Construction", "Rénovation", "Démolition", "Démolition", "Construction"],
                      "nb_logements": [10, 4, -3, 2, 7], "annee": [2024, 2024, 2024, 2024, 2025],
                      "date": pd.to_datetime(["2024-03-01"] * 4 + ["2025-11-23"])})
    assert last_complete_year(p) == 2024
    assert net_dwellings_per_year(p, until=2024).to_dict() == {2024: 5.0}   # 10 − 3 − 2
