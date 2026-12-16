"""FACULTATIF – Plan B / complément (cours 4) : prédire le nombre de logements d'un bâtiment.

Utilité : les unités sans NOMBRE_LOGEMENT sont exclues du découpage par défaut. Ce modèle supervisé estime
leurs portes à partir de caractéristiques observables. Ce script l'ÉVALUE ; son usage (estimer les unités
résidentielles sans donnée et les inclure dans le découpage) est dans estimation.py et prepare --estimer-portes.

Usage :  python -m equiterritoire.plan_b_regression
Démarche du cours 4 :
  - cible observable : NOMBRE_LOGEMENT (≥ 1) ; entrées connues sans la cible : étages, surface, année, usage ;
  - découpage PAR ADRESSE (les unités d'un même condo ne sont jamais à la fois en entraînement et en test : fuite) ;
  - références : médiane globale, médiane par usage ; puis un modèle ;
  - choix sur la validation, test utilisé UNE seule fois ; MAE, RMSE, R² et erreur à l'échelle d'un territoire.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit

from equiterritoire import config
from equiterritoire.prepare import load_zone

from equiterritoire.estimation import CAT, NUM, make_door_model   # même modèle que celui utilisé pour estimer


def load_units() -> pd.DataFrame:
    gdf = load_zone()
    df = pd.DataFrame(gdf.drop(columns="geometry"))
    for c in NUM + ["NOMBRE_LOGEMENT"]:
        df[c] = pd.to_numeric(df.get(c), errors="coerce")
    df["CODE_UTILISATION"] = df["CODE_UTILISATION"].astype(str)
    df["adresse"] = df["NOM_RUE"].astype(str) + "|" + df["CIVIQUE_DEBUT"].astype(str)
    return df


def split_by_address(df, seed=0):
    """60 / 20 / 20 en gardant chaque adresse dans un seul ensemble."""
    g1 = GroupShuffleSplit(n_splits=1, test_size=0.4, random_state=seed)
    tr, rest = next(g1.split(df, groups=df.adresse))
    rest_df = df.iloc[rest]
    g2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
    va, te = next(g2.split(rest_df, groups=rest_df.adresse))
    return df.iloc[tr], rest_df.iloc[va], rest_df.iloc[te]


def metrics(y, p):
    return {"MAE": round(mean_absolute_error(y, p), 3), "RMSE": round(float(np.sqrt(mean_squared_error(y, p))), 3),
            "R2": round(r2_score(y, p), 3)}


def main():
    df = load_units()
    known = df[df.NOMBRE_LOGEMENT >= 1]
    missing = df[df.NOMBRE_LOGEMENT.isna()]
    train, val, test = split_by_address(known)
    y_tr, y_va, y_te = train.NOMBRE_LOGEMENT, val.NOMBRE_LOGEMENT, test.NOMBRE_LOGEMENT

    results = {}
    results["reference_mediane_globale"] = metrics(y_va, np.full(len(val), y_tr.median()))
    by_use = train.groupby("CODE_UTILISATION").NOMBRE_LOGEMENT.median()
    results["reference_mediane_par_usage"] = metrics(y_va, val.CODE_UTILISATION.map(by_use).fillna(y_tr.median()))
    model = make_door_model().fit(train[NUM + CAT], y_tr)
    results["modele_gradient_boosting"] = metrics(y_va, model.predict(val[NUM + CAT]))
    print("Validation :")
    for k, v in results.items():
        print(f"  {k:30s} {v}")

    # Test : une seule fois, modèle figé
    p_te = model.predict(test[NUM + CAT])
    test_report = metrics(y_te, p_te)
    # Erreur à l'échelle d'un « territoire » d'environ 30 unités : les erreurs aléatoires se compensent, un biais s'additionne
    rng = np.random.default_rng(0)
    errs = []
    for _ in range(200):
        idx = rng.choice(len(test), min(30, len(test)), replace=False)
        errs.append(abs(p_te[idx].sum() - y_te.iloc[idx].sum()) / y_te.iloc[idx].sum())
    test_report["erreur_relative_sur_30_unites_mediane"] = round(float(np.median(errs)), 3)
    print("Test (rapporté une seule fois) :", test_report)
    from equiterritoire.estimation import is_residential
    residential_missing = int(is_residential(missing.CODE_UTILISATION).sum())
    print(f"Unités sans logement déclaré : {len(missing)}, dont résidentielles (estimables) : {residential_missing}")
    print("Pour les inclure dans le découpage : python -m equiterritoire.prepare --estimer-portes")
    config.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    (config.ARTIFACTS / "plan_b_regression.json").write_text(json.dumps(
        {"validation": results, "test": test_report, "unites_sans_logement": int(len(missing)),
         "unites_residentielles_estimables": residential_missing,
         "attention": "Estimation : à signaler comme telle si utilisée ; ne jamais présenter une valeur estimée comme observée."},
        indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
