"""Prédiction des portes manquantes (phase 1) : le modèle supervisé évalué dans plan_b_regression.py est utilisé
pour estimer le nombre de logements des unités RÉSIDENTIELLES dont NOMBRE_LOGEMENT est absent.

Règles :
  - seulement les unités dont le code d'utilisation (CUBF) est résidentiel (1000 à 1999) : on n'invente jamais
    de logements dans un commerce, un stationnement ou un parc ;
  - le modèle est réentraîné sur TOUTES les unités dont le nombre de logements est connu (l'évaluation, elle,
    a été faite sur un ensemble de test jamais vu : MAE 0,75 logement) ;
  - chaque valeur estimée est arrondie (au moins 1) et reste marquée « estimée » jusqu'aux exports.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

NUM = ["ETAGE_HORS_SOL", "SUPERFICIE_BATIMENT", "ANNEE_CONSTRUCTION"]
CAT = ["CODE_UTILISATION"]


def make_door_model() -> Pipeline:
    """Le modèle évalué dans plan_b_regression.py (cours 4) et utilisé ici : même définition aux deux endroits."""
    return Pipeline([
        ("prep", ColumnTransformer([("num", SimpleImputer(strategy="median"), NUM),
                                    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT)])),
        ("model", HistGradientBoostingRegressor(loss="absolute_error", max_depth=4, random_state=0)),
    ])


def is_residential(code) -> pd.Series:
    """Codes CUBF 1000–1999 = résidentiel (logement)."""
    c = pd.to_numeric(pd.Series(code), errors="coerce")
    return ((c >= 1000) & (c < 2000)).fillna(False).to_numpy()


def estimate_missing_doors(units: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """units : une ligne par unité (colonnes NUM + CAT + NOMBRE_LOGEMENT). Renvoie les unités avec
    NOMBRE_LOGEMENT complété pour les résidentielles manquantes, et une colonne LOGEMENT_ESTIME (0 si observé)."""
    df = units.copy()
    for c in NUM + ["NOMBRE_LOGEMENT"]:
        df[c] = pd.to_numeric(df.get(c), errors="coerce")
    df["CODE_UTILISATION"] = df["CODE_UTILISATION"].astype(str)
    known = df.NOMBRE_LOGEMENT >= 1
    target = df.NOMBRE_LOGEMENT.isna() & is_residential(df.CODE_UTILISATION)
    df["LOGEMENT_ESTIME"] = 0
    report = {"unites_sans_logement": int(df.NOMBRE_LOGEMENT.isna().sum()),
              "dont_residentielles_estimees": int(target.sum()), "unites_connues_pour_entrainer": int(known.sum())}
    if target.any() and known.sum() >= 20:
        model = make_door_model().fit(df.loc[known, NUM + CAT], df.loc[known, "NOMBRE_LOGEMENT"])
        pred = np.maximum(1, np.rint(model.predict(df.loc[target, NUM + CAT]))).astype(int)
        df.loc[target, "NOMBRE_LOGEMENT"] = pred
        df.loc[target, "LOGEMENT_ESTIME"] = pred
        report["portes_estimees_total"] = int(pred.sum())
    else:
        report["portes_estimees_total"] = 0
    return df, report
