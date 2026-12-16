"""Repérer une position dans le quartier : une adresse tapée (ou extraite de la demande par le modèle de fondation),
ou la position GPS du téléphone. Tout se fait avec les données de la Ville déjà chargées : aucun service externe.

Vie privée (Loi 25) : la position d'une personne est une donnée personnelle. Ces fonctions ne l'écrivent nulle part ;
l'application ne la garde que pendant la session et ne la met ni dans les traces ni dans les exports.
"""
import difflib
import math
import re
import unicodedata

import numpy as np
import pandas as pd

from equiterritoire.assistant import _core, street_label

MAX_GPS_DISTANCE_M = 250      # au-delà, la position est considérée hors de la zone découpée


def _norm(text: str) -> str:
    s = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def _street_cores(df: pd.DataFrame) -> dict[str, str]:
    """Forme simplifiée -> nom officiel : 'saint denis' -> 'Rue Saint-Denis'. En cas de doublon (Est/Ouest), le premier."""
    cores = {}
    for name in sorted(df.NOM_RUE.unique()):
        cores.setdefault(_core(name), name)
        cores.setdefault(_norm(street_label(name)), name)
    return cores


def find_address(df: pd.DataFrame, text: str) -> dict:
    """'7400 rue St-Denis' -> l'adresse du quartier la plus proche de ce texte.
    Renvoie {'trouve': True, 'index', 'adresse', 'exacte', 'message'} ou {'trouve': False, 'message', 'suggestions'}."""
    if not text or not text.strip():
        return {"trouve": False, "message": "Aucune adresse.", "suggestions": []}
    match = re.search(r"\d+", text)
    if not match:
        return {"trouve": False, "message": "Indiquez un numéro et une rue, par exemple « 7400 rue Saint-Denis ».",
                "suggestions": []}
    number = int(match.group())
    street_text = _norm(re.sub(r"\d+", " ", text))
    street_text = re.sub(r"\b(st|ste)\b", lambda m: "saint" if m.group() == "st" else "sainte", street_text)
    cores = _street_cores(df)
    candidates = [street_text, _core(street_text)]
    found = next((cores[c] for c in candidates if c in cores), None)
    if found is None:
        close = difflib.get_close_matches(_core(street_text), list(cores), n=3, cutoff=0.75)
        if len(close) == 1 or (close and difflib.SequenceMatcher(None, _core(street_text), close[0]).ratio() >= 0.85):
            found = cores[close[0]]
        else:
            return {"trouve": False, "message": f"Rue introuvable dans la zone : « {text.strip()} ».",
                    "suggestions": [street_label(cores[c]) for c in close]}
    same_street = df[df.NOM_RUE == found]
    if street_label(found) != found:   # même rue écrite avec un suffixe différent dans la source
        same_street = df[df.NOM_RUE.map(street_label) == street_label(found)]
    gaps = (same_street.CIVIQUE_DEBUT - number).abs()
    idx = int(gaps.idxmin())
    row = df.loc[idx]
    exact = int(row.CIVIQUE_DEBUT) == number
    label = f"{int(row.CIVIQUE_DEBUT)} {street_label(row.NOM_RUE)}"
    message = "Adresse trouvée." if exact else f"Le {number} n'est pas une adresse résidentielle de la zone : adresse la plus proche, {label}."
    return {"trouve": True, "index": idx, "adresse": label, "exacte": exact, "message": message}


def nearest_address(df: pd.DataFrame, lat: float, lon: float) -> dict:
    """Position GPS -> adresse résidentielle la plus proche (distance en mètres, approximation locale suffisante)."""
    k = 111_320.0
    dx = (df.lon.to_numpy() - lon) * k * math.cos(math.radians(lat))
    dy = (df.lat.to_numpy() - lat) * k
    dist = np.hypot(dx, dy)
    i = int(np.argmin(dist))
    idx = df.index[i]
    row = df.loc[idx]
    label = f"{int(row.CIVIQUE_DEBUT)} {street_label(row.NOM_RUE)}"
    if dist[i] > MAX_GPS_DISTANCE_M:
        return {"trouve": False, "distance_m": float(dist[i]),
                "message": f"Votre position est à environ {dist[i]:.0f} m de la zone découpée : elle semble hors du quartier."}
    return {"trouve": True, "index": idx, "adresse": label, "distance_m": float(dist[i]),
            "message": f"Adresse résidentielle la plus proche de votre position : {label} (à environ {dist[i]:.0f} m)."}


def start_from(facts: dict, df: pd.DataFrame, idx) -> dict:
    """Faits du territoire avec le départ placé à l'adresse choisie (si elle est dans le territoire)."""
    row = df.loc[idx]
    street = street_label(row.NOM_RUE)
    return {**facts, "depart": f"{int(row.CIVIQUE_DEBUT)} {street}", "depart_rue": street}
