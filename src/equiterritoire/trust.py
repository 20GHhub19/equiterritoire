"""IA digne de confiance (cours 11) : versions, traces, fiche du modèle, protection des données.

- Reproductibilité / transparence : chaque découpage et chaque fiche sont tracés avec les versions utilisées.
- Responsabilité : la trace enregistre qui a validé la proposition.
- Confidentialité : seules des colonnes sans information sur les personnes sont autorisées.
"""
import json
import math
import platform
from datetime import datetime, timezone
from pathlib import Path

from equiterritoire import config

VERSIONS = {
    "algorithme": "kmeans-equilibre-v2",   # v2 (25 nov.) : correction du rééquilibrage (.copy())
    "consigne_demande": "demande-v3",   # v2 : adresse de départ ; v3 : zone (arrondissement)
    "consigne_fiche": "fiche-V2",
}
TRACES = config.ARTIFACTS / "traces.jsonl"
META = config.DATA_PROCESSED / "batiments_meta.json"
MODEL_CARD = config.ARTIFACTS / "fiche_modele.json"

# Confidentialité : liste blanche des colonnes conservées après la préparation.
# Aucune colonne sur les occupants (nom, visite, langue, statut) n'est autorisée.
ALLOWED_COLUMNS = {"NOM_RUE", "CIVIQUE_DEBUT", "portes", "portes_estimees", "etages", "x", "y", "lon", "lat"}


def check_no_personal_data(columns) -> list[str]:
    """Renvoie les colonnes non autorisées (liste vide = conforme)."""
    return sorted(set(columns) - ALLOWED_COLUMNS)


def data_version() -> dict:
    if META.exists():
        meta = json.loads(META.read_text(encoding="utf-8"))
        return {"source": meta.get("source"), "fichier_brut_date": meta.get("fichier_brut_date"), "zone": meta.get("zone")}
    return {"source": "inconnue", "fichier_brut_date": None, "zone": config.ZONE_NOM}


def write_trace(event: str, **details) -> dict:
    """Ajoute une ligne à artifacts/traces.jsonl : quoi, quand, avec quelles versions, et le détail."""
    record = {"horodatage": datetime.now(timezone.utc).isoformat(timespec="seconds"), "evenement": event,
              "versions": VERSIONS, "donnees": data_version(), **details}
    TRACES.parent.mkdir(parents=True, exist_ok=True)
    with TRACES.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    return record


def _sans_nan(obj):
    """JSON strict : NaN n'est pas du JSON valide, on écrit null (valeur sans objet)."""
    if isinstance(obj, float) and math.isnan(obj):
        return None
    if isinstance(obj, dict):
        return {k: _sans_nan(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sans_nan(v) for v in obj]
    return obj


def save_model_card(card: dict) -> None:
    MODEL_CARD.parent.mkdir(parents=True, exist_ok=True)
    MODEL_CARD.write_text(json.dumps(_sans_nan(card), indent=2, ensure_ascii=False, default=str, allow_nan=False),
                          encoding="utf-8")


def write_model_card(n_addresses: int, total_doors: int, target: int, comparison: list[dict],
                     sensitivity: list[dict] | None = None) -> dict:
    """Fiche du modèle (Mitchell et al., 2019), adaptée au découpage de territoires."""
    card = {
        "nom": "Equiterritoire – découpage de territoires équilibrés",
        "versions": VERSIONS,
        "donnees": {**data_version(), "adresses": n_addresses, "portes": total_doors,
                    "contenu": "bâtiments, adresses et nombre de logements publiés par la Ville ; aucune donnée sur les personnes"},
        "usage_prevu": "Proposer un découpage d'un quartier en territoires de taille comparable, à valider par le responsable des territoires.",
        "usages_exclus": ["attribution automatique sans validation humaine", "toute donnée de visite ou sur les occupants",
                          "décision concernant une personne"],
        "methode": "K-means sur coordonnées en mètres (EPSG:32188), pondéré par le nombre de portes, puis rééquilibrage (±25 %) ; référence : grille de carrés",
        "taille_cible": target,
        "evaluation": comparison,
        "sensibilite": sensitivity or [],
        "limites": ["distances à vol d'oiseau, pas de distance à pied réelle", "grandes artères et voies ferrées non traitées comme frontières",
                    "unités sans logement déclaré exclues (option --complet : portes estimées, +0,6 %)",
                    "zone rectangulaire approximative (option --zone : limites officielles d'un arrondissement)",
                    "plusieurs découpages possibles (stabilité moyenne) : la décision finale reste humaine"],
        "environnement": {"python": platform.python_version()},
    }
    save_model_card(card)
    return card
