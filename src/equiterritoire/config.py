"""Paramètres du projet. Ajustez la zone d'étude en regardant la carte (les limites ci-dessous sont approximatives)."""
from pathlib import Path

# Racine du projet : les chemins fonctionnent quel que soit le dossier d'où l'on lance (terminal, notebook, Streamlit).
ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"          # résultats produits (tableaux, fiche du modèle, traces)
CONFIGS = ROOT / "configs"
EVAL_CASES = CONFIGS / "eval_cases.json"

RAW_GEOJSON = DATA_RAW / "uniteevaluationfonciere.geojson"   # fichier téléchargé et décompressé
PROCESSED = DATA_PROCESSED / "batiments.parquet"
CRS_METRES = "EPSG:32188"   # NAD83 / MTM zone 8 : système métrique utilisé à Montréal

# Zone de démonstration : quartier Villeray (rectangle approximatif, en longitude/latitude)
ZONE_NOM = "Villeray (approx.)"
ZONE_BBOX = (-73.6400, 45.5360, -73.6060, 45.5560)   # (ouest, sud, est, nord)

TARGET_DOORS_DEFAULT = 80          # portes visées par territoire
TARGET_DOORS_MIN, TARGET_DOORS_MAX = 20, 300
