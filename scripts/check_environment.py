"""Vérifie l'environnement avant de travailler. Usage : python scripts/check_environment.py"""
import importlib
import os
import sys

from equiterritoire import config

ok = True
print(f"Python {sys.version.split()[0]}")
for mod in ["pandas", "geopandas", "sklearn", "pydantic", "langchain_core", "langchain_google_genai", "streamlit", "folium"]:
    try:
        m = importlib.import_module(mod)
        print(f"  [ok] {mod} {getattr(m, '__version__', '')}")
    except ImportError as e:
        ok = False
        print(f"  [MANQUANT] {mod} : {e}")

print(f"\nRacine du projet : {config.ROOT}")
for label, path in [("Données brutes", config.RAW_GEOJSON), ("Données préparées", config.PROCESSED.with_suffix('.csv')),
                    ("Cas de test LLM", config.EVAL_CASES)]:
    print(f"  [{'ok' if path.exists() else '--'}] {label} : {path.relative_to(config.ROOT)}")

try:
    from dotenv import load_dotenv
    load_dotenv(config.ROOT / ".env")
except ImportError:
    pass
print(f"\nClé Gemini (GOOGLE_API_KEY) : {'présente' if os.getenv('GOOGLE_API_KEY') else 'absente (copier .env.example vers .env)'}")
model = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
print(f"Modèle (LLM_MODEL) : {model}" + ("  ← modèle 2.5 : fermé aux nouveaux utilisateurs, préférez gemini-3.5-flash-lite" if model.startswith("gemini-2") else ""))
print(f"Secours (LLM_FALLBACK_MODELS) : {os.getenv('LLM_FALLBACK_MODELS', 'gemini-3.1-flash-lite')}")
print("Tester la connexion : python scripts/test_gemini.py")
sys.exit(0 if ok else 1)
