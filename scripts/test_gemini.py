"""Test rapide de la connexion à Gemini : UN seul appel, avec délai maximal. Usage : python scripts/test_gemini.py
Tester un autre modèle sans modifier .env : LLM_MODEL=gemini-3.1-flash-lite python scripts/test_gemini.py
À lancer avant evaluate_llm ou l'application, pour savoir en 1 minute si la clé, le modèle et le réseau fonctionnent."""
import os
import time

from dotenv import load_dotenv

from equiterritoire import config

load_dotenv(config.ROOT / ".env")
os.environ.setdefault("LLM_TIMEOUT", "30")
os.environ.setdefault("LLM_MAX_RETRIES", "0")
from equiterritoire.assistant import get_llm  # noqa: E402

print(f"Clé : {'présente' if os.getenv('GOOGLE_API_KEY') else 'ABSENTE'} ; modèle : {os.getenv('LLM_MODEL', 'gemini-3.5-flash-lite')}")
print(f"Appel en cours ({float(os.environ['LLM_TIMEOUT']):.0f} secondes au maximum)…", flush=True)
start = time.time()
try:
    answer = get_llm().invoke("Réponds seulement par le mot OK.")
    print(f"Réponse en {time.time() - start:.1f} s : {answer.content!r}")
    print("Jetons :", getattr(answer, "usage_metadata", None))
    print("La connexion fonctionne : vous pouvez lancer python -m equiterritoire.evaluate_llm")
except Exception as error:
    print(f"ÉCHEC après {time.time() - start:.1f} s : {type(error).__name__}")
    print(str(error)[:800])
