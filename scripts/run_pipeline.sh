#!/usr/bin/env bash
# Enchaîne tout le projet sur les vraies données. Usage : bash scripts/run_pipeline.sh
set -e
python scripts/check_environment.py
python -m equiterritoire.prepare
python -m equiterritoire.clustering --target 80 --sensitivity --uncertainty
python scripts/test_gemini.py           # 1 appel de test (30 s max)
python -m equiterritoire.evaluate_llm      # nécessite GOOGLE_API_KEY dans .env
pytest
echo "Terminé. Résultats dans artifacts/. Lancer l'application : streamlit run app.py"
