"""Affiche les FAITS que Gemini a reçus pour chaque territoire évalué : la base de comparaison du critère C1 (fidèle).
Usage : python scripts/faits_evaluation.py      (écrit aussi artifacts/faits_evaluation.csv)
Le découpage est refait avec la même graine que evaluate_llm : ce sont exactement les mêmes territoires."""
import json

import pandas as pd

from equiterritoire import config
from equiterritoire.assistant import facts_text, territory_facts
from equiterritoire.clustering import kmeans_balanced, load_buildings

spec = json.loads(config.EVAL_CASES.read_text(encoding="utf-8"))["fiches"]
print("Découpage (même graine que l'évaluation, environ une minute)…", flush=True)
df = load_buildings()
labels = kmeans_balanced(df, config.TARGET_DOORS_DEFAULT)
rows = []
for t in spec["territoires_a_tester"]:
    if t not in set(labels):
        continue
    f = territory_facts(df, labels, t)
    sent = facts_text(f, "fr").split("\n", 1)[1]          # sans la ligne de langue (elle dépend de la fiche)
    detail = " ; ".join(f"{r['rue']} (n° {r['de']} à {r['a']}, {r['portes']} portes)" for r in f["rues"])
    print(f"\n=== Territoire {t} : {f['portes']} portes, {f['adresses']} adresses ===")
    print("Ce que Gemini a reçu (+ la langue demandée) :")
    print("  " + sent.replace("\n", "\n  "))
    print("Pour information (non envoyé à Gemini, affiché par l'application) :")
    print(f"  départ exact : {f['depart']} ; {detail}")
    rows.append({"territoire": t, "faits_envoyes_a_gemini": sent, "detail_non_envoye": f"départ : {f['depart']} ; {detail}"})
pd.DataFrame(rows).to_csv(config.ARTIFACTS / "faits_evaluation.csv", index=False)
print("\nSauvegardé : artifacts/faits_evaluation.csv")
