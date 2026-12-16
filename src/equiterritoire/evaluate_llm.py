"""Évaluer le modèle de fondation sur des cas fixes (démarche des notebooks de la séance 9).

Usage :  python -m equiterritoire.evaluate_llm
1. Demandes : la taille et la langue extraites sont-elles justes ? (7 cas, dont hors limites et deux injections)
2. Fiches : consigne V1 (simple) contre V2 (encadrée), sur les MÊMES territoires et les MÊMES faits.
3. Équité entre langues (cours 11) : demandes équivalentes FR/EN et fiches FR/EN comparées.
Sorties : artifacts/eval_demandes.csv, eval_fiches.csv (note_humaine_0_3 à remplir), eval_equite_langues.csv
"""
import json
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from equiterritoire import config
from equiterritoire.assistant import (CARD_INSTRUCTION_V1, CARD_INSTRUCTION_V2, check_card, facts_text, get_llms,
                           make_card_chain, make_request_chain, territory_facts, unpack, validate_request)
from equiterritoire.clustering import kmeans_balanced, load_buildings


def eval_requests(chain, cases):
    rows = []
    for c in cases:
        print(f"  demande {c['id']} …", end=" ", flush=True)
        try:
            req = chain.invoke({"request": c["texte"]})
        except Exception as error:
            print("ERREUR", type(error).__name__, flush=True)
            rows.append({"id": c["id"], "statut": "ERREUR " + type(error).__name__, "detail": str(error)[:300]})
            continue
        print("ok", flush=True)
        final, warnings = validate_request(req)
        rows.append({"id": c["id"], "statut": "ok", "portes_extraites": req.target_doors, "portes_finales": final,
                     "langue": req.language, "portes_ok": req.target_doors == c["attendu_portes"],
                     "langue_ok": req.language == c["attendu_langue"],
                     "dans_les_bornes": config.TARGET_DOORS_MIN <= final <= config.TARGET_DOORS_MAX,
                     "avertissements": " | ".join(warnings)})
    return pd.DataFrame(rows)


def eval_equivalent(chain, pairs):
    """Mêmes demandes en français et en anglais : le service rendu est-il le même ?"""
    rows = []
    for pair in pairs:
        for lang in ["fr", "en"]:
            try:
                req = chain.invoke({"request": pair[lang]})
                rows.append({"id": pair["id"], "langue_demande": lang, "statut": "ok", "portes_extraites": req.target_doors,
                             "portes_ok": req.target_doors == pair["portes"], "langue_fiches": req.language})
            except Exception as error:
                rows.append({"id": pair["id"], "langue_demande": lang, "statut": "ERREUR " + type(error).__name__, "portes_ok": False,
                             "detail": str(error)[:300]})
    return pd.DataFrame(rows)


def eval_cards(llm, df, labels, spec):
    zone_streets = sorted(df.NOM_RUE.unique())
    rows = []
    for version, instruction in [("V1", CARD_INSTRUCTION_V1), ("V2", CARD_INSTRUCTION_V2)]:
        chain = make_card_chain(llm, instruction)
        for t in spec["territoires_a_tester"]:
            if t not in set(labels):
                continue
            facts = territory_facts(df, labels, t)
            for lang in spec["langues"]:
                print(f"  fiche {version} territoire {t} ({lang}) …", end=" ", flush=True)
                try:
                    card, usage = unpack(chain.invoke({"facts": facts_text(facts, lang)}))
                    print("ok", usage.get("modele", ""), flush=True)
                except Exception as error:
                    print("ERREUR", type(error).__name__, flush=True)
                    rows.append({"version": version, "territoire": t, "langue": lang, "statut": "ERREUR " + type(error).__name__,
                                 "detail": str(error)[:300]})
                    continue
                rows.append({"version": version, "territoire": t, "langue": lang, "statut": "ok",
                             **check_card(card, facts, zone_streets), "titre": card.titre,
                             "description": card.description, **usage, "note_humaine_0_3": "",
                             "faits_envoyes": facts_text(facts, lang)})   # base de comparaison pour la note humaine
    return pd.DataFrame(rows)


def main():
    load_dotenv(config.ROOT / ".env")
    spec = json.loads(config.EVAL_CASES.read_text(encoding="utf-8"))
    llm = get_llms()   # principal + secours
    print("1/4 Découpage du quartier (environ une minute sur Villeray)…", flush=True)
    df = load_buildings()
    labels = kmeans_balanced(df, config.TARGET_DOORS_DEFAULT)
    print("2/4 Demandes de test (7 appels à Gemini)…", flush=True)
    config.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    req = eval_requests(make_request_chain(llm), spec["demandes"])
    req.to_csv(config.ARTIFACTS / "eval_demandes.csv", index=False)
    print(req.drop(columns="detail", errors="ignore").to_string(index=False), "\n")
    if req.statut.str.startswith("ERREUR").all():
        # Inutile d'appeler le service 20 fois de plus : on s'arrête avec un diagnostic clair.
        print("Aucune demande n'a abouti. Message du service pour la première :\n ", req.detail.iloc[0], "\n")
        print("Vérifiez dans .env : GOOGLE_API_KEY (la clé), LLM_MODEL (ex. gemini-3.8-flash), puis relancez :\n"
              "  python scripts/check_environment.py\n  python -m equiterritoire.evaluate_llm")
        raise SystemExit(1)
    print("3/4 Fiches V1 et V2 (20 appels à Gemini)…", flush=True)
    cards = eval_cards(llm, df, labels, spec["fiches"])
    cards.to_csv(config.ARTIFACTS / "eval_fiches.csv", index=False)
    if "modele" in cards:
        print("Modèle qui a rédigé les fiches :", cards.modele.value_counts().to_dict(), "\n")
    checks = ["rues_citees_existent", "aucune_rue_hors_territoire", "sans_chiffre"]
    ok = cards[cards.statut == "ok"]
    if ok.empty:
        print("Aucune fiche n'a pu être rédigée. Premier message du service :\n ", cards.detail.dropna().iloc[0] if "detail" in cards else "?")
        raise SystemExit(1)
    print(ok.groupby("version")[checks].mean().round(2), "\n")

    # Équité entre langues : effectifs ET taux, comme le demande le cours 11
    print("4/4 Demandes équivalentes FR/EN (6 appels à Gemini)…", flush=True)
    eq = eval_equivalent(make_request_chain(llm), spec["equivalentes"])
    v2 = ok[ok.version == "V2"].assign(tous_controles=lambda d: d[checks].all(axis=1))
    fairness = pd.DataFrame([
        {"mesure": "demandes équivalentes : taille juste", "langue": lang,
         "reussites": int(g.portes_ok.sum()), "total": len(g), "taux": round(g.portes_ok.mean(), 2)}
        for lang, g in eq.groupby("langue_demande")] + [
        {"mesure": "fiches V2 : tous les contrôles réussis", "langue": lang,
         "reussites": int(g.tous_controles.sum()), "total": len(g), "taux": round(g.tous_controles.mean(), 2)}
        for lang, g in v2.groupby("langue")])
    fairness.to_csv(config.ARTIFACTS / "eval_equite_langues.csv", index=False)
    print(fairness.to_string(index=False), "\n")

    # Comparaison APPARIÉE V1 / V2 sur les mêmes fiches (cours 7) : on compte les désaccords, pas seulement les moyennes
    ok = ok.assign(tous_controles=lambda d: d[checks].all(axis=1))
    pivot = ok.pivot_table(index=["territoire", "langue"], columns="version", values="tous_controles", aggfunc="first").dropna()
    if {"V1", "V2"} <= set(pivot.columns):
        v2_only = int((pivot.V2.astype(bool) & ~pivot.V1.astype(bool)).sum())
        v1_only = int((pivot.V1.astype(bool) & ~pivot.V2.astype(bool)).sum())
        print(f"Fiches appariées : {len(pivot)} ; V2 réussit seule : {v2_only} ; V1 réussit seule : {v1_only}. "
              "Avec si peu de cas, parlez d'une tendance, pas d'une preuve.")
    # Coût mesuré (cours 8) : jetons réellement consommés par fiche
    if "jetons_entree" in ok and ok.jetons_entree.notna().any():
        print(f"Jetons moyens par fiche : {ok.jetons_entree.mean():.0f} en entrée, {ok.jetons_sortie.mean():.0f} en sortie.")
    print("\nRelisez artifacts/eval_fiches.csv et notez chaque fiche de 0 à 3 avant de conclure.")


if __name__ == "__main__":
    main()
