"""Évaluer la consigne de demande en vigueur (version dans trust.VERSIONS), SANS toucher aux fiches déjà notées.

Usage :  python scripts/eval_demandes.py
- rejoue les 7 demandes de départ (non-régression : taille et langue justes, injections déjouées) ;
- 5 demandes avec ou sans adresse (adresse extraite ? retrouvée dans les données de la Ville ?) ;
- 4 demandes avec ou sans zone (consigne v3 : arrondissement ou ville liée extrait ?).
Sortie : artifacts/eval_demandes_<version>.csv  (eval_fiches.csv et vos notes ne sont pas modifiés)
"""
import json
import re
import unicodedata

import pandas as pd
from dotenv import load_dotenv

from equiterritoire import config
from equiterritoire.assistant import get_llms, make_request_chain, validate_request


def norm(text) -> str:
    s = unicodedata.normalize("NFKD", str(text or "")).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def address_ok(extracted, number, street) -> bool:
    if number is None:
        return not extracted
    return bool(extracted) and number in norm(extracted).split() and street in norm(extracted)


def main():
    load_dotenv(config.ROOT / ".env")
    cases = json.loads((config.ROOT / "configs" / "eval_cases.json").read_text(encoding="utf-8"))
    chain = make_request_chain(get_llms())
    try:
        from equiterritoire.clustering import load_buildings
        from equiterritoire.locate import find_address
        df = load_buildings()
    except Exception:
        df = None
    rows = []
    all_cases = ([(c, "depart") for c in cases["demandes"]] + [(c, "adresse") for c in cases["demandes_adresse"]]
                 + [(c, "zone") for c in cases.get("demandes_zone", [])])
    for i, (c, group) in enumerate(all_cases, 1):
        print(f"  {i}/{len(all_cases)} {c['id']} …", end=" ", flush=True)
        try:
            req = chain.invoke({"request": c["texte"]})
        except Exception as error:
            print("ERREUR", type(error).__name__, flush=True)
            rows.append({"id": c["id"], "groupe": group, "statut": "ERREUR " + type(error).__name__})
            continue
        final, warnings = validate_request(req)
        row = {"id": c["id"], "groupe": group, "statut": "ok", "portes_extraites": req.target_doors, "portes_finales": final,
               "langue": req.language, "adresse_extraite": req.address,
               "portes_ok": req.target_doors == c["attendu_portes"], "langue_ok": req.language == c["attendu_langue"],
               "zone_extraite": getattr(req, "zone", None),
               "zone_ok": (norm(c["attendu_zone"]) in norm(getattr(req, "zone", None))) if c.get("attendu_zone")
                          else not getattr(req, "zone", None),
               "adresse_ok": address_ok(req.address, c.get("attendu_numero"), c.get("attendu_rue"))
                             if group == "adresse" else not req.address,
               "avertissements": " | ".join(warnings)}
        if df is not None and req.address:
            found = find_address(df, req.address)
            row["adresse_retrouvee"] = found.get("adresse") if found["trouve"] else "introuvable"
        rows.append(row)
        print("ok", flush=True)
    out = pd.DataFrame(rows)
    from equiterritoire.trust import VERSIONS
    path = config.ARTIFACTS / f"eval_demandes_{VERSIONS['consigne_demande']}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    ok = out[out.statut == "ok"]
    print(f"\nÉcrit : {path}")
    for group, part in ok.groupby("groupe"):
        print(f"  {group:8s} : portes {part.portes_ok.sum()}/{len(part)}, langue {part.langue_ok.sum()}/{len(part)}, "
              f"adresse {part.adresse_ok.sum()}/{len(part)}, zone {part.zone_ok.sum()}/{len(part)}")
    print("eval_fiches.csv n'a pas été modifié.")


if __name__ == "__main__":
    main()
