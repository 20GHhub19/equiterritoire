"""Étape 3 – Le modèle ML : découper la zone en territoires équilibrés (regroupement, séance 6).

Usage :  python -m equiterritoire.clustering --target 80
Compare trois découpages sur les MÊMES bâtiments :
  1. reference_grille   : carrés réguliers (référence naïve)
  2. kmeans_pondere     : K-means sur les coordonnées, pondéré par le nombre de portes
  3. kmeans_equilibre   : K-means pondéré + rééquilibrage des bâtiments en bordure
Mesures : équilibre des portes, compacité (distance à pied approximative), stabilité.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from equiterritoire import config


def load_buildings(path=config.PROCESSED.with_suffix(".csv")) -> pd.DataFrame:
    return pd.read_csv(path)


def n_territories(total_doors: int, target: int) -> int:
    return max(1, math.ceil(total_doors / target))


# ---------- 1. Référence naïve : une grille de carrés ----------
def grid_baseline(df: pd.DataFrame, target: int) -> np.ndarray:
    k = n_territories(df.portes.sum(), target)
    width, height = df.x.max() - df.x.min(), df.y.max() - df.y.min()
    side = math.sqrt(max(width * height, 1.0) / k)               # carrés de même surface, k carrés environ

    def cells(s):
        col = ((df.x - df.x.min()) // s).astype(int)
        row = ((df.y - df.y.min()) // s).astype(int)
        return np.unique(row * 100_000 + col, return_inverse=True)[1]

    labels = cells(side)
    # Zone non rectangulaire (arrondissement officiel) : le rectangle englobant contient beaucoup
    # de vide, les carrés sont trop grands et trop peu sont occupés. On réduit alors le côté
    # jusqu'à obtenir environ k carrés occupés, pour une référence juste. Villeray (rectangle,
    # environ 86 % de carrés occupés) n'est pas concerné : ses résultats restent identiques.
    if labels.max() + 1 < 0.75 * k:
        lo, hi = side / 20, side
        for _ in range(40):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if cells(mid).max() + 1 > k else (lo, mid)
        labels = cells(hi)
    return labels


# ---------- 2. K-means pondéré par les portes ----------
def kmeans_weighted(df: pd.DataFrame, target: int, seed: int = 0) -> np.ndarray:
    k = n_territories(df.portes.sum(), target)
    model = KMeans(n_clusters=k, n_init=10, random_state=seed)
    return model.fit_predict(df[["x", "y"]].to_numpy(), sample_weight=df.portes.to_numpy())


# ---------- 3. Rééquilibrage : déplacer des bâtiments de bordure vers un voisin moins chargé ----------
def rebalance(df: pd.DataFrame, labels: np.ndarray, target: int, tol: float = 0.25, n_iter: int = 30) -> np.ndarray:
    labels = labels.copy()
    xy, doors = df[["x", "y"]].to_numpy(), df.portes.to_numpy()
    upper = target * (1 + tol)
    for _ in range(n_iter):
        ids = np.unique(labels)
        centers = np.array([np.average(xy[labels == c], axis=0, weights=doors[labels == c]) for c in ids])
        load = {c: doors[labels == c].sum() for c in ids}
        moved = False
        for c in sorted(ids, key=lambda c: -load[c]):
            if load[c] <= upper:
                continue
            members = np.where(labels == c)[0]
            dist = np.linalg.norm(xy[members, None, :] - centers[None, :, :], axis=2)   # distance à chaque centre
            # .copy() indispensable : sans elle, « own » est une vue sur « dist » et deviendrait infinie à la ligne
            # suivante (corrigé le 25 novembre ; la règle « bordure d'abord » et la limite de distance étaient inactives)
            own = dist[:, list(ids).index(c)].copy()
            dist[:, list(ids).index(c)] = np.inf
            nearest = dist.argmin(axis=1)
            order = np.argsort(dist[np.arange(len(members)), nearest] - own)          # bordure d'abord
            for i in order:
                dest = ids[nearest[i]]
                if load[c] <= upper or load[dest] + doors[members[i]] > upper:
                    continue
                # on ne déplace que vers un voisin proche (moins de 1,5 fois la distance au propre centre)
                if dist[i, nearest[i]] > 1.5 * own[i] + 50:
                    continue
                labels[members[i]] = dest
                load[c] -= doors[members[i]]
                load[dest] += doors[members[i]]
                moved = True
        if not moved:
            break
    return labels


def kmeans_balanced(df, target, seed=0):
    return rebalance(df, kmeans_weighted(df, target, seed), target)


# ---------- Évaluation ----------
def evaluate(df: pd.DataFrame, labels: np.ndarray, target: int) -> dict:
    g = df.assign(t=labels).groupby("t")
    doors = g.portes.sum()
    radii = []
    for _, part in g:
        cx, cy = np.average(part.x, weights=part.portes), np.average(part.y, weights=part.portes)
        radii.append(np.percentile(np.hypot(part.x - cx, part.y - cy), 90))
    return {
        "territoires": int(len(doors)),
        "portes_moyenne": round(float(doors.mean()), 1),
        "portes_min": int(doors.min()), "portes_max": int(doors.max()),
        "coef_variation": round(float(doors.std(ddof=0) / doors.mean()), 3),        # 0 = parfaitement équilibré
        "part_a_25pct_de_la_cible": round(float(((doors - target).abs() <= 0.25 * target).mean()), 3),
        "rayon90_moyen_m": round(float(np.mean(radii)), 0),                          # compacité : plus petit = mieux
    }


def stability(df: pd.DataFrame, target: int, method, seeds=(0, 1, 2, 3, 4), sample=0.8) -> dict:
    """Accord entre découpages (indice de Rand ajusté, 1 = identiques) : autres graines, et sous-échantillon de 80 %."""
    base = method(df, target, seeds[0])
    seed_ari = [adjusted_rand_score(base, method(df, target, s)) for s in seeds[1:]]
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(len(df), int(sample * len(df)), replace=False))
    sub = df.iloc[idx].reset_index(drop=True)
    sub_ari = adjusted_rand_score(base[idx], method(sub, target * sample, seeds[0]))
    return {"ari_graines_moyen": round(float(np.mean(seed_ari)), 3), "ari_sous_echantillon": round(float(sub_ari), 3)}


METHODS = {"reference_grille": lambda df, t, seed=0: grid_baseline(df, t),
           "kmeans_pondere": kmeans_weighted,
           "kmeans_equilibre": kmeans_balanced}


def compare(df: pd.DataFrame, target: int) -> pd.DataFrame:
    rows = []
    for name, method in METHODS.items():
        row = {"methode": name, **evaluate(df, method(df, target), target)}
        if name != "reference_grille":
            row.update(stability(df, target, method))
        rows.append(row)
    return pd.DataFrame(rows)


def uncertainty(df: pd.DataFrame, target: int, n_seeds: int = 10, n_resamples: int = 30, sample: float = 0.8) -> pd.DataFrame:
    """Cours 7 : une mesure est bruitée. On rapporte une moyenne ET un intervalle.
    1) Variabilité due au hasard de l'algorithme : 10 graines.
    2) Comparaison APPARIÉE K-means équilibré vs grille : sur 30 sous-échantillons de 80 % des bâtiments,
       on calcule la différence sur les MÊMES bâtiments, puis l'intervalle à 95 % de cette différence."""
    rows = []
    seed_metrics = pd.DataFrame([evaluate(df, kmeans_balanced(df, target, s), target) for s in range(n_seeds)])
    for col in ["part_a_25pct_de_la_cible", "coef_variation", "rayon90_moyen_m"]:
        v = seed_metrics[col]
        rows.append({"analyse": f"{n_seeds} graines (K-means équilibré)", "mesure": col, "moyenne": round(v.mean(), 3),
                     "ic95_bas": round(v.quantile(0.025), 3), "ic95_haut": round(v.quantile(0.975), 3)})
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(n_resamples):
        idx = np.sort(rng.choice(len(df), int(sample * len(df)), replace=False))
        sub = df.iloc[idx].reset_index(drop=True)
        t = target * sample
        a, b = evaluate(sub, kmeans_balanced(sub, t), t), evaluate(sub, grid_baseline(sub, t), t)
        diffs.append({k: a[k] - b[k] for k in ["part_a_25pct_de_la_cible", "coef_variation", "rayon90_moyen_m"]})
    diffs = pd.DataFrame(diffs)
    for col in diffs:
        v = diffs[col]
        rows.append({"analyse": f"écart apparié équilibré − grille ({n_resamples} sous-échantillons)", "mesure": col,
                     "moyenne": round(v.mean(), 3), "ic95_bas": round(v.quantile(0.025), 3), "ic95_haut": round(v.quantile(0.975), 3)})
    return pd.DataFrame(rows)


def sensitivity(df: pd.DataFrame, targets=(60, 80, 120)) -> pd.DataFrame:
    """Robustesse (cours 11) : le comportement change-t-il avec la taille cible ?"""
    rows = []
    for t in targets:
        table = compare(df, t)
        rows += [{"cible": t, **r} for r in table.to_dict("records")]
    return pd.DataFrame(rows)


def main():
    from equiterritoire.trust import write_model_card, write_trace
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=config.TARGET_DOORS_DEFAULT)
    parser.add_argument("--sensitivity", action="store_true", help="comparer aussi les cibles 60, 80 et 120")
    parser.add_argument("--uncertainty", action="store_true", help="intervalles : 10 graines + comparaison appariée (cours 7)")
    parser.add_argument("--zone", help="zone préparée avec prepare --zone (phase 3) ; résultats suffixés par la zone")
    parser.add_argument("--complet", action="store_true",
                        help="évaluer sur batiments_complets.csv (portes estimées incluses) ; résultats suffixés _complet")
    args = parser.parse_args()
    parser_zone = getattr(args, "zone", None)
    base_dir = config.DATA_PROCESSED
    sfx = "_complet" if args.complet else ""
    if parser_zone:                                    # phase 3 : une zone préparée avec prepare --zone
        from equiterritoire.zones import match_zone, prepared_zones
        zones = prepared_zones()
        found = match_zone(parser_zone, list(zones))
        if found is None:
            raise SystemExit(f"Zone non préparée : {parser_zone}. Lancez d'abord : python -m equiterritoire.prepare --zone \"{parser_zone}\"")
        base_dir = zones[found]
        sfx = f"_{base_dir.name}" + sfx
        print(f"Zone : {found}")
    df = load_buildings(base_dir / ("batiments_complets.csv" if args.complet else "batiments.csv"))
    if args.complet:
        print(f"Données complètes : {int(df.portes_estimees.sum())} portes estimées sur {int(df.portes.sum())} "
              f"({(df.portes_estimees > 0).sum()} adresses concernées)")
    table = compare(df, args.target)
    print(f"{len(df)} adresses, {int(df.portes.sum())} portes, cible {args.target} portes/territoire\n")
    print(table.to_string(index=False))
    config.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.ARTIFACTS / f"evaluation_decoupage{sfx}.csv", index=False)
    labels = kmeans_balanced(df, args.target)
    df.assign(territoire=labels).to_csv(config.ARTIFACTS / f"territoires{sfx}.csv", index=False)
    sens = None
    if args.sensitivity:
        sens = sensitivity(df)
        sens.to_csv(config.ARTIFACTS / f"sensibilite{sfx}.csv", index=False)
        print("\nSensibilité à la taille cible :")
        print(sens[["cible", "methode", "territoires", "coef_variation", "part_a_25pct_de_la_cible", "rayon90_moyen_m"]].to_string(index=False))
    unc = None
    if args.uncertainty:
        unc = uncertainty(df, args.target)
        unc.to_csv(config.ARTIFACTS / f"incertitude{sfx}.csv", index=False)
        print("\nIncertitude (cours 7) :")
        print(unc.to_string(index=False))
    if sfx:                                # la fiche du modèle reste celle de Villeray, données observées (version évaluée)
        write_trace("decoupage_script" + sfx, cible=args.target, territoires=int(len(set(labels))))
        print(f"\nSauvegardé dans artifacts/ : fichiers suffixés {sfx}")
        return
    card = write_model_card(len(df), int(df.portes.sum()), args.target, table.to_dict("records"),
                            None if sens is None else sens.to_dict("records"))
    if unc is not None:
        from equiterritoire.trust import save_model_card
        card["incertitude"] = unc.to_dict("records")
        save_model_card(card)
    write_trace("decoupage_script", cible=args.target, territoires=int(len(set(labels))))
    print("\nSauvegardé dans artifacts/ : evaluation_decoupage.csv, territoires.csv, fiche_modele.json, traces.jsonl"
          + (", sensibilite.csv" if sens is not None else "") + (", incertitude.csv" if unc is not None else ""))


if __name__ == "__main__":
    main()


def territory_polygons(df: pd.DataFrame, labels: np.ndarray, buffer_m: float = 15):
    """Contour de chaque territoire (enveloppe convexe un peu élargie), en longitude/latitude, pour la carte et l'export."""
    import geopandas as gpd
    pts = gpd.GeoDataFrame(df.assign(territoire=labels), geometry=gpd.points_from_xy(df.x, df.y), crs=config.CRS_METRES)
    hulls = pts.dissolve(by="territoire", aggfunc={"portes": "sum", "NOM_RUE": "count"}).rename(columns={"NOM_RUE": "adresses"})
    hulls["geometry"] = hulls.geometry.convex_hull.buffer(buffer_m)
    return hulls.reset_index().to_crs("EPSG:4326")
