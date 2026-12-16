# Equiterritoire – des territoires de porte-à-porte équilibrés à Montréal

Projet intégrateur ML510 (Polytechnique Montréal, automne 2026) · Gaius Heumen

Preuve de concept de bout en bout : à partir des bâtiments résidentiels d'un quartier de Montréal (données ouvertes),
l'application découpe le quartier en territoires équilibrés en nombre de portes, prédit les territoires de demain et
rédige une fiche de terrain par territoire. Un responsable valide avant tout export.

| Composante | Rôle | Code |
|---|---|---|
| **Modèle ML entraîné (non supervisé)** | K-means pondéré par les portes + rééquilibrage ; comparé à une grille | `clustering.py` |
| **Modèle ML entraîné (supervisé)** | Régression (gradient boosting) du nombre de logements des unités sans donnée | `estimation.py`, `plan_b_regression.py` |
| **Prédiction** | Territoire d'une nouvelle adresse ; prévision des portes et des territoires à 5 ans (permis) | `update.py`, `forecast.py` |
| **Modèle de fondation adapté** | Gemini (LangChain, sortie structurée) : comprend la demande, rédige les fiches contrôlées par le code | `assistant.py` |
| **Application** | Streamlit + carte, en 4 étapes ; exports GeoJSON, CSV, dossiers de terrain, NW Scheduler | `app.py` |

Aucune donnée sur les personnes : seulement des bâtiments, adresses et nombres de logements publiés par la Ville.

---

## 1. Contenu de l'archive remise

| Inclus | Exclu (trop volumineux ou secret) |
|---|---|
| Code, tests, scripts, consignes de test (`configs/`), documents (`docs/`) | `data/raw/` : les 3 fichiers bruts de la Ville (environ 320 Mo), à télécharger (section 4) |
| `data/processed/` : données préparées de Villeray et de Rosemont (quelques Mo) | `.env` : la clé d'API (chacun utilise la sienne) |
| `artifacts/` : tous les résultats (évaluations, fiche du modèle, prévisions, traces) | `.venv/`, caches Python |

Grâce aux données préparées incluses, **l'application et les tests fonctionnent sans rien télécharger** (section 3).
Les données brutes ne servent qu'à tout recalculer depuis le début (section 4).

## 2. Installation
```bash
python -m venv .venv
source .venv/bin/activate            # Windows : .venv\Scripts\activate
pip install -r requirements.txt      # installe le paquet `equiterritoire` (mode éditable) + pytest, matplotlib, ipykernel
cp .env.example .env                 # puis écrire votre clé GOOGLE_API_KEY (facultatif, voir ci-dessous)
python scripts/check_environment.py  # vérifie bibliothèques, données et clé
```
Python 3.11 ou plus récent (développé avec 3.14). **Sans clé Gemini**, l'application reste utilisable : taille choisie au curseur et fiches de
secours rédigées par le code. Avec une clé : `python scripts/test_gemini.py` vérifie la connexion (un appel, 30 s max).

## 3. Démarrage rapide (avec les données incluses)
```bash
pytest                    # 42 tests, sans clé d'API ni données brutes
streamlit run app.py      # ouvre http://localhost:8501
```
Dans l'application :
1. **Étape 1 – demande** : par exemple « Découpe Rosemont en territoires de 80 portes, fiches en français ». Gemini en
   tire la taille, la langue, une adresse de départ et l'arrondissement ; le code les affiche et les borne (20 à 300 portes).
   Sans Gemini : curseur et liste « Zone » (Villeray ou Rosemont-La Petite-Patrie).
2. **Étape 2 – découpage et prédiction** : carte, tableau de qualité (grille, K-means pondéré, K-means équilibré),
   territoire d'une adresse ou de « ma position » ; interrupteur « Inclure les portes estimées » ; volets
   « Simuler une nouvelle adresse » et « Prévoir le nombre de portes et de territoires ».
3. **Étape 3 – fiches** : jusqu'à 10 fiches par clic, contrôles « Réussi / Échoué », fiche de secours signalée.
4. **Étape 4 – validation et export** : nom du responsable obligatoire, puis contours + fiches (GeoJSON), adresses (CSV),
   dossiers de terrain (ZIP de pages HTML lisibles hors connexion) et export au format d'import CSV de NW Scheduler.

Le premier découpage d'une zone prend de quelques secondes à une minute ; il est ensuite gardé en cache.
Votre position (adresse tapée ou GPS) n'est jamais écrite dans les traces ; le GPS exige `localhost` ou HTTPS.

## 4. Tout recalculer depuis les données brutes (facultatif)

### 4.1 Télécharger les données (Ville de Montréal, licence CC BY 4.0)
| Fichier à placer dans `data/raw/` | Source | Taille |
|---|---|---|
| `uniteevaluationfonciere.geojson` | [Unités d'évaluation foncière](https://donnees.montreal.ca/dataset/unites-evaluation-fonciere), ressource GeoJSON (zip à décompresser, puis renommer) | ≈ 146 Mo compressé |
| `limites-administratives-agglomeration.geojson` | [Limites administratives de l'agglomération](https://donnees.montreal.ca/dataset/9797a946-9da8-41ec-8815-f6b276dec7e9), version **NAD83 / MTM zone 8** (WGS 84 acceptée) | ≈ 1,4 Mo |
| `permis-construction.csv` | [Permis de construction, transformation et démolition](https://donnees.montreal.ca/dataset/permis-construction), ressource CSV | ≈ 175 Mo |

Sous Linux ou WSL, les deux derniers fichiers peuvent être téléchargés directement :
```bash
wget -O data/raw/permis-construction.csv "https://donnees.montreal.ca/dataset/d90eaf1b-2de8-43f0-923a-27a620ecdf41/resource/5232a72d-235a-48eb-ae20-bb9d501300ad/download/permis-construction.csv"
```
Le navigateur affiche parfois un GeoJSON comme du texte : faire **Ctrl + S** pour l'enregistrer.
Sans les vraies données, pour tester le code seulement : `python scripts/make_fake_uef.py --limites --permis` (résultats sans valeur).

### 4.2 Exécuter, dans l'ordre
```bash
# Villeray : résultats de la remise (ne pas modifier ZONE_BBOX dans config.py pour les reproduire)
python -m equiterritoire.prepare                                   # -> data/processed/batiments.csv
python -m equiterritoire.clustering --target 80 --sensitivity --uncertainty
python -m equiterritoire.plan_b_regression                         # régression du nombre de logements (MAE, RMSE, R²)

# Phase 1 – logements manquants (régression branchée)
python -m equiterritoire.prepare --estimer-portes                  # -> batiments_complets.csv
python -m equiterritoire.clustering --target 80 --complet --sensitivity

# Phase 3 – autres arrondissements (limites officielles)
python -m equiterritoire.prepare --lister-zones
python -m equiterritoire.prepare --zone "Rosemont"                 # -> data/processed/zones/rosemont-la-petite-patrie/
python -m equiterritoire.clustering --target 80 --zone "Rosemont"

# Phase 4 – prévision à 5 ans (permis de construction)
python -m equiterritoire.forecast
python -m equiterritoire.forecast --zone "Rosemont"

# Modèle de fondation (clé requise)
python scripts/eval_demandes.py       # 16 demandes, consigne v3 ; ne touche pas aux fiches notées
```
La lecture du GeoJSON complet peut prendre quelques minutes la première fois (seule la zone est conservée).

**À ne pas relancer** sans raison : `python -m equiterritoire.evaluate_llm` et `bash scripts/run_pipeline.sh` réécrivent
`artifacts/eval_fiches.csv`, qui contient les notes humaines de l'évaluation des fiches.

## 5. Résultats

| Résultat | Valeur |
|---|---|
| Villeray, cible 80 : territoires à ±25 % de la cible | K-means équilibré **72,6 %** · K-means pondéré 63,4 % · grille 29,4 % |
| Écart apparié équilibré − grille (30 sous-échantillons de 80 %) | **+42 points**, intervalle à 95 % [39 ; 46] |
| Compacité (rayon90) | 50 m contre 58 m pour la grille |
| Rosemont-La Petite-Patrie, cible 80 (23 542 adresses, 1 038 territoires) | K-means équilibré **72,3 %** / 51 m contre grille calibrée 37,1 % / 53 m |
| Régression du nombre de logements (test) | MAE 0,75 logement contre 1,57 pour la médiane par usage |
| Logements manquants, Villeray | 179 unités, 227 portes (+0,6 %) ; qualité inchangée (73,2 %, 50 m) |
| Modèle de fondation : demandes (consigne v3) | 16 / 16 (taille, langue, adresse, zone), dont 3 injections |
| Modèle de fondation : fiches | Note humaine 2,7 / 3 (consigne V2) contre 2,0 (V1), 10 territoires appariés |
| Prévision à 5 ans | Villeray 470 → 473 territoires (467–478) ; Rosemont 1 038 → 1 050 (1 033–1 063) |

La grille de référence est calibrée sur les zones irrégulières (côté réduit jusqu'à environ k carrés occupés) ;
Villeray, dont environ 86 % des carrés sont occupés, n'est pas concerné.

## 6. Organisation du dépôt
```
equiterritoire/
├── app.py                application Streamlit (démonstration)
├── src/equiterritoire/   le code
│   ├── config.py           chemins, zone de Villeray, bornes
│   ├── prepare.py          bâtiments de la zone -> une ligne par adresse (liste blanche de colonnes)
│   ├── clustering.py       grille, K-means pondéré, rééquilibrage, évaluation, contours
│   ├── estimation.py       régression des logements manquants ; plan_b_regression.py : son évaluation
│   ├── update.py           nouvelle adresse -> territoire prédit, rééquilibrage local
│   ├── zones.py            limites officielles des arrondissements et villes liées
│   ├── forecast.py         prévision des portes et des territoires (permis, backtest)
│   ├── assistant.py        modèle de fondation : demande, fiches, contrôles, fiche de secours
│   ├── evaluate_llm.py     évaluation du modèle de fondation
│   ├── trust.py            versions, traces, fiche du modèle
│   ├── locate.py           adresse ou GPS -> adresse la plus proche
│   ├── dossier.py          dossiers de terrain (HTML)
│   └── nws.py              export au format d'import CSV de NW Scheduler
├── tests/                42 tests, sans clé d'API
├── scripts/              check_environment, test_gemini, eval_demandes, make_fake_uef, make_submission, run_pipeline.sh
├── configs/              eval_cases.json : cas de test du modèle de fondation
├── notebooks/            01_explorer_resultats.ipynb : figures
├── docs/                 cadrage.md, ML Canvas
├── data/raw/             données brutes de la Ville (non incluses)
├── data/processed/       données préparées (incluses)
├── artifacts/            résultats (inclus)
├── pyproject.toml, requirements.txt, .python-version, .env.example, .gitignore
```

## 7. Fichiers produits (`artifacts/`)
| Fichier | Contenu |
|---|---|
| `evaluation_decoupage*.csv`, `sensibilite*.csv` | Équilibre, compacité, stabilité (suffixes `_complet`, `_rosemont-la-petite-patrie`) |
| `incertitude.csv` | Intervalles sur 10 graines et écart apparié avec la grille |
| `territoires*.csv` | Territoire de chaque adresse |
| `plan_b_regression.json` | MAE, RMSE, R² de la régression |
| `prevision_*.json` | Prévision à 5 ans : série annuelle, backtest, intervalle, territoires |
| `eval_demandes*.csv`, `eval_fiches.csv`, `eval_equite_langues.csv` | Évaluation du modèle de fondation |
| `fiche_modele.json` | Fiche du modèle : données, méthode, mesures, usages prévus et exclus, limites |
| `traces.jsonl` | Une ligne par découpage, fiche et export : date, versions, paramètres, contrôles, validateur |

## 8. Pourquoi un regroupement ?
Le découpage n'a pas de réponse correcte observable : aucun jeu de données n'associe chaque bâtiment à « son » bon
territoire, et les découpages existants sont manuels et liés à des données personnelles. Il n'y a rien à prédire : il faut
organiser. D'où un regroupement (K-means pondéré) : chaque porte reçoit un territoire, le nombre de territoires découle de
la taille cible, et les territoires restent compacts. On l'évalue sur des critères tirés du besoin (équilibre,
compacité, stabilité), avec intervalles, face à une grille. La prédiction supervisée intervient là où une réponse
existe : le nombre de logements d'une unité, et le nombre de logements autorisés dans le temps.

## 9. Ce que les cours apportent au code
| Cours | Dans le projet |
|---|---|
| 4 – Régression | Régression des logements : référence médiane, découpage par adresse (anti-fuite), MAE/RMSE/R², test unique ; branchée en phase 1 |
| 5 – Décisions | Taille bornée, la sortie du modèle n'est pas l'action, validation humaine |
| 6 – Non supervisé | K-means pondéré, référence grille, stabilité (ARI), sensibilité |
| 7 – Évaluation | Intervalles sur 10 graines, comparaison appariée, tests de comportement, backtest de la prévision |
| 8 – Modèles de fondation | Sortie structurée, Gemini 3.5 Flash-Lite (secours 3.1 Flash-Lite), effort de réflexion bas, jetons mesurés, faits calculés par le code |
| 9 – Évaluation LLM | Cas fixes, injections, grille 0–3, contrôles automatiques |
| 10 – Ingénierie | Contrats, repli sûr, versions, traces, cache |
| 11 – Confiance | Voir ci-dessous |

## 10. IA digne de confiance
| Principe | Dans le projet |
|---|---|
| Reproductibilité | Graine fixée ; versions de l'algorithme et des consignes (`trust.py`) ; date des données ; 42 tests |
| Transparence | Tableau de qualité dans l'application ; fiche du modèle ; contrôles affichés ; mention précise de ce que chaque IA a produit |
| Responsabilité | Téléchargements impossibles sans le nom de la personne qui valide ; trace des exports |
| Sécurité | Demande traitée comme une donnée ; taille bornée 20–300 ; tests d'injection ; clé hors du code |
| Confidentialité | Données publiques ; liste blanche de colonnes vérifiée par un test ; position jamais tracée |
| Robustesse | Stabilité (ARI), sensibilité 60/80/120, fiche de secours, modèle de secours |
| Équité | Demandes et fiches équivalentes en français et en anglais comparées |
| Explicabilité | Les chiffres viennent du code ; « Pourquoi cette taille ? » expliqué à partir des faits |

## 11. Limites
Distances à vol d'oiseau : les grandes artères et voies ferrées ne sont pas encore des frontières ; un immeuble
indivisible peut dépasser seul la cible ; les territoires trop petits ne sont pas regroupés ; Villeray est un rectangle
approximatif (les autres zones utilisent les limites officielles) ; un permis n'est pas un logement livré (délai d'un à
trois ans) ; les fiches sont contrôlées automatiquement mais doivent être relues ; l'export NW Scheduler suit le format
d'import documenté mais n'a pas encore été essayé dans le logiciel (importer d'abord dans une copie de sauvegarde).

## 12. Données et licence
Données : Ville de Montréal, portail des données ouvertes, licence Creative Commons Attribution 4.0 (CC BY 4.0).
Fond de carte : © OpenStreetMap contributors.