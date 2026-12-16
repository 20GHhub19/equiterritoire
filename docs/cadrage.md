# Cadrage du projet (étape 1) – brouillon à valider

**Besoin métier.** Le serviteur des territoires d'une assemblée doit découper un quartier en territoires de
prédication équilibrés et faciles à parcourir à pied. Aujourd'hui, le découpage se fait à la main sur une carte :
c'est long, et les territoires sont inégaux (certains ne sont jamais terminés).

**Utilisateur.** Le serviteur des territoires (préparation) ; les proclamateurs (lecture des fiches, sur téléphone).

**Décision aidée.** Comment découper le quartier, et comment décrire chaque territoire.

| Rubrique | Choix |
|---|---|
| Unité | Une adresse résidentielle (bâtiment), avec son nombre de logements = portes |
| Zone | Un quartier de Montréal (Villeray pour la démonstration) |
| Données | Unités d'évaluation foncière, Ville de Montréal (données ouvertes, aucune donnée personnelle) |
| Modèle ML entraîné | K-means pondéré par les portes, puis rééquilibrage ; référence : grille de carrés |
| Mesures du ML | Équilibre (coefficient de variation des portes, part à ±25 % de la cible), compacité (rayon 90 %, m), stabilité (indice de Rand ajusté) |
| Modèle de fondation adapté | Gemini : (1) demande en langage naturel → paramètres ; (2) fiche de territoire rédigée à partir des faits |
| Mesures du modèle de fondation | Cas de test fixes ; taille/langue extraites justes ; rues citées existantes ; aucune rue hors territoire ; note humaine 0–3 ; V1 contre V2 |
| Application | Streamlit + carte, consultable sur téléphone ; export GeoJSON et CSV |
| Politique / contrôle | Le code borne la taille (20–300 portes), calcule tous les chiffres, vérifie les fiches ; repli sûr sans modèle |
| Critère de succès du PoC | Meilleur équilibre que la grille sans perte de compacité importante ; 0 rue inventée dans les fiches validées |
| Hors périmètre | Données de visites, application mobile native, import automatique dans NW Scheduler (au plan de déploiement) |

**Ce que chaque composante apporte.** Le modèle entraîné sait regrouper des milliers de bâtiments selon la géographie
et le nombre de portes, mais ne sait ni comprendre une demande ni décrire un territoire. Le modèle de fondation
comprend et rédige, mais ne sait pas équilibrer des milliers de points. Ensemble : une demande en une phrase donne
des territoires équilibrés et des fiches prêtes à imprimer.

**Engagements de confiance .** Proposition validée par un humain avant usage (nom enregistré) ; aucune
donnée sur les personnes (liste blanche de colonnes) ; chaque découpage, fiche et export est tracé avec les versions ;
la qualité est comparée entre le français et l'anglais ; les limites sont publiées dans `artifacts/fiche_modele.json`.

**Choix du modèle (validé par le professeur).** Le bon découpage n'est pas un fait observable : c'est un
choix d'organisation, et aucun exemple fiable ne permettrait un apprentissage supervisé (découpages manuels déséquilibrés,
données personnelles). Le problème est donc un regroupement ; K-means pondéré affecte chaque porte, fixe le nombre de
territoires à partir de la taille cible et favorise la compacité. Évaluation sans vérité de référence : équilibre,
compacité, stabilité, avec intervalles et comparaison appariée à une grille.
