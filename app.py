"""Application de démonstration Equiterritoire : une demande en langage naturel -> des territoires équilibrés
(modèle ML entraîné) -> des fiches de terrain (modèle de fondation adapté) -> validation humaine -> export.
Lancer :  streamlit run app.py
"""
import io
import zipfile

import json

import folium
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from streamlit_folium import st_folium

from equiterritoire import config
from equiterritoire.assistant import (explain_size, fallback_card, get_llms, make_card_chain, make_request_chain,
                                      parse_request_full, street_label, territory_facts, write_card)
from equiterritoire.clustering import evaluate, grid_baseline, kmeans_weighted, load_buildings, rebalance, territory_polygons
from equiterritoire.nws import nws_zip
from equiterritoire.update import add_address, locate_new_address, point_from_gps
from equiterritoire.zones import match_zone, prepared_zones
from equiterritoire.locate import find_address, nearest_address, start_from
from equiterritoire.dossier import card_origin, readable_checks, territory_addresses, territory_dossier_html
from equiterritoire.trust import VERSIONS, write_trace

try:                                    # bouton « ma position » (GPS du téléphone ou du navigateur)
    from streamlit_geolocation import streamlit_geolocation
except ImportError:
    streamlit_geolocation = None

MAX_CARDS = 10      # fiches rédigées en un clic : limite le coût et le quota du modèle de fondation
LANGUAGES = {"fr": "français", "en": "anglais"}

load_dotenv(config.ROOT / ".env")
st.set_page_config(page_title="Equiterritoire", layout="wide")
st.title("Equiterritoire")
st.markdown("**Des territoires équilibrés, proposés par l’IA, validés par l’humain** – preuve de concept")
st.caption("Données ouvertes de la Ville de Montréal (unités d'évaluation foncière ; limites administratives)")
st.markdown(
    "Étape 1 : **Demande** comprise par le modèle de fondation (taille, langue) → "
    "Étape 2 : **Découpage** par le modèle ML (K-means pondéré et rééquilibré) → "
    "Étape 3 : **Fiches** rédigées par le modèle de fondation et contrôlées par le code → "
    "Étape 4 : **Validation humaine** et export")
st.warning("Proposition à valider : le découpage et les fiches sont des suggestions. Le responsable des territoires "
           "garde la décision finale. Aucune donnée sur les personnes n'est utilisée.")


ZONES = prepared_zones()        # Villeray (démonstration) + zones préparées avec prepare --zone (phase 3)


def data_file(zone: str, variant: str):
    """Fichier de la zone : batiments.csv (portes observées) ou batiments_complets.csv (portes estimées incluses)."""
    return ZONES[zone] / ("batiments_complets.csv" if variant == "complet" else "batiments.csv")


@st.cache_data
def buildings(variant: str = "observe", zone: str = next(iter(ZONES))):
    return load_buildings(data_file(zone, variant))


@st.cache_data(show_spinner="Découpage en cours (K-means, la partie la plus longue)…")
def weighted(target: int, variant: str = "observe", zone: str = next(iter(ZONES))):
    """K-means pondéré, calculé UNE fois et partagé par le découpage et le tableau de qualité
    (avant : calculé deux fois, la moitié du temps d'attente)."""
    return kmeans_weighted(buildings(variant, zone), target)


@st.cache_data(show_spinner="Rééquilibrage…")
def cut(target: int, variant: str = "observe", zone: str = next(iter(ZONES))):
    """Découpage mis en cache : recalculé seulement quand la taille cible, les données ou la zone changent.
    Identique à kmeans_balanced (rebalance appliqué au K-means pondéré)."""
    return rebalance(buildings(variant, zone), weighted(target, variant, zone), target)


@st.cache_data(show_spinner="Calcul des mesures de qualité…")
def quality(target: int, variant: str = "observe", zone: str = next(iter(ZONES))) -> pd.DataFrame:
    """Tableau de qualité (sans la stabilité, trop longue pour une application ; elle est dans artifacts/)."""
    d = buildings(variant, zone)
    rows = [("Grille (référence)", grid_baseline(d, target)), ("K-means pondéré", weighted(target, variant, zone)),
            ("K-means équilibré (retenu)", cut(target, variant, zone))]
    return pd.DataFrame([{"methode": name, **evaluate(d, labels, target)} for name, labels in rows])


@st.cache_data
def polygons(data: pd.DataFrame, labels) -> pd.DataFrame:
    """Contours calculés sur le découpage en cours (y compris les adresses ajoutées en simulation)."""
    return territory_polygons(data, labels)


PALETTE = ["#2E75B6", "#E07B39", "#3A9D5D", "#8E6BBF", "#17A2B8", "#B8860B", "#6C757D"]


@st.cache_data
def map_layer(data: pd.DataFrame, labels) -> dict:
    """Contours allégés pour l'affichage seulement (les exports gardent les contours complets) :
    simplification d'environ 2 m (Douglas-Peucker) et une seule couche GeoJSON pour tous les territoires.
    Rosemont : page de carte environ 5 fois plus légère, construite environ 5 fois plus vite."""
    g = polygons(data, labels)[["territoire", "portes", "geometry"]].copy()
    g["geometry"] = g.geometry.simplify(0.00002, preserve_topology=True)
    g["nom"] = "Territoire " + (g.territoire.astype(int) + 1).astype(str)
    g["portes"] = g.portes.astype(int)
    return json.loads(g.to_json(drop_id=True))


@st.cache_resource
def chains():
    try:
        llm = get_llms()   # principal + secours
        return make_request_chain(llm), make_card_chain(llm)
    except Exception:
        return None, None          # l'application reste utilisable sans modèle de fondation


def name(t) -> str:
    return f"Territoire {int(t) + 1}"


request_chain, card_chain = chains()

# ---------------------------------------------------------------- étape 1 : la demande
with st.sidebar:
    st.subheader("Étape 1 : votre demande")
    text = st.text_area("En langage naturel", "Découpe le quartier en territoires d'environ 80 portes, fiches en français.")
    use_llm = st.toggle("Interpréter avec le modèle de fondation", value=request_chain is not None,
                        disabled=request_chain is None)
    if request_chain is None:
        st.caption("Modèle de fondation non configuré (clé absente) : réglage manuel et fiches de secours.")
    manual = st.slider("…ou taille choisie à la main (portes)", config.TARGET_DOORS_MIN, config.TARGET_DOORS_MAX,
                       config.TARGET_DOORS_DEFAULT, disabled=use_llm)
    zone_choice = st.selectbox("Zone", list(ZONES), help="Autres arrondissements : python -m equiterritoire.prepare --zone \"Rosemont\" "
                               "(limites officielles). Vous pouvez aussi nommer la zone dans la demande.")
    with_estimates = st.toggle("Inclure les portes estimées", value=False,
                               disabled=not (ZONES[zone_choice] / "batiments_complets.csv").exists(),
                               help="Ajoute les unités résidentielles sans nombre de logements, estimé par une régression "
                                    "(erreur moyenne 0,75 logement). Créer les données : python -m equiterritoire.prepare --estimer-portes")
    variant = "complet" if with_estimates else "observe"
    go = st.button("Découper", type="primary")

    st.subheader("Ma position (facultatif)")
    typed_address = st.text_input("Mon adresse", placeholder="ex. 7400 rue Saint-Denis",
                                  help="Ou écrivez-la dans la demande : « 50 portes à partir du 7400 rue Saint-Denis ».")
    gps = None
    if streamlit_geolocation is not None and st.toggle("Utiliser ma position GPS"):
        st.caption("Touchez l'icône, puis autorisez la localisation dans le navigateur.")
        point = streamlit_geolocation()
        if point and point.get("latitude") is not None:
            gps = (point["latitude"], point["longitude"])
    elif streamlit_geolocation is None:
        st.caption("Localisation GPS indisponible : installer « streamlit-geolocation ».")
    st.caption("Votre position reste à l'écran : elle n'est jamais écrite dans les traces, et n'apparaît dans un dossier "
               "exporté que si vous la choisissez comme départ. L'adresse tapée ici et le GPS ne sont pas envoyés au modèle ; "
               "une adresse écrite dans la demande, oui.")

if (go or "labels" not in st.session_state or st.session_state.get("variant") != variant
        or st.session_state.get("zone_choice_seen") != zone_choice):
    zone, req_zone = zone_choice, None
    if use_llm and request_chain is not None:
        r = parse_request_full(request_chain, text)
        target, language, warnings, req_address, source = r["target"], r["language"], r["warnings"], r["address"], "modele"
        req_zone = r.get("zone")
        if req_zone:                                       # phase 3 : zone nommée dans la demande
            found = match_zone(req_zone, list(ZONES))
            if found:
                zone = found
            else:
                warnings = warnings + [f"Zone « {req_zone} » non préparée : découpage sur {zone}. Pour la préparer : "
                                       f"python -m equiterritoire.prepare --zone \"{req_zone}\""]
    else:
        target, language, warnings, req_address, source = manual, "fr", [], None, "manuel"
    if variant == "complet" and not data_file(zone, "complet").exists():
        variant = "observe"
        warnings = warnings + [f"Pas de portes estimées pour {zone} : données observées utilisées."]
    labels_new = cut(target, variant, zone)
    st.session_state.update(target=target, language=language, warnings=warnings, source=source, labels=labels_new,
                            req_address=req_address, req_zone=req_zone, cards={}, variant=variant, zone=zone,
                            zone_choice_seen=zone_choice, data=buildings(variant, zone), ajouts=[])
    if go:   # trace (cours 11) ; la demande n'est pas gardée si elle contient une adresse (donnée personnelle)
        write_trace("decoupage_app", demande=text if use_llm and not req_address else None,
                    adresse_fournie=bool(req_address), cible=target, langue=language,
                    avertissements=warnings, territoires=int(len(set(labels_new))))

target, labels, language = st.session_state.target, st.session_state.labels, st.session_state.language
zone, variant = st.session_state.zone, st.session_state.variant
df = st.session_state.data                      # données du découpage en cours (adresses ajoutées comprises)
zone_streets = sorted(df.NOM_RUE.unique())
if st.session_state.source == "modele":
    understood_address = (f", départ demandé : **{st.session_state.req_address}**" if st.session_state.req_address else "")
    if st.session_state.get("req_zone"):
        understood_address += f", zone : **{st.session_state.req_zone}**"
    st.success(f"**Demande comprise par le modèle de fondation** : territoires d'environ **{target} portes**, "
               f"fiches en **{LANGUAGES.get(language, language)}**{understood_address}. Ces valeurs ont été vérifiées par le code "
               f"(taille permise : {config.TARGET_DOORS_MIN} à {config.TARGET_DOORS_MAX} portes).")
else:
    st.info(f"Réglage manuel : territoires d'environ **{target} portes**, fiches en français.")
for w in st.session_state.warnings:
    st.warning(w)
polys = polygons(df, labels)
territories = sorted(int(t) for t in polys.territoire)

# ---- ma position : GPS, sinon adresse tapée, sinon adresse comprise dans la demande
here, here_source = None, None
if gps:
    here, here_source = nearest_address(df, *gps), "position GPS"
elif typed_address.strip():
    here, here_source = find_address(df, typed_address), "adresse tapée"
elif st.session_state.get("req_address"):
    here, here_source = find_address(df, st.session_state.req_address), "adresse comprise par le modèle de fondation"
my_t = int(labels[df.index.get_loc(here["index"])]) if here and here["trouve"] else None

# ---------------------------------------------------------------- étape 2 : le découpage
st.subheader(f"Étape 2 : découpage de {zone}, {len(polys)} territoires · cible {target} portes")
if my_t is not None:
    my_doors = int(polys.loc[polys.territoire == my_t, "portes"].iloc[0])
    st.success(f"**Votre territoire : {name(my_t)}** ({my_doors} portes), mis en évidence sur la carte. "
               f"{here['message']} *(source : {here_source})*")
elif here is not None:
    hint = f" Vouliez-vous dire : {', '.join(here['suggestions'])} ?" if here.get("suggestions") else ""
    st.warning(f"Ma position : {here['message']}{hint} *(source : {here_source})*")
if variant == "complet" and "portes_estimees" in df:
    st.caption(f"Données complètes : {int(df.portes_estimees.sum())} portes estimées par régression "
               f"({int((df.portes_estimees > 0).sum())} adresses), sur {int(df.portes.sum())} portes. "
               "Elles sont signalées « estimées » dans les fiches, les dossiers et les exports.")
street_names = sorted({street_label(s) for s in zone_streets})
left, right = st.columns([3, 1])
with right:
    search = st.selectbox("Trouver les territoires d'une rue (facultatif)", ["—"] + street_names)
    street_hits = (sorted({int(t) for t in labels[df.NOM_RUE.map(street_label).values == search]})
                   if search != "—" else [])
    if street_hits:
        st.caption(f"{search} traverse : " + ", ".join(name(t) for t in street_hits))
    focus = st.selectbox("Territoire à mettre en évidence", [None] + territories,
                         format_func=lambda t: "Aucun (vue d'ensemble)" if t is None else name(t),
                         index=(1 + territories.index(my_t) if my_t is not None and not street_hits
                                else 1 + territories.index(street_hits[0]) if street_hits else 0))
with left:
    m = folium.Map(location=[df.lat.mean(), df.lon.mean()], zoom_start=15, tiles="OpenStreetMap")   # fond libre, sans clé
    highlighted = {focus} if focus is not None else set(street_hits)

    def style(feature, hl=frozenset(highlighted)):
        t = int(feature["properties"]["territoire"])
        if t in hl:
            return {"color": "#C0392B", "fillOpacity": 0.45, "weight": 4}
        return {"color": PALETTE[t % len(PALETTE)], "fillOpacity": 0.08 if hl else 0.25, "weight": 1 if hl else 2}

    # Une seule couche pour tous les territoires (avant : une couche par territoire, plus de 1 000 à Rosemont).
    folium.GeoJson(map_layer(df, labels), style_function=style,
                   tooltip=folium.GeoJsonTooltip(["nom", "portes"], aliases=["", "Portes"])).add_to(m)
    if my_t is not None:
        spot = df.loc[here["index"]]
        folium.Marker([spot.lat, spot.lon], tooltip=f"Ma position : {here['adresse']}",
                      icon=folium.Icon(color="red", icon="home")).add_to(m)
    if highlighted:
        b = polys[polys.territoire.isin(highlighted)].total_bounds    # [minx, miny, maxx, maxy] en lon/lat
        m.fit_bounds([[b[1], b[0]], [b[3], b[2]]], padding=(30, 30))
    for a in st.session_state.ajouts:
        folium.Marker([a["lat"], a["lon"]], tooltip=f"Ajoutée : {a['adresse']} ({a['portes']} portes)",
                      icon=folium.Icon(color="green", icon="plus")).add_to(m)
    st_folium(m, height=560, width=None, returned_objects=[],
              key=f"map_{target}_{focus}_{search}_{my_t}_{len(st.session_state.ajouts)}")

forecast_file = config.ARTIFACTS / f"prevision_{'villeray' if ZONES[zone] == config.DATA_PROCESSED else ZONES[zone].name}.json"
with st.expander("Prévoir le nombre de portes et de territoires (permis de construction)"):
    if forecast_file.exists():
        import json as _json
        fc = _json.loads(forecast_file.read_text(encoding="utf-8"))
        k1, k2, k3 = st.columns(3)
        k1.metric(f"Portes dans {fc['horizon_ans']} ans", f"{fc['portes_prevues']:,}".replace(",", " "),
                  f"{fc['logements_nets_prevus']:+,}".replace(",", " "))
        k2.metric(f"Territoires de {fc['cible']} portes", fc["territoires_prevus"],
                  fc["territoires_prevus"] - fc["territoires_aujourdhui"])
        k3.metric("Permis analysés", fc["permis_dans_la_zone"])
        if fc.get("intervalle_80pct"):
            st.caption(f"Intervalle à 80 % : {fc['intervalle_80pct'][0]:,} à {fc['intervalle_80pct'][1]:,} portes. ".replace(",", " ")
                       + f"Méthode retenue : {fc['methode_retenue'].replace('_', ' ')} (erreur moyenne sur le passé : "
                       + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in fc["mae_backtest_par_methode"].items())
                       + f" logements sur {fc['horizon_ans']} ans). Un permis n'est pas un logement livré.")
        st.bar_chart(pd.Series(fc["serie_annuelle"], name="Logements nets autorisés par année"))
    else:
        st.info("Aucune prévision pour cette zone. Téléchargez les permis de construction dans data/raw/permis-construction.csv, "
                "puis lancez : python -m equiterritoire.forecast" + ("" if ZONES[zone] == config.DATA_PROCESSED else f' --zone "{zone}"'))

with st.expander("Simuler une nouvelle adresse (immeuble neuf, conversion)"):
    st.caption("Le territoire est prédit à partir de l'adresse existante la plus proche ; si le plafond "
               f"({1.25 * target:.0f} portes) est dépassé, seuls les territoires trop chargés cèdent des adresses en bordure. "
               "Les territoires déjà attribués restent stables. Simulation : rien n'est modifié dans les données de la Ville.")
    c1, c2, c3 = st.columns([3, 1, 1])
    new_text = c1.text_input("Adresse", placeholder="ex. 7406 rue Saint-Denis", key="new_address")
    new_doors = c2.number_input("Portes", min_value=1, max_value=500, value=12, step=1)
    use_gps_point = c3.checkbox("Ma position GPS", value=False, disabled=gps is None,
                                help="Placer la nouvelle adresse au point GPS (activer d'abord « Utiliser ma position GPS »)")
    b1, b2 = st.columns(2)
    if b1.button("Ajouter et prédire le territoire", disabled=not (new_text.strip() or use_gps_point)):
        if use_gps_point and gps:
            x, y = point_from_gps(*gps)
            loc = {"trouve": True, "existante": False, "x": x, "y": y, "rue": new_text.strip() or "Position GPS",
                   "numero": 0, "message": "Nouvelle adresse placée à votre position GPS."}
        else:
            loc = locate_new_address(df, new_text)
        if not loc["trouve"]:
            st.warning(loc["message"])
        else:
            data2, labels2, rep_ = add_address(df, labels, x=loc["x"], y=loc["y"], portes=int(new_doors), target=target,
                                               rue=loc["rue"], numero=loc["numero"],
                                               existing_index=loc.get("index") if loc.get("existante") else None)
            pos = data2.index.get_loc(loc["index"]) if loc.get("existante") else len(data2) - 1
            st.session_state.ajouts.append({"adresse": new_text.strip() or "Position GPS", "portes": int(new_doors),
                                            "lat": float(data2.lat.iloc[pos]), "lon": float(data2.lon.iloc[pos]), "rapport": rep_,
                                            "message": loc["message"]})
            st.session_state.update(data=data2, labels=labels2, cards={})
            write_trace("ajout_adresse", portes=int(new_doors), territoire=rep_["territoire_final"] + 1,
                        rééquilibrage=bool(rep_["depasse"]), adresses_deplacees=rep_["adresses_existantes_deplacees"])
            st.rerun()
    if b2.button("Annuler les ajouts", disabled=not st.session_state.ajouts):
        st.session_state.update(data=buildings(variant, zone), labels=cut(target, variant, zone), ajouts=[], cards={})
        st.rerun()
    for a in st.session_state.ajouts:
        r = a["rapport"]
        moved = (f"{r['adresses_existantes_deplacees']} adresse(s) existante(s) déplacée(s) ; "
                 f"{r['part_inchangee']:.1%} du découpage inchangé." if r["depasse"] else "Aucun rééquilibrage nécessaire.")
        st.markdown(f"- **{a['adresse']}** (+{a['portes']} portes) : {a['message']} Territoire prédit : **{name(r['territoire'])}** "
                    f"({r['charge_avant']} → {r['charge_apres']} portes, plafond {r['plafond']:.0f}). "
                    + (f"Plafond dépassé : rééquilibrage local, territoire final de l'adresse : **{name(r['territoire_final'])}**, "
                       f"{name(r['territoire'])} à {r['charge_finale']} portes. " if r["depasse"] else "") + moved)

st.markdown("**Qualité du découpage** (même taille cible pour les trois méthodes)")
q = quality(target, variant, zone)[["methode", "territoires", "coef_variation", "part_a_25pct_de_la_cible", "rayon90_moyen_m"]]
st.dataframe(q.rename(columns={"methode": "Méthode", "territoires": "Territoires",
                               "coef_variation": "Écart des tailles (CV)",
                               "part_a_25pct_de_la_cible": "Part à ±25 % de la cible",
                               "rayon90_moyen_m": "Rayon90 (m)"}),
             hide_index=True, column_config={"Part à ±25 % de la cible": st.column_config.NumberColumn(format="percent"),
                            "Écart des tailles (CV)": st.column_config.NumberColumn(format="%.2f"),
                            "Rayon90 (m)": st.column_config.NumberColumn(format="%.0f")})
st.caption("Écart des tailles : 0 = portes parfaitement équilibrées · Part à ±25 % : plus haut = mieux · "
           "Rayon90 : compacité en mètres (plus petit = mieux)")

# ---------------------------------------------------------------- étape 3 : les fiches
st.divider()
st.subheader("Étape 3 : fiches de terrain")
st.caption("Le modèle de fondation rédige le titre et le texte à partir des noms de rues seulement ; les chiffres "
           "(portes, adresses, départ) viennent du code. Chaque fiche est contrôlée avant d'être affichée.")
default = [focus] if focus is not None else street_hits[:MAX_CARDS]
start_here = False
if my_t is not None:
    start_here = st.checkbox(f"Faire commencer la fiche du {name(my_t)} à {here['adresse']}", value=True,
                             help="Sinon, le départ est l'adresse la plus centrale du territoire. "
                                  "Si vous cochez, cette adresse apparaîtra comme départ dans le dossier exporté.")
chosen = st.multiselect(f"Territoires (jusqu'à {MAX_CARDS} à la fois)", territories, default=default,
                        format_func=name, max_selections=MAX_CARDS)
if st.button("Rédiger les fiches", disabled=not chosen):
    bar = st.progress(0.0, text="Rédaction des fiches…")
    for i, t in enumerate(chosen):
        facts = territory_facts(df, labels, t)
        if start_here and t == my_t:
            facts = start_from(facts, df, here["index"])
        if card_chain is not None:
            card, checks = write_card(card_chain, facts, zone_streets, language)
        else:
            card, checks = fallback_card(facts), {"modele_indisponible": True}
        st.session_state.cards[t] = (card, checks, facts)
        write_trace("fiche", territoire=int(t) + 1, verifications=checks, titre=card.titre)
        bar.progress((i + 1) / len(chosen), text=f"{name(t)} rédigé")
    bar.empty()

cards = st.session_state.cards
if cards:
    n_model = sum(1 for _, c, _f in cards.values() if not ({"modele_indisponible", "erreur_service", "bloquee"} & c.keys()))
    st.markdown(f"**{len(cards)} fiche(s) prêtes** · {n_model} rédigée(s) par le modèle de fondation · "
                f"{len(cards) - n_model} fiche(s) de secours du code")
for t in sorted(cards):
    card, checks, facts = cards[t]
    fallback = bool({"modele_indisponible", "erreur_service", "bloquee"} & checks.keys())
    with st.expander(f"{name(t)} – {card.titre}" + (" (fiche de secours)" if fallback else " (contrôles réussis)"), expanded=len(cards) <= 2):
        c1, c2, c3 = st.columns(3)
        c1.metric("Portes", facts["portes"], f"{(facts['portes'] - target) / target:+.0%} vs cible", delta_color="off")
        c2.metric("Adresses", facts["adresses"])
        c3.metric("Départ suggéré", facts["depart"])
        st.write(card.description)
        st.caption("Pourquoi cette taille ? " + explain_size(facts, target))
        st.dataframe(pd.DataFrame(facts["rues"]).rename(columns={"rue": "Rue", "de": "Du n°", "a": "Au n°", "portes": "Portes"}),
                     hide_index=True)
        (st.warning if fallback else st.success)(card_origin(checks))
        for label, ok in readable_checks(checks):
            st.markdown(f"- {'**Réussi**' if ok else '**Échoué**'} : {label}")

# ---------------------------------------------------------------- étape 4 : validation et export
st.divider()
st.subheader("Étape 4 : valider et exporter")
validator = st.text_input("Validé par (nom du responsable)", help="Responsabilité : la personne qui accepte la proposition")
if validator:
    card_rows = {t: c for t, (c, _, _f) in cards.items()}
    export = polys.assign(
        valide_par=validator, cible=target,
        fiche_titre=[card_rows[int(t)].titre if int(t) in card_rows else None for t in polys.territoire],
        fiche_texte=[card_rows[int(t)].description if int(t) in card_rows else None for t in polys.territoire],
        **{f"version_{k}": v for k, v in VERSIONS.items()})
    export["territoire"] = export.territoire.astype(int) + 1
    a, b, c, d = st.columns(4)
    a.download_button("Contours + fiches (GeoJSON)", export.to_json(), "territoires.geojson", "application/geo+json",
                      on_click=lambda: write_trace("export", valide_par=validator, cible=target, territoires=len(polys),
                                                   fiches=len(cards)))
    b.download_button("Adresses par territoire (CSV)",
                      df.assign(territoire=labels + 1, rue=df.NOM_RUE.map(street_label))
                        [["territoire", "rue", "CIVIQUE_DEBUT", "portes"]
                         + [c for c in ("portes_estimees", "ajoutee") if c in df.columns]].to_csv(index=False),
                      "territoires_adresses.csv", "text/csv")
    d.download_button("Export NW Scheduler (CSV, ZIP)", nws_zip(polys, df, labels, cards, validator, target),
                      "export_nw_scheduler.zip", "application/zip",
                      help="Territoires (contour, titre, fiche) et adresses au format d'import CSV de NW Scheduler",
                      on_click=lambda: write_trace("export_nws", valide_par=validator, cible=target, territoires=len(polys)))
    d.caption("Format d'import documenté de NW Scheduler ; à importer d'abord dans une copie de sauvegarde.")
    if cards:
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
            rows = []
            for t, (card, checks, facts) in sorted(cards.items()):
                geo = polys[polys.territoire == t].geometry.iloc[0].__geo_interface__
                z.writestr(f"territoire_{t + 1:03d}.html",
                           territory_dossier_html(card, checks, facts, territory_addresses(df, labels, t), geo, target,
                                                  validator, VERSIONS))
                rows.append({"territoire": t + 1, "titre": card.titre, "description": card.description,
                             "portes": facts["portes"], "adresses": facts["adresses"], "depart": facts["depart"],
                             "origine": card_origin(checks),
                             **{label: ok for label, ok in readable_checks(checks)}})
            z.writestr("fiches.csv", pd.DataFrame(rows).to_csv(index=False))
        c.download_button(f"Dossiers de terrain ({len(cards)} fiche(s), ZIP)", buffer.getvalue(), "dossiers_terrain.zip",
                          "application/zip", type="primary")
        st.caption("Chaque dossier est une page à ouvrir sur un téléphone ou à imprimer : carte du territoire, fiche, "
                   "rues, adresses, contrôles et nom du validateur.")
    else:
        c.info("Rédigez au moins une fiche (étape 3) pour obtenir les dossiers de terrain.")
else:
    st.info("Indiquez le nom de la personne qui valide la proposition pour activer les téléchargements.")
