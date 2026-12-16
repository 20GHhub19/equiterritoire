"""Dossier d'un territoire : une page HTML autonome (lisible sur téléphone, imprimable) qui réunit le résultat des
deux composantes : le territoire calculé par le modèle ML et la fiche rédigée par le modèle de fondation.
C'est le résultat utilisable pour le besoin métier : ce que la personne emporte sur le terrain."""
import html
import json

import pandas as pd

from equiterritoire.assistant import explain_size, street_label

CHECK_LABELS = {
    "rues_citees_existent": "Les rues citées appartiennent au territoire",
    "aucune_rue_hors_territoire": "Aucune rue d'un autre territoire n'est mentionnée",
    "sans_chiffre": "Aucun chiffre écrit par le modèle (les chiffres viennent du code)",
}


def readable_checks(checks: dict) -> list[tuple[str, bool]]:
    """Contrôles automatiques sous une forme lisible : [(libellé, réussi ?)]."""
    return [(label, bool(checks[key])) for key, label in CHECK_LABELS.items() if key in checks]


def card_origin(checks: dict) -> str:
    """D'où vient la fiche affichée : du modèle de fondation, ou de la fiche de secours du code (et pourquoi)."""
    if checks.get("modele_indisponible"):
        return "Fiche de secours du code : modèle de fondation non configuré."
    if "erreur_service" in checks:
        return f"Fiche de secours du code : le service du modèle n'a pas répondu ({checks['erreur_service']})."
    if checks.get("bloquee"):
        return "Fiche de secours du code : la fiche du modèle a échoué à un contrôle et a été bloquée."
    model = checks.get("modele")
    return f"Fiche rédigée par le modèle de fondation{f' ({model})' if model else ''}, puis vérifiée par le code."


def ai_disclosure(checks: dict) -> str:
    """Mention d'IA précise : quelle partie vient de quelle IA (Loi 25 / transparence, cours 11)."""
    secours = checks.get("modele_indisponible") or "erreur_service" in checks or checks.get("bloquee")
    texte = "fiche rédigée par le code (modèle de fondation non utilisé)" if secours else \
        "fiche rédigée par le modèle de fondation, chiffres et rues fournis et vérifiés par le code"
    return ("Découpage proposé par l'apprentissage automatique (K-means pondéré et rééquilibré) ; "
            + texte + ". À vérifier sur le terrain.")


def territory_addresses(df: pd.DataFrame, labels, t: int) -> pd.DataFrame:
    part = df[labels == t]
    notes = pd.Series("", index=part.index)
    if "portes_estimees" in part:
        est = part.portes_estimees.fillna(0).astype(int)
        notes = notes.where(est == 0, "dont " + est.astype(str) + " estimée(s)")
    if "ajoutee" in part:
        notes = notes.where(~part.ajoutee.fillna(False).astype(bool), (notes + " ajoutée").str.strip())
    out = pd.DataFrame({"Rue": part.NOM_RUE.map(street_label), "Numéro": part.CIVIQUE_DEBUT.astype(int),
                        "Portes": part.portes.astype(int), "Remarque": notes,
                        "lat": part.lat, "lon": part.lon})   # lat/lon : pour la carte
    return out.sort_values(["Rue", "Numéro"]).reset_index(drop=True)


def _points(addresses: pd.DataFrame, start: str | None) -> list[dict]:
    """Adresses à dessiner : position, portes, libellé ; le départ est marqué."""
    if addresses is None or not {"lat", "lon"} <= set(addresses.columns):
        return []
    return [{"lon": float(a.lon), "lat": float(a.lat), "portes": int(a.Portes), "adresse": f"{a.Numéro} {a.Rue}",
             "depart": start is not None and f"{a.Numéro} {a.Rue}".lower() == start.lower()}
            for a in addresses.itertuples()]


def polygon_svg(geo: dict, points: list[dict] | None = None, size: int = 300) -> str:
    """Contour du territoire et ses adresses en SVG (taille du point = nombre de portes, chiffre = portes,
    point vert = départ) : la carte reste lisible même sans Internet ou si le visualiseur bloque les scripts."""
    points = points or []
    rings = [geo["coordinates"][0]] if geo["type"] == "Polygon" else [poly[0] for poly in geo["coordinates"]]
    xs = [x for r in rings for x, _ in r] + [p["lon"] for p in points]
    ys = [y for r in rings for _, y in r] + [p["lat"] for p in points]
    w, h = max(xs) - min(xs) or 1e-9, max(ys) - min(ys) or 1e-9
    k = (size - 30) / max(w, h)
    X = lambda x: 15 + (x - min(xs)) * k
    Y = lambda y: 15 + (max(ys) - y) * k
    paths = "".join('<path d="M' + " L".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in r)
                    + ' Z" fill="#C0392B" fill-opacity=".10" stroke="#C0392B" stroke-width="3"/>' for r in rings)
    dots = ""
    for p in sorted(points, key=lambda p: p["depart"]):          # le départ est dessiné en dernier, au-dessus
        r = max(3 + 1.6 * p["portes"] ** 0.5, 6 if p["depart"] else 0)
        color = "#1E8449" if p["depart"] else "#1F4E79"
        dots += (f'<circle cx="{X(p["lon"]):.1f}" cy="{Y(p["lat"]):.1f}" r="{r:.1f}" fill="{color}" fill-opacity=".85" '
                 f'stroke="#fff" stroke-width="1"><title>{html.escape(p["adresse"])} : {p["portes"]} porte(s)</title></circle>'
                 f'<text x="{X(p["lon"]) + r + 1.5:.1f}" y="{Y(p["lat"]) + 3.5:.1f}" font-size="10" fill="{color}" '
                 f'font-weight="{700 if p["depart"] else 400}">{p["portes"]}{" · départ" if p["depart"] else ""}</text>')
    return (f'<svg viewBox="0 0 {size} {size}" width="100%" height="100%" role="img" '
            f'aria-label="Contour du territoire et ses adresses">{paths}{dots}</svg>')


def territory_dossier_html(card, checks: dict, facts: dict, addresses: pd.DataFrame, polygon_geojson: dict,
                           target: int, validator: str | None = None, versions: dict | None = None) -> str:
    e = html.escape
    points = _points(addresses, facts.get("depart"))
    streets = "".join(f"<tr><td>{e(r['rue'])}</td><td>{r['de']} à {r['a']}</td><td>{r['portes']}</td></tr>"
                      for r in facts["rues"])
    rows = "".join(f"<tr><td>{e(a.Rue)}</td><td>{a.Numéro}</td><td>{a.Portes}</td><td>{e(str(getattr(a, 'Remarque', '') or ''))}</td></tr>"
                   for a in addresses.itertuples())
    checks_html = "".join(f"<li><b>{'Réussi' if ok else 'Échoué'}</b> : {e(label)}</li>" for label, ok in readable_checks(checks))
    footer = (f"Validé par : {e(validator)}" if validator else "Non validé : proposition à valider par le responsable des territoires")
    vers = " · ".join(f"{e(k)} {e(str(v))}" for k, v in (versions or {}).items())
    return f"""<!doctype html>
<html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Territoire {facts['territoire'] + 1} – {e(card.titre)}</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
 body {{ font-family: system-ui, -apple-system, "Segoe UI", sans-serif; margin: 0 auto; max-width: 820px; padding: 16px; color: #1f2d3d; }}
 h1 {{ font-size: 1.4rem; margin: 0 0 4px; }} .sub {{ color: #555; margin: 0 0 12px; }}
 .figures {{ display: flex; gap: 8px; flex-wrap: wrap; margin: 10px 0; }}
 .figures div {{ background: #eaf1f8; border-radius: 8px; padding: 8px 12px; }} .figures b {{ display: block; font-size: 1.2rem; }}
 .card {{ border-left: 4px solid #1f4e79; background: #f6f8fa; padding: 10px 14px; margin: 12px 0; font-size: 1.05rem; }}
 #map, #mapsvg {{ height: 320px; border-radius: 8px; margin: 12px 0; }}
 table {{ border-collapse: collapse; width: 100%; font-size: .92rem; margin: 6px 0 14px; }}
 th, td {{ border-bottom: 1px solid #ddd; padding: 4px 6px; text-align: left; }} th {{ background: #1f4e79; color: #fff; }}
 .note {{ font-size: .85rem; color: #555; }} ul {{ padding-left: 18px; }}
 .lbl {{ background: transparent; border: 0; box-shadow: none; padding: 0 0 0 2px; font-size: 11px; font-weight: 600; }}
 .lbl::before {{ display: none; }}
 @media print {{ #map {{ height: 260px; }} }}
</style></head><body>
<p class="sub">Equiterritoire · {e(str(target))} portes visées par territoire</p>
<h1>Territoire {facts['territoire'] + 1} – {e(card.titre)}</h1>
<div class="figures"><div><b>{facts['portes']}</b>portes</div><div><b>{facts['adresses']}</b>adresses</div>
<div><b>{e(facts['depart'])}</b>départ suggéré</div></div>
<div class="card">{e(card.description)}</div>
<p class="note">{e(explain_size(facts, target))}</p>
<div id="mapsvg">{polygon_svg(polygon_geojson, points)}</div><div id="map" style="display:none"></div>
<p class="note">Chaque point est une adresse : sa taille et le chiffre indiquent le nombre de portes ; le point vert est le départ suggéré.</p>
<h2>Rues</h2><table><tr><th>Rue</th><th>Numéros</th><th>Portes</th></tr>{streets}</table>
<h2>Adresses</h2><table><tr><th>Rue</th><th>Numéro</th><th>Portes</th><th>Remarque</th></tr>{rows}</table>
<h2>Contrôles</h2><p class="note">{e(card_origin(checks))}</p><ul>{checks_html}</ul>
<p class="note">{footer}<br>{e(ai_disclosure(checks))} Données ouvertes de la Ville de Montréal.<br>{vers}</p>
<script>
 const zone = {json.dumps(polygon_geojson)};
 const points = {json.dumps(points, ensure_ascii=False)};
 // Fond de carte OpenStreetMap seulement si la page est servie par un site (http/https) : ouverte comme
 // fichier, elle n'a pas de site d'origine et les serveurs de tuiles la refusent (OpenStreetMap bloque, CARTO
 // exige une clé). Dans ce cas, et sans Internet, le dessin SVG (contour + adresses) reste affiché.
 if (window.L && location.protocol.startsWith('http')) {{
 const box = document.getElementById('map'), drawing = document.getElementById('mapsvg');
 box.style.display = 'block'; drawing.style.display = 'none';
 const map = L.map('map');
 let ok = 0, errors = 0;
 L.tileLayer('https://tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{maxZoom: 19, attribution: '© OpenStreetMap contributors'}})
   .on('tileload', () => ok++)
   .on('tileerror', () => {{ if (++errors >= 4 && ok === 0) {{ box.style.display = 'none'; drawing.style.display = 'block'; }} }})
   .addTo(map);
 const layer = L.geoJSON(zone, {{style: {{color: '#C0392B', weight: 3, fillOpacity: .15}}}});
 map.fitBounds(layer.getBounds(), {{padding: [15, 15]}});   // la vue doit exister avant d'ajouter des formes
 layer.addTo(map);
 points.forEach(p => L.circleMarker([p.lat, p.lon], {{radius: 3 + 1.6 * Math.sqrt(p.portes),
   color: '#fff', weight: 1, fillColor: p.depart ? '#1E8449' : '#1F4E79', fillOpacity: .85}})
   .bindTooltip(String(p.portes) + (p.depart ? ' · départ' : ''), {{permanent: true, direction: 'right', className: 'lbl'}})
   .bindPopup(p.adresse + ' : ' + p.portes + ' porte(s)' + (p.depart ? ' – départ' : '')).addTo(map));
 }}
</script>
</body></html>"""
