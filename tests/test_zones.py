"""Phase 3 : zones officielles (arrondissements, villes liées) reconnues par leur nom, même approximatif."""
import geopandas as gpd
from shapely.geometry import box

from equiterritoire.zones import list_zones, match_zone, slug, zone_geometry

NAMES = ["Rosemont–La Petite-Patrie", "Ahuntsic-Cartierville", "Villeray–Saint-Michel–Parc-Extension", "Mont-Royal",
         "Le Plateau-Mont-Royal"]


def test_match_zone_tolerates_partial_names_and_accents():
    assert match_zone("rosemont", NAMES) == "Rosemont–La Petite-Patrie"
    assert match_zone("Ahuntsic", NAMES) == "Ahuntsic-Cartierville"
    assert match_zone("villeray", NAMES) == "Villeray–Saint-Michel–Parc-Extension"
    assert match_zone("Mont-Royal", NAMES) == "Mont-Royal"            # la ville liée, pas le Plateau
    assert match_zone("Atlantide", NAMES) is None
    assert slug("Rosemont–La Petite-Patrie") == "rosemont-la-petite-patrie"


def test_zone_geometry_reads_official_file(tmp_path):
    path = tmp_path / "limites.geojson"
    gpd.GeoDataFrame({"NOM": ["Test-Nord", "Test-Sud"], "TYPE": ["Arrondissement", "Ville liée"]},
                     geometry=[box(0, 1, 1, 2), box(0, 0, 1, 1)], crs="EPSG:4326").to_file(path, driver="GeoJSON")
    name, geom = zone_geometry("sud", path)
    assert name == "Test-Sud" and geom.bounds == (0.0, 0.0, 1.0, 1.0)
    assert list_zones(path) == [("Test-Nord", "Arrondissement"), ("Test-Sud", "Ville liée")]
