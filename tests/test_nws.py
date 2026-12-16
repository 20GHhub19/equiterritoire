"""Export NW Scheduler : contour au bon format, territoires et adresses rattachés par numéro."""
import io
import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import MultiPolygon, Polygon

from equiterritoire.assistant import TerritoryCard
from equiterritoire.nws import nws_addresses, nws_boundary, nws_zip

SQUARE = Polygon([(-73.62, 45.54), (-73.61, 45.54), (-73.61, 45.55), (-73.62, 45.55)])
DF = pd.DataFrame({"NOM_RUE": ["Rue Jarry Est", "Rue Drolet (MTL)"], "CIVIQUE_DEBUT": [500, 7100], "portes": [1, 6],
                   "lat": [45.545, 45.546], "lon": [-73.615, -73.616]})
POLYS = gpd.GeoDataFrame({"territoire": [0, 1], "portes": [1, 6], "adresses": [1, 1]},
                         geometry=[SQUARE, MultiPolygon([SQUARE, Polygon([(0, 0), (0.0001, 0), (0, 0.0001)])])],
                         crs="EPSG:4326")


def test_boundary_is_single_closed_shape_longitude_first():
    b = nws_boundary(POLYS.geometry.iloc[1])           # multipolygone : seule la plus grande forme est gardée
    points = b[1:-1].split("],[")
    assert points[0] == points[-1] and points[0].startswith("-73.6") and b.count("[") == len(points)


def test_addresses_use_territory_number_and_clean_street():
    out = nws_addresses(DF, np.array([0, 1]))
    assert list(out.TerritoryNumber) == [1, 2] and "Rue Drolet" in set(out.Street)
    assert list(out.Notes) == ["1 logement", "6 logements"]


def test_zip_contains_both_csv_with_card_title_and_readme():
    card = TerritoryCard(titre="Secteur Jarry", description="Partir de Jarry.", rues_citees=["Rue Jarry Est"])
    z = zipfile.ZipFile(io.BytesIO(nws_zip(POLYS, DF, np.array([0, 1]), {0: (card, {}, {})}, "Marie", 80)))
    assert set(z.namelist()) == {"nws_territoires.csv", "nws_adresses.csv", "LISEZMOI.txt"}
    territories = pd.read_csv(io.BytesIO(z.read("nws_territoires.csv")), encoding="utf-8-sig")
    assert list(territories.columns) == ["Category", "Number", "Area", "Type", "CustomNotes1", "CustomNotes2", "Boundary"]
    assert territories.Area[0] == "Secteur Jarry" and territories.Type[0] == "InPerson" and "Marie" in territories.CustomNotes2[0]
