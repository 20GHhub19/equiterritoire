"""Rééquilibrage : la bordure part d'abord, et jamais vers un voisin trop loin (défaut corrigé le 25 novembre)."""
import numpy as np
import pandas as pd

from equiterritoire.clustering import rebalance


def test_border_building_moves_first():
    # Territoire 0 : 5 bâtiments sur une rue (30 portes, trop chargé pour une cible de 21) ; territoire 1 plus loin.
    df = pd.DataFrame({"x": [0, 25, 50, 75, 100, 200, 225, 250], "y": [0] * 8, "portes": [6, 6, 6, 6, 6, 4, 4, 4]})
    labels = rebalance(df, np.array([0, 0, 0, 0, 0, 1, 1, 1]), target=21)
    assert list(labels) == [0, 0, 0, 0, 1, 1, 1, 1]          # c'est E (x = 100 m, en bordure) qui change, pas A


def test_no_move_to_a_distant_neighbour():
    # Le seul voisin est à 1 km : déplacer un bâtiment créerait un territoire éclaté, donc rien ne bouge.
    df = pd.DataFrame({"x": [0, 25, 50, 1000], "y": [0] * 4, "portes": [20, 20, 20, 2]})
    labels = rebalance(df, np.array([0, 0, 0, 1]), target=30)
    assert list(labels) == [0, 0, 0, 1]
