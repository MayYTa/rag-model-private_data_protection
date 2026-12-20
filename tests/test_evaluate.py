from rag.evaluate import first_hit
from rag.evaluate_answers import cites_gold

RESULTS = [
    {"norma": "Ley 29733", "articulo": "10", "texto": "x"},
    {"norma": "DS 016-2024-JUS", "articulo": "69", "texto": "y"},
]


def test_first_hit_matches_norma_prefix_and_base_article():
    gold = {"norma": "DS 016-2024-JUS (Reglamento)", "articulos": ["69.1", "III.8"]}
    assert first_hit(RESULTS, gold) == 2


def test_first_hit_returns_none_when_missing():
    gold = {"norma": "Ley 29733", "articulos": ["99"]}
    assert first_hit(RESULTS, gold) is None


def test_cites_gold_matches_expected_norma_and_article():
    gold = {"norma": "DS 016-2024-JUS (Reglamento)", "articulos": ["69.2"]}
    assert cites_gold({"citas": [("DS 016-2024-JUS", "69")]}, gold) is True
    assert cites_gold({"citas": [("Ley 29733", "69")]}, gold) is False
    assert cites_gold({"citas": [("DS 016-2024-JUS", "10")]}, gold) is False
