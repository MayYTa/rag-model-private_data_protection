from rag.retrieve import BM25, strip_accents, tokenize

ROWS = [
    {"norma": "Ley 29733", "articulo": "14", "texto": "Excepciones al consentimiento previo."},
    {"norma": "DS 016-2024-JUS", "articulo": "69", "texto": "Plazo de ocho días para acceso."},
    {"norma": "DS 016-2024-JUS", "articulo": "36", "texto": "Notificación inmediata de incidentes."},
]


def test_strip_accents_and_tokenize():
    assert strip_accents("protección") == "proteccion"
    assert tokenize("El consentimiento y la protección") == ["consentimiento", "proteccion"]


def test_tokenize_with_stem_reduces_inflections():
    plain = tokenize("notificación")
    stemmed = tokenize("notificación", stem=True)
    assert plain != stemmed
    assert stemmed == tokenize("notificar", stem=True)


def test_bm25_ranks_matching_article_first():
    index = BM25(ROWS)
    results = index.search("plazo acceso", k=2)
    assert len(results) == 2
    assert results[0]["articulo"] == "69"


def test_bm25_with_stem_matches_inflected_query():
    index = BM25(ROWS, stem=True)
    results = index.search("notificar incidentes", k=1)
    assert results[0]["articulo"] == "36"
