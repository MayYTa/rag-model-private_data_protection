from rag.dense import Hybrid, chunks


class FakeSearcher:
    def __init__(self, results: list[dict]):
        self.results = results

    def search(self, query: str, k: int = 5) -> list[dict]:
        return self.results[:k]


def test_chunks_short_text_returns_single_chunk():
    text = " ".join(f"w{i}" for i in range(40))
    assert chunks(text, size=220, overlap=40) == [text]


def test_chunks_exact_window_returns_single_chunk():
    text = " ".join(f"w{i}" for i in range(220))
    result = chunks(text, size=220, overlap=40)
    assert len(result) == 1
    assert result[0] == text


def test_chunks_long_text_overlaps_windows():
    text = " ".join(f"w{i}" for i in range(250))
    result = chunks(text, size=220, overlap=40)
    assert len(result) == 2
    assert result[0].split()[180:] == result[1].split()[:40]
    assert result[1].split()[-1] == "w249"


def test_hybrid_rrf_boosts_shared_documents():
    a = {"norma": "Ley 29733", "articulo": "1", "texto": "a"}
    b = {"norma": "Ley 29733", "articulo": "2", "texto": "b"}
    c = {"norma": "DS 016-2024-JUS", "articulo": "3", "texto": "c"}
    s1 = FakeSearcher([a, b])
    s2 = FakeSearcher([b, c])
    results = Hybrid([a, b, c], [s1, s2]).search("consulta", k=2)
    assert results[0]["articulo"] == "2"
    assert len(results) == 2
