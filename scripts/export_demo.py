"""Graba ejemplos reales del RAG en demo_traces.json para la demo del portafolio.

Uso, desde la raíz del repo:  python scripts/export_demo.py [--out RUTA]

La revisión manual (eval/revision_dev.csv) se hizo sobre data/processed/respuestas_dev_v1.jsonl
(prompt original). Solo se adjunta el veredicto si la respuesta nueva es idéntica a la revisada;
si cambió, queda como "sin revisar" hasta que se vuelva a revisar a mano.
"""
import argparse
import csv
import json
from datetime import date
from pathlib import Path

from rag.dense import MODEL as EMBEDDINGS, Dense
from rag.generate import MODEL, Rag
from rag.retrieve import load_corpus

# Solo preguntas de dev: tres correctas, una abstención y un fallo conocido.
EXAMPLES = ["pdp-029", "pdp-039", "pdp-019", "pdp-017", "pdp-031"]
REVIEWED_ANSWERS = Path("data/processed/respuestas_dev_v1.jsonl")
REVIEW = Path("eval/revision_dev.csv")


class Recorder:
    """Envuelve el buscador y guarda lo que recuperó, con su similitud coseno."""

    def __init__(self, dense):
        self.dense, self.last = dense, []

    def search(self, query, k=5):
        rows = self.dense.search(query, k=k)
        vector = self.dense.model.encode([f"query: {query}"], normalize_embeddings=True)[0]
        scores = self.dense.vectors @ vector
        self.last = []
        for row in rows:
            best = max(float(s) for i, s in zip(self.dense.owner, scores)
                       if self.dense.rows[i] is row)
            self.last.append((row, best))
        return rows


def read_jsonl(path):
    return {r["id"]: r for r in map(json.loads, filter(None, path.read_text("utf-8").splitlines()))}


def build(searcher, llm=None):
    questions = read_jsonl(Path("eval/eval_set.jsonl"))
    reviewed = read_jsonl(REVIEWED_ANSWERS)
    with REVIEW.open(encoding="utf-8") as f:
        verdicts = {row["id"]: row for row in csv.DictReader(f)}

    recorder = Recorder(searcher)
    rag = Rag(recorder, llm=llm) if llm else Rag(recorder)
    examples = []
    for qid in EXAMPLES:
        q = questions[qid]
        if q["split"] != "dev":
            raise ValueError(f"{qid} no es de dev")
        result = rag.answer(q["pregunta"])
        cited = set(result["citas"])

        review = {"veredicto": "sin revisar", "comentario": ""}
        if qid in verdicts and reviewed.get(qid, {}).get("respuesta") == result["respuesta"]:
            review = {k: verdicts[qid][k] for k in ("veredicto", "comentario")}
        else:
            print(f"AVISO {qid}: la respuesta cambió respecto a la revisada; queda sin revisar")

        examples.append({
            "id": qid,
            "tipo": q["tipo"],
            "pregunta": q["pregunta"],
            "respuesta_esperada": q["respuesta_esperada"],
            "norma_esperada": q["norma"],
            "articulos_esperados": q["articulos"],
            "recuperados": [
                {"norma": r["norma"], "articulo": r["articulo"], "similitud": round(s, 3),
                 "texto": r["texto"], "citado": (r["norma"], r["articulo"]) in cited}
                for r, s in recorder.last
            ],
            "puede_responder": result["puede_responder"],
            "respuesta": result["respuesta"],
            "citas": [{"norma": n, "articulo": a} for n, a in result["citas"]],
            "revision": review,
        })
        print(qid, review["veredicto"], "|", result["respuesta"][:80])

    return {"generado": date.today().isoformat(), "modelo": MODEL, "embeddings": EMBEDDINGS,
            "k": 5, "ejemplos": examples}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="demo_traces.json")
    args = parser.parse_args()
    data = build(Dense(load_corpus()))
    Path(args.out).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", "utf-8")
    print("escrito", args.out)
