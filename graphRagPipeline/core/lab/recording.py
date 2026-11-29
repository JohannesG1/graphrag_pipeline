from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

import numpy as np

from lightRag.models import QueryKeywords


class Embedder(Protocol):
    def batch_encode_queries(self, queries: list[str]) -> list[list[float]]: ...


class MissingRecording(KeyError):
    """Ein Replay-Lauf hat etwas gebraucht, das nicht aufgezeichnet wurde.

    Bewusst ein Fehler und kein Rueckfall auf einen Nullvektor oder eine leere
    Keywordliste: beides liefe durch und wuerde eine andere Konfiguration
    messen als die, die im Zellnamen steht.
    """


class TextVectorStore:
    """Aufgezeichnete Fragevektoren, adressiert ueber den exakten Anfragetext.

    Der Schluessel ist der String, der bei `batch_encode_queries` ankommt -
    also inklusive des `Instruct: ...`-Praefixes. Das macht den Speicher
    unabhaengig davon, welcher Retriever welche Instruktionsvariante nutzt:
    HippoRAG 2 fragt je Anfrage zwei verschiedene Texte an, und
    `passage_instruction=baseline` erzeugt einen dritten. Ein Speicher, der
    nur die rohe Frage kennt, koennte diese Ablation nicht bedienen.
    """

    def __init__(
        self,
        vectors: dict[str, np.ndarray] | None = None,
        *,
        model: str = "",
        dimensions: int = 0,
    ) -> None:
        self._vectors: dict[str, np.ndarray] = dict(vectors or {})
        self.model = model
        self.dimensions = dimensions

    def __len__(self) -> int:
        return len(self._vectors)

    def __contains__(self, text: str) -> bool:
        return text in self._vectors

    def get(self, text: str) -> list[float]:
        try:
            return self._vectors[text].astype(float).tolist()
        except KeyError:
            raise MissingRecording(
                f"no recorded embedding for {text[:120]!r} - run `lab record` "
                "for this question set and cell first"
            ) from None

    def put(self, text: str, vector: list[float]) -> None:
        array = np.asarray(vector, dtype=np.float32)
        if self.dimensions and array.size != self.dimensions:
            raise ValueError(
                f"embedding has {array.size} dimensions, store holds "
                f"{self.dimensions}"
            )
        self.dimensions = self.dimensions or int(array.size)
        self._vectors[text] = array

    def save(self, directory: str | Path) -> Path:
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        texts = sorted(self._vectors)
        matrix = (
            np.stack([self._vectors[text] for text in texts])
            if texts
            else np.zeros((0, self.dimensions or 1), dtype=np.float32)
        )
        np.save(target / "query_vectors.npy", matrix, allow_pickle=False)
        (target / "query_texts.json").write_text(
            json.dumps(
                {
                    "model": self.model,
                    "dimensions": self.dimensions,
                    "texts": texts,
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        return target

    @classmethod
    def load(cls, directory: str | Path) -> "TextVectorStore":
        source = Path(directory)
        payload = json.loads(
            (source / "query_texts.json").read_text(encoding="utf-8")
        )
        matrix = np.load(source / "query_vectors.npy")
        return cls(
            {text: matrix[index] for index, text in enumerate(payload["texts"])},
            model=payload.get("model", ""),
            dimensions=payload.get("dimensions", 0),
        )

    @classmethod
    def load_or_empty(cls, directory: str | Path) -> "TextVectorStore":
        source = Path(directory)
        if (source / "query_texts.json").exists():
            return cls.load(source)
        return cls()


class JsonRecordStore:
    """Aufgezeichnete LLM-Ausgaben, adressiert ueber die Frage.

    Traegt die Keyword-Extraktion von LightRAG/HippoRAG 1/PathRAG und die
    Entitaetserkennung von QASA. Beides ist bei festem Fragenset und festem
    Prompt eine Konstante.
    """

    def __init__(self, records: dict[str, dict] | None = None) -> None:
        self._records: dict[str, dict] = dict(records or {})

    def __len__(self) -> int:
        return len(self._records)

    def get(self, kind: str, question: str) -> dict:
        try:
            return self._records[_record_key(kind, question)]
        except KeyError:
            raise MissingRecording(
                f"no recorded {kind} for {question[:120]!r} - run `lab record` "
                "for this question set first"
            ) from None

    def has(self, kind: str, question: str) -> bool:
        return _record_key(kind, question) in self._records

    def put(self, kind: str, question: str, payload: dict) -> None:
        self._records[_record_key(kind, question)] = payload

    def save(self, directory: str | Path) -> Path:
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        (target / "query_records.json").write_text(
            json.dumps(self._records, indent=2, ensure_ascii=False, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )
        return target

    @classmethod
    def load_or_empty(cls, directory: str | Path) -> "JsonRecordStore":
        path = Path(directory) / "query_records.json"
        if path.exists():
            return cls(json.loads(path.read_text(encoding="utf-8")))
        return cls()


class ReplayEmbedder:
    """Bedient `batch_encode_queries` ausschliesslich aus dem Speicher."""

    def __init__(self, store: TextVectorStore) -> None:
        self.store = store
        self.calls: list[list[str]] = []

    def batch_encode_queries(self, queries: list[str]) -> list[list[float]]:
        self.calls.append(list(queries))
        return [self.store.get(query) for query in queries]


class RecordingEmbedder:
    """Fragt den echten Embedder nur fuer noch unbekannte Texte.

    Ein erneuter `record`-Lauf ueber dasselbe Fragenset kostet damit nichts;
    nur eine neue Instruktionsvariante oder eine neue Frage erzeugt Verkehr.
    """

    def __init__(self, store: TextVectorStore, upstream: Embedder) -> None:
        self.store = store
        self.upstream = upstream
        self.recorded = 0
        self.reused = 0

    def batch_encode_queries(self, queries: list[str]) -> list[list[float]]:
        missing = [query for query in dict.fromkeys(queries) if query not in self.store]
        if missing:
            for text, vector in zip(
                missing, self.upstream.batch_encode_queries(missing)
            ):
                self.store.put(text, vector)
                self.recorded += 1
        self.reused += len(queries) - len(missing)
        return [self.store.get(query) for query in queries]


class ReplayQueryAnalyzer:
    """`QueryAnalyzer` aus dem Aufzeichnungsspeicher."""

    KIND = "keywords"

    def __init__(self, store: JsonRecordStore) -> None:
        self.store = store

    def analyze(self, question: str) -> QueryKeywords:
        return QueryKeywords.model_validate(self.store.get(self.KIND, question))


class RecordingQueryAnalyzer:
    def __init__(self, store: JsonRecordStore, upstream) -> None:
        self.store = store
        self.upstream = upstream
        self.recorded = 0

    def analyze(self, question: str) -> QueryKeywords:
        if not self.store.has(ReplayQueryAnalyzer.KIND, question):
            keywords = self.upstream.analyze(question)
            self.store.put(
                ReplayQueryAnalyzer.KIND, question, keywords.model_dump()
            )
            self.recorded += 1
        return QueryKeywords.model_validate(
            self.store.get(ReplayQueryAnalyzer.KIND, question)
        )


class ReplayEntityExtractor:
    """`QuestionEntityExtractor` aus dem Aufzeichnungsspeicher (QASA).

    Gibt die Eintraege unveraendert zurueck - `QasaRetriever` nimmt sowohl
    blosse Namen aus aelteren Aufzeichnungen als auch die Objekte mit
    `search_hint` an.
    """

    KIND = "question_entities"

    def __init__(self, store: JsonRecordStore) -> None:
        self.store = store

    def extract(self, question: str) -> list:
        return list(self.store.get(self.KIND, question)["entities"])


class RecordingEntityExtractor:
    def __init__(self, store: JsonRecordStore, upstream) -> None:
        self.store = store
        self.upstream = upstream
        self.recorded = 0

    def extract(self, question: str) -> list:
        if not self.store.has(ReplayEntityExtractor.KIND, question):
            self.store.put(
                ReplayEntityExtractor.KIND,
                question,
                {
                    "entities": [
                        _as_record(item) for item in self.upstream.extract(question)
                    ]
                },
            )
            self.recorded += 1
        return list(self.store.get(ReplayEntityExtractor.KIND, question)["entities"])


def _as_record(entity):
    """Der Speicher ist JSON; Pydantic-Objekte muessen als Dict hinein."""
    return entity.model_dump() if hasattr(entity, "model_dump") else entity


def _record_key(kind: str, question: str) -> str:
    return f"{kind}::{question}"
