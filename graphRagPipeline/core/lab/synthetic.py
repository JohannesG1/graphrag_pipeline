from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from lightRag.models import (
    LightRagChunk,
    LightRagDocument,
    LightRagEntity,
    LightRagRelation,
)

from .snapshot import GraphSnapshot, build_snapshot


@dataclass(frozen=True)
class SyntheticQuestion:
    question: str
    answer: str
    gold_titles: list[str]
    type: str


# Ein Miniaturkorpus im Zuschnitt von HotpotQA-distractor: je Frage zwei
# Gold-Absaetze, die ueber eine gemeinsame Entitaet verbunden sind, plus
# thematisch benachbarte Distraktoren.
_TOPICS = ("astronomie", "musik", "geografie", "biologie")

_ARTICLES = [
    ("Cassini-Sonde", "astronomie",
     "Die Cassini-Sonde erreichte 1997 nach ihrem Start den Saturn und "
     "untersuchte dessen Ringsystem. Sie wurde von Giovanni Cassini "
     "benannt.", ["Cassini-Sonde", "Saturn", "Giovanni Cassini"]),
    ("Saturn", "astronomie",
     "Saturn ist der sechste Planet des Sonnensystems und traegt ein "
     "ausgepraegtes Ringsystem. Sein groesster Mond heisst Titan.",
     ["Saturn", "Titan", "Sonnensystem"]),
    ("Titan (Mond)", "astronomie",
     "Titan ist der groesste Mond des Saturn und besitzt eine dichte "
     "Stickstoffatmosphaere.", ["Titan", "Saturn"]),
    ("Giovanni Cassini", "astronomie",
     "Giovanni Cassini war ein italienisch-franzoesischer Astronom, der "
     "vier Saturnmonde entdeckte.", ["Giovanni Cassini", "Saturn"]),
    ("Voyager 2", "astronomie",
     "Voyager 2 passierte Saturn 1981 und lieferte Aufnahmen des "
     "Ringsystems.", ["Voyager 2", "Saturn"]),
    ("Clara Schumann", "musik",
     "Clara Schumann war eine deutsche Pianistin und Komponistin und mit "
     "Robert Schumann verheiratet.", ["Clara Schumann", "Robert Schumann"]),
    ("Robert Schumann", "musik",
     "Robert Schumann komponierte die Rheinische Sinfonie und lebte in "
     "Duesseldorf.", ["Robert Schumann", "Rheinische Sinfonie", "Duesseldorf"]),
    ("Rheinische Sinfonie", "musik",
     "Die Rheinische Sinfonie ist Robert Schumanns dritte Sinfonie und "
     "wurde 1850 vollendet.", ["Rheinische Sinfonie", "Robert Schumann"]),
    ("Johannes Brahms", "musik",
     "Johannes Brahms war ein enger Freund von Clara Schumann und wirkte "
     "in Wien.", ["Johannes Brahms", "Clara Schumann", "Wien"]),
    ("Duesseldorf", "geografie",
     "Duesseldorf liegt am Rhein und ist die Landeshauptstadt von "
     "Nordrhein-Westfalen.", ["Duesseldorf", "Rhein"]),
    ("Rhein", "geografie",
     "Der Rhein entspringt in den Alpen und muendet in die Nordsee.",
     ["Rhein", "Alpen", "Nordsee"]),
    ("Alpen", "geografie",
     "Die Alpen sind das hoechste Gebirge Mitteleuropas und Quellgebiet "
     "des Rheins.", ["Alpen", "Rhein"]),
    ("Wien", "geografie",
     "Wien ist die Hauptstadt Oesterreichs und liegt an der Donau.",
     ["Wien", "Donau"]),
    ("Stickstoff", "biologie",
     "Stickstoff ist ein Hauptbestandteil der Erdatmosphaere und fuer "
     "Aminosaeuren notwendig.", ["Stickstoff", "Erdatmosphaere"]),
    ("Erdatmosphaere", "biologie",
     "Die Erdatmosphaere besteht ueberwiegend aus Stickstoff und "
     "Sauerstoff.", ["Erdatmosphaere", "Stickstoff", "Sauerstoff"]),
    ("Sauerstoff", "biologie",
     "Sauerstoff entsteht in der Photosynthese und ist fuer die Atmung "
     "notwendig.", ["Sauerstoff", "Photosynthese"]),
]

# Alias-Paare fuer dieselbe Sache. Sie sind der Grund, warum
# `search_entities` gleichnamige Treffer kollabieren muss - ohne den Schritt
# belegen Dubletten mehrere Plaetze der Top-k.
_ALIASES = {
    "Titan": "titan",
    "titan": "titan",
    "Saturn": "saturn",
    "SATURN": "saturn",
}

_QUESTIONS = [
    SyntheticQuestion(
        "Welcher Astronom gab der Sonde ihren Namen, die den Saturn erforschte?",
        "Giovanni Cassini",
        ["Cassini-Sonde", "Giovanni Cassini"],
        "bridge",
    ),
    SyntheticQuestion(
        "Wie heisst der groesste Mond des Planeten mit dem Ringsystem?",
        "Titan",
        ["Saturn", "Titan (Mond)"],
        "bridge",
    ),
    SyntheticQuestion(
        "In welcher Stadt lebte der Komponist der Rheinischen Sinfonie?",
        "Duesseldorf",
        ["Rheinische Sinfonie", "Robert Schumann"],
        "bridge",
    ),
    SyntheticQuestion(
        "An welchem Fluss liegt die Landeshauptstadt von Nordrhein-Westfalen?",
        "Rhein",
        ["Duesseldorf", "Rhein"],
        "bridge",
    ),
    SyntheticQuestion(
        "Liegen Wien und Duesseldorf am selben Fluss?",
        "nein",
        ["Wien", "Duesseldorf"],
        "comparison",
    ),
    SyntheticQuestion(
        "Welches Gas dominiert sowohl die Erdatmosphaere als auch die "
        "Atmosphaere des Titan?",
        "Stickstoff",
        ["Erdatmosphaere", "Titan (Mond)"],
        "comparison",
    ),
]


def build_synthetic_snapshot(
    *,
    dimensions: int = 64,
    vector_dtype: str = "float32",
    score_convention: str = "neo4j",
    exclude_titles: tuple[str, ...] = (),
) -> tuple[GraphSnapshot, list[SyntheticQuestion]]:
    """Deterministischer Miniaturindex fuer Tests und den ersten Durchstich.

    Ersetzt keinen echten Export - er dient dazu, den Prüfstand ohne
    Datenbank lauffaehig zu halten und die Semantik der Storage-Methoden zu
    pruefen. Die Vektoren sind aus Thema plus Textrauschen konstruiert, also
    reproduzierbar und mit einer brauchbaren Nachbarschaftsstruktur.

    `exclude_titles` laesst Artikel weg und erzeugt damit einen zweiten,
    aermeren Korpus aus derselben Quelle. Das ist der Miniaturfall eines
    Indexierungsvergleichs: gleiches Backend, gleiches Fragenset, zwei
    Snapshots - und die Fragen, deren Gold-Artikel fehlt, fallen aus der
    Abdeckung statt still Recall 0 beizusteuern.
    """
    excluded = set(exclude_titles)
    documents: list[LightRagDocument] = []
    chunks: list[LightRagChunk] = []
    entity_sources: dict[str, list[str]] = {}
    entity_topic: dict[str, str] = {}

    for position, (title, topic, text, entity_names) in enumerate(_ARTICLES):
        if title in excluded:
            continue
        document_id = f"lr-doc-{_slug(title)}"
        chunk_id = f"lr-chunk-{_slug(title)}"
        documents.append(
            LightRagDocument(
                id=document_id,
                name=title,
                content_hash=_digest(text),
                content_summary=text[:60],
                content_length=len(text),
                created_at="2026-08-24T00:00:00+00:00",
            )
        )
        chunks.append(
            LightRagChunk(
                id=chunk_id,
                document_id=document_id,
                document_name=title,
                position=0,
                text=text,
                embedding=_vector(f"{title}\n{text}", topic, dimensions).tolist(),
            )
        )
        for name in entity_names:
            entity_sources.setdefault(name, []).append(chunk_id)
            entity_topic.setdefault(name, topic)

    entities = [
        LightRagEntity(
            id=f"lr-ent-{_slug(name)}",
            name=name,
            description=f"{name} kommt in {len(source_ids)} Absaetzen vor.",
            source_chunk_ids=source_ids,
            embedding=_vector(
                f"entity::{_ALIASES.get(name, name.casefold())}",
                entity_topic[name],
                dimensions,
            ).tolist(),
        )
        for name, source_ids in entity_sources.items()
    ]
    entity_by_name = {entity.name: entity for entity in entities}

    relations: list[LightRagRelation] = []
    for title, topic, _text, entity_names in _ARTICLES:
        if title in excluded:
            continue
        chunk_id = f"lr-chunk-{_slug(title)}"
        for index in range(len(entity_names) - 1):
            source = entity_by_name[entity_names[index]]
            target = entity_by_name[entity_names[index + 1]]
            relation_id = f"lr-rel-{_slug(source.name)}--{_slug(target.name)}"
            existing = next(
                (item for item in relations if item.id == relation_id), None
            )
            if existing is not None:
                if chunk_id not in existing.source_chunk_ids:
                    existing.source_chunk_ids.append(chunk_id)
                    existing.mention_count += 1
                    existing.weight = float(len(existing.source_chunk_ids))
                continue
            triple = f"{source.name} | steht in Beziehung zu | {target.name}"
            relations.append(
                LightRagRelation(
                    id=relation_id,
                    source_entity_id=source.id,
                    target_entity_id=target.id,
                    source_name=source.name,
                    target_name=target.name,
                    description=f"{source.name} steht in Beziehung zu {target.name}.",
                    keywords=[source.name.casefold(), target.name.casefold()],
                    weight=1.0,
                    mention_count=1,
                    source_chunk_ids=[chunk_id],
                    embedding=_vector(
                        f"relation::{triple}", topic, dimensions
                    ).tolist(),
                    triple_embedding=_vector(
                        f"triple::{triple}", topic, dimensions
                    ).tolist(),
                )
            )

    snapshot = build_snapshot(
        documents,
        chunks,
        entities,
        relations,
        embedding_dimensions=dimensions,
        vector_dtype=vector_dtype,
        score_convention=score_convention,
        source="synthetic",
        notes=(
            "Deterministischer Miniaturkorpus aus lab/synthetic.py. Kein "
            "Ersatz fuer einen Neo4j-Export - nur fuer Tests und Durchstich."
        ),
    )
    return snapshot, list(_QUESTIONS)


def embed_question(
    question: str, topic: str, dimensions: int = 64
) -> list[float]:
    """Fragevektor in derselben Geometrie wie der synthetische Korpus."""
    return _vector(f"{question}", topic, dimensions).tolist()


def _vector(text: str, topic: str, dimensions: int) -> np.ndarray:
    """Themenvektor plus textabhaengiges Rauschen, L2-normiert.

    Der Themenanteil sorgt dafuer, dass thematisch verwandte Eintraege
    tatsaechlich naeher beieinander liegen - ohne ihn waeren alle Kosinuswerte
    zufaellig um null verteilt und jede Rangfolge waere bedeutungslos.
    """
    topic_vector = _seeded(f"topic::{topic}", dimensions)
    noise = _seeded(text, dimensions)
    combined = 0.75 * topic_vector + 0.25 * noise
    return combined / np.linalg.norm(combined)


def _seeded(text: str, dimensions: int) -> np.ndarray:
    seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")
    generator = np.random.default_rng(seed)
    vector = generator.normal(size=dimensions).astype(np.float32)
    return vector / np.linalg.norm(vector)


def _slug(value: str) -> str:
    keep = [char if char.isalnum() else "-" for char in value.casefold()]
    return "".join(keep).strip("-")


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# Thema je Frage des Miniatursets - der Fragevektor muss in derselben
# Geometrie liegen wie der Korpus, sonst trifft die Suche nichts.
_QUESTION_TOPICS = {
    _QUESTIONS[0].question: "astronomie",
    _QUESTIONS[1].question: "astronomie",
    _QUESTIONS[2].question: "musik",
    _QUESTIONS[3].question: "geografie",
    _QUESTIONS[4].question: "geografie",
    _QUESTIONS[5].question: "biologie",
}


class SyntheticQueryEmbedder:
    """Fragevektoren fuer den Miniaturkorpus, tolerant gegen Instruktionen.

    HippoRAG 2 haengt der Frage ein `Instruct: ...`-Praefix an und fragt je
    Anfrage zwei verschiedene Texte an. Der Embedder sucht deshalb die
    enthaltene Frage im Text statt auf exakte Gleichheit zu bestehen -
    andernfalls scheiterte jeder Durchstich an der Instruktionsvariante.

    Ersetzt keinen echten Embedder; er macht den Prüfstand ohne Netz
    lauffaehig.
    """

    def __init__(self, dimensions: int = 64) -> None:
        self.dimensions = dimensions
        self.calls: list[list[str]] = []

    def batch_encode_queries(self, queries: list[str]) -> list[list[float]]:
        self.calls.append(list(queries))
        return [self._encode(query) for query in queries]

    def _encode(self, text: str) -> list[float]:
        topic = "astronomie"
        for question, question_topic in _QUESTION_TOPICS.items():
            if question in text:
                topic = question_topic
                break
        return embed_question(text, topic, self.dimensions)
