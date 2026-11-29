from __future__ import annotations

import numpy as np


SCORE_CONVENTIONS = ("neo4j", "raw")
DEFAULT_SCORE_CONVENTION = "neo4j"


def apply_score_convention(cosine: np.ndarray, convention: str) -> np.ndarray:
    """Bildet rohe Kosinuswerte auf die Skala ab, die der Aufrufer erwartet.

    Der Produktionspfad liest seine Scores fast ausschliesslich aus Neo4j -
    ueber `db.index.vector.queryNodes` mit einem Cosine-Index und ueber
    `vector.similarity.cosine`. Beide liefern nicht den rohen Kosinus, sondern
    `(1 + cos) / 2`, also einen Wert in [0, 1], bei dem Orthogonalitaet 0,5
    ergibt. Die reine Python-Fallbackfunktion in `lightRag/storage.py::_cosine`
    klemmt dagegen auf [0, 1] und macht aus Orthogonalitaet 0,0.

    Solange dieselbe Konvention nicht auf beiden Seiten gilt, bedeuten
    Schwellwerte wie `LightRagRetriever.min_vector_score = 0.2` etwas
    voellig anderes, und die min-max-Normierung der Passage-Scores in
    HippoRAG 2 arbeitet auf einer anderen Spreizung. Der Prüfstand nutzt
    deshalb standardmaessig die Neo4j-Konvention.

    Achtung: Die Neo4j-Formel ist aus der Dokumentation uebernommen und noch
    nicht gegen die laufende Datenbank dieses Projekts geprueft - die
    Datenbank war beim Bau des Prüfstands nicht erreichbar. Der
    Konformitaetstest in `test/lab/test_neo4j_conformance.py` klaert das,
    sobald sie wieder laeuft.
    """
    if convention == "neo4j":
        return (1.0 + cosine) * 0.5
    if convention == "raw":
        return np.clip(cosine, 0.0, 1.0)
    raise ValueError(f"score_convention must be one of {SCORE_CONVENTIONS}")


def validate_score_convention(convention: str) -> str:
    if convention not in SCORE_CONVENTIONS:
        raise ValueError(f"score_convention must be one of {SCORE_CONVENTIONS}")
    return convention


def cosine_against_matrix(
    query: np.ndarray, matrix: np.ndarray, norms: np.ndarray
) -> np.ndarray:
    """Kosinus einer Anfrage gegen alle Zeilen - ein Matmul statt einer Schleife.

    Das ist der Grund, warum `InMemoryLightRagStorage` nicht einfach geerbt
    werden kann: dessen `_cosine` rechnet in reinem Python und braucht bei
    50.000 Relationen à 2560 Dimensionen Minuten pro Anfrage.
    """
    query = np.asarray(query, dtype=np.float32)
    query_norm = float(np.linalg.norm(query))
    if query_norm == 0.0 or matrix.shape[0] == 0:
        return np.zeros(matrix.shape[0], dtype=np.float32)
    products = matrix @ query
    denominator = norms * query_norm
    # Zeilen ohne Vektor haben Norm 0 und wuerden sonst NaN erzeugen.
    return np.divide(
        products,
        denominator,
        out=np.zeros_like(products, dtype=np.float32),
        where=denominator > 0.0,
    ).astype(np.float32, copy=False)


def top_k_exact(
    scores: np.ndarray,
    ids: list[str],
    top_k: int,
    min_score: float,
    usable: np.ndarray | None = None,
) -> list[tuple[str, float]]:
    """Repliziert `_rank_hits`: sortiert nach `(-score, id)` und schneidet ab.

    Die ID als zweites Sortierkriterium ist kein Detail - sie macht Gleichstaende
    deterministisch, und genau daran haengt die Vergleichbarkeit zweier Laeufe.
    Ein vollstaendiger Python-Sort ueber alle Kandidaten waere korrekt, aber
    teuer; stattdessen wird per `argpartition` grob vorgeschnitten und der
    Schnitt anschliessend bis einschliesslich aller Werte auf der
    Grenz-Score-Hoehe erweitert.
    """
    if top_k <= 0 or scores.size == 0:
        return []
    eligible = scores >= min_score
    if usable is not None:
        eligible &= usable
    candidate_indices = np.flatnonzero(eligible)
    if candidate_indices.size == 0:
        return []
    if candidate_indices.size > top_k:
        candidate_scores = scores[candidate_indices]
        cut = np.argpartition(-candidate_scores, top_k - 1)[:top_k]
        boundary = float(candidate_scores[cut].min())
        # Alle Gleichstaende auf Grenzhoehe muessen mit in den Python-Sort,
        # sonst entscheidet die numpy-Reihenfolge statt der ID.
        candidate_indices = candidate_indices[candidate_scores >= boundary]
    ranked = sorted(
        ((ids[index], float(scores[index])) for index in candidate_indices),
        key=lambda pair: (-pair[1], pair[0]),
    )
    return ranked[:top_k]
