"""Schema-strenge Indexierung: nur typisierte Kanten, kein RELATED, keine Assertions."""

__all__ = ["StrictTypedIndexer"]


def __getattr__(name: str):
    if name == "StrictTypedIndexer":
        from .indexing import StrictTypedIndexer

        return StrictTypedIndexer
    raise AttributeError(name)
