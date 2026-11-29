"""Typed-edge indexing on the shared LightRAG graph."""

__all__ = ["TypedIndexer"]


def __getattr__(name: str):
    if name == "TypedIndexer":
        from .typedIndexing import TypedIndexer

        return TypedIndexer
    raise AttributeError(name)
