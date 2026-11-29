from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path


logger = logging.getLogger(__name__)


class SourceCache:
    """Persist source mappings only for an unchanged database snapshot.

    JSON avoids executable cache payloads; atomic replacement keeps concurrent
    processes and interrupted writes from exposing an incomplete file.
    """

    VERSION = 1

    def __init__(self, path: Path):
        self.path = path

    def load(self, token: tuple[str, ...]) -> dict[str, list[str]] | None:
        try:
            with self.path.open(encoding="utf-8") as stream:
                payload = json.load(stream)
            if not isinstance(payload, dict):
                return None
            if payload.get("version") != self.VERSION or payload.get("token") != list(token):
                return None
            sources = payload.get("sources")
            if not isinstance(sources, dict) or any(
                not isinstance(ids, list) or not all(isinstance(item, str) for item in ids)
                for ids in sources.values()
            ):
                return None
            return sources
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            logger.warning("Source cache could not be read; fetching Neo4j sources")
            return None

    def save(self, token: tuple[str, ...], sources: dict[str, list[str]]) -> None:
        temporary = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.path.parent,
                prefix=self.path.name, suffix=".tmp", delete=False,
            ) as stream:
                temporary = Path(stream.name)
                json.dump(
                    {"version": self.VERSION, "token": list(token), "sources": sources},
                    stream, separators=(",", ":"),
                )
            os.replace(temporary, self.path)
        except OSError:
            logger.warning("Source cache could not be saved; keeping the in-memory cache")
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    logger.warning("Temporary source cache could not be removed")

    def clear(self) -> None:
        try:
            self.path.unlink(missing_ok=True)
        except OSError:
            logger.warning("Source cache could not be removed")
