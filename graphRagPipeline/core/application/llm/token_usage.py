from __future__ import annotations

import json
import os
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

from pydantic import BaseModel, Field


class TokenUsageRecord(BaseModel):
    """Verbrauch eines einzelnen LLM-Aufrufs samt seines Anlasses."""

    label: str
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    # Wofuer konkret - Entitaets- oder Relationsname und die zugehoerige Id.
    subject: str | None = None
    subject_id: str | None = None


class TokenUsageTotals(BaseModel):
    """Summe ueber alle gesammelten Aufrufe eines Laufs."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


@dataclass(frozen=True)
class _Label:
    label: str
    subject: str | None = None
    subject_id: str | None = None


@dataclass(frozen=True)
class _Scope:
    """Der Indexierungsvorgang, dem ein Aufruf zuzurechnen ist."""

    scope: str
    document: str | None = None
    document_id: str | None = None


# Ein Aufruf ausserhalb jedes `token_usage_label` bleibt zaehlbar, statt zu fehlen.
_UNLABELLED = _Label(label="unlabelled")

_RECORDS: ContextVar[list[TokenUsageRecord] | None] = ContextVar(
    "llm_token_usage_records", default=None
)
_LABEL: ContextVar[_Label] = ContextVar("llm_token_usage_label", default=_UNLABELLED)
_SCOPE: ContextVar[_Scope | None] = ContextVar("llm_token_usage_scope", default=None)

# Neben `application/`, damit der Pfad nicht vom Arbeitsverzeichnis abhaengt.
TOKEN_USAGE_LOG_DIRECTORY = (
    Path(__file__).resolve().parents[2] / "output" / "token_usage"
)


class TokenUsageLog:
    """Haengt jeden Indexierungsaufruf als JSON-Zeile an eine Datei.

    Je Prozessstart entsteht genau eine Datei, benannt nach Startzeit und PID;
    ein neu gestarteter Core mischt seine Zeilen also nicht in den Lauf davor.
    Geschrieben wird sofort und mit `flush`, weil ein Aufbau ueber viele
    Stunden laeuft und ein Abbruch hoechstens die letzte Zeile kosten darf.
    Schreibfehler brechen die Indexierung nie ab - sie werden gezaehlt und
    gemeldet, der naechste Aufruf versucht es erneut."""

    def __init__(self, directory: Path) -> None:
        self._directory = directory
        self._lock = threading.Lock()
        self._handle: Any | None = None
        self._dropped = 0
        self._started = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self._pid = os.getpid()
        self._path = self._name_for(self._pid)

    @property
    def path(self) -> Path:
        return self._path

    @property
    def dropped_lines(self) -> int:
        return self._dropped

    def write(self, payload: dict[str, Any]) -> None:
        with self._lock:
            try:
                handle = self._open()
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
                handle.flush()
            except Exception as error:
                self._note_failure(error)

    def close(self) -> None:
        with self._lock:
            self._close()

    def _name_for(self, pid: int) -> Path:
        return self._directory / f"tokens_{self._started}_pid{pid}.jsonl"

    def _open(self) -> Any:
        # Nach einem fork schreibt das geerbte Protokoll sonst in die Datei des Elternprozesses.
        pid = os.getpid()
        if pid != self._pid:
            self._close()
            self._pid = pid
            self._path = self._name_for(pid)
        if self._handle is None:
            self._directory.mkdir(parents=True, exist_ok=True)
            self._handle = self._path.open("a", encoding="utf-8")
        return self._handle

    def _close(self) -> None:
        handle, self._handle = self._handle, None
        if handle is not None:
            try:
                handle.close()
            except Exception:
                pass

    def _note_failure(self, error: Exception) -> None:
        # Handle verwerfen, damit ein kaputter Deskriptor nicht dauerhaft bleibt.
        self._close()
        self._dropped += 1
        if self._dropped == 1 or self._dropped % 100 == 0:
            print(
                f"[llm] Tokenprotokoll nicht geschrieben "
                f"({self._dropped} Zeilen bisher): {error}",
                flush=True,
            )


_LOG = TokenUsageLog(TOKEN_USAGE_LOG_DIRECTORY)


def token_usage_log() -> TokenUsageLog:
    """Das Protokoll dieses Prozesses; Tests ersetzen es ueber `use_token_usage_log`."""
    return _LOG


@contextmanager
def use_token_usage_log(log: TokenUsageLog) -> Iterator[TokenUsageLog]:
    """Lenkt die Protokollzeilen um - fuer Tests, nicht fuer den Betrieb."""
    global _LOG
    previous = _LOG
    _LOG = log
    try:
        yield log
    finally:
        _LOG = previous


@contextmanager
def collect_token_usage() -> Iterator[list[TokenUsageRecord]]:
    """Sammelt jeden LLM-Aufruf des Blocks, in Aufrufreihenfolge.

    Die Sammlung haengt am Contextvar und damit am Thread, der den Block
    betritt - genau der Zuschnitt einer Indexierungsanfrage."""
    records: list[TokenUsageRecord] = []
    token = _RECORDS.set(records)
    try:
        yield records
    finally:
        _RECORDS.reset(token)


@contextmanager
def token_usage_scope(
    scope: str, *, document: str | None = None, document_id: str | None = None
) -> Iterator[None]:
    """Erklaert jeden LLM-Aufruf des Blocks zu einem Indexierungsaufruf.

    Nur innerhalb eines solchen Blocks entstehen Zeilen im Tokenprotokoll;
    Retrievalverkehr auf demselben Core bleibt damit aus der Datei heraus."""
    if not scope or not scope.strip():
        raise ValueError("scope must be non-empty")
    token = _SCOPE.set(
        _Scope(scope=scope.strip(), document=document, document_id=document_id)
    )
    try:
        yield
    finally:
        _SCOPE.reset(token)


@contextmanager
def token_usage_label(
    label: str, *, subject: str | None = None, subject_id: str | None = None
) -> Iterator[None]:
    """Benennt den Anlass jedes LLM-Aufrufs im umschlossenen Block."""
    if not label or not label.strip():
        raise ValueError("label must be non-empty")
    token = _LABEL.set(
        _Label(label=label.strip(), subject=subject, subject_id=subject_id)
    )
    try:
        yield
    finally:
        _LABEL.reset(token)


def append_token_usage(
    model: str,
    *,
    input_tokens: int | None,
    output_tokens: int | None,
    total_tokens: int | None,
    usage_reported: bool = True,
) -> None:
    """Protokolliert den Aufruf und sammelt ihn, wenn ein Block das verlangt.

    Die Protokollzeile haengt allein am `token_usage_scope` und damit nicht am
    Sammelblock: auch die Indexierer ohne `collect_token_usage` werden erfasst.
    Ein Aufruf ohne gemeldeten `usage`-Block erscheint als Zeile mit
    `usage_reported: false`, damit eine fehlende Meldung von einem
    ausgebliebenen Aufruf unterscheidbar bleibt."""
    scope = _SCOPE.get()
    current = _LABEL.get()
    if scope is not None:
        _LOG.write(
            {
                "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "scope": scope.scope,
                "document": scope.document,
                "document_id": scope.document_id,
                "label": current.label,
                "subject": current.subject,
                "subject_id": current.subject_id,
                "model": model,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
                "usage_reported": usage_reported,
            }
        )
    if not usage_reported:
        return
    records = _RECORDS.get()
    if records is None:
        return
    records.append(
        TokenUsageRecord(
            label=current.label,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            subject=current.subject,
            subject_id=current.subject_id,
        )
    )


def summarize_token_usage(
    records: Sequence[TokenUsageRecord],
) -> TokenUsageTotals:
    """Nicht gemeldete Einzelwerte zaehlen als 0; belastbar ist `calls`."""
    return TokenUsageTotals(
        calls=len(records),
        input_tokens=sum(record.input_tokens or 0 for record in records),
        output_tokens=sum(record.output_tokens or 0 for record in records),
        total_tokens=sum(record.total_tokens or 0 for record in records),
    )
