from __future__ import annotations

import re

from .ingestion import TECHNICAL
from .models import KeywordOptions, KeywordTerm


def detect_terms(question: str, options: KeywordOptions, resources=()) -> tuple[list[KeywordTerm], str]:
    if options.mode == "off":
        return [], "disabled"
    terms = list(options.terms)
    reason = "explicit" if terms else "no_terms"
    for match in re.finditer(r'[`"]([^`"\n]{1,200})[`"]|„([^“\n]{1,200})“', question):
        value = match[1] or match[2]
        terms.append(KeywordTerm(text=value, match="phrase_exact" if " " in value else "identifier_exact"))
        reason = "quoted"
    for match in TECHNICAL.finditer(question):
        terms.append(KeywordTerm(text=match[0]))
        if reason == "no_terms":
            reason = "technical_identifier"
    if options.mode == "on":
        for resource in resources:
            name = resource.name
            if len(name) > 2 and literal_spans(question, KeywordTerm(text=name, match="token_exact")):
                terms.append(KeywordTerm(text=name, match="phrase_exact" if " " in name else "token_exact"))
                if reason == "no_terms":
                    reason = "registered_label"
    unique = {(term.text, term.match): term for term in terms}
    return list(unique.values())[:12], reason


def literal_spans(text: str, term: KeywordTerm) -> list[tuple[int, int]]:
    value = term.text
    flags = 0
    if term.match == "normalized_match":
        pattern = r"\s+".join(re.escape(word) for word in value.split())
        flags = re.I
    else:
        pattern = re.escape(value)
    boundary = r"\w./-" if term.match == "identifier_exact" else r"\w"
    if value and (value[0].isalnum() or value[0] == "_"):
        pattern = f"(?<![{boundary}])" + pattern
    if value and (value[-1].isalnum() or value[-1] == "_"):
        pattern += f"(?![{boundary}])"
    return [(match.start(), match.end()) for match in re.finditer(pattern, text, flags)]


def keyword_candidates(store, snapshot: str, terms: list[KeywordTerm], limit: int, allowed_sources=None):
    hits, matched, spans, truncated = [], {}, {}, False
    for term in terms:
        after, examined, found = "", 0, 0
        while examined < max(500, limit * 10):
            if term.match == "normalized_match":
                batch = store.list_items(snapshot, "block", after=after, limit=100)
            else:
                batch = store.exact_candidates(snapshot, term.text, after, 100)
            if not batch:
                break
            examined += len(batch)
            for block in batch:
                if allowed_sources is not None and block["source_id"] not in allowed_sources:
                    continue
                locations = literal_spans(block["text"], term)
                if locations:
                    id_ = block["id"]
                    hits.append((id_, 1.0))
                    matched.setdefault(id_, []).append(term.text)
                    spans.setdefault(id_, []).extend({"term": term.text, "match": term.match, "start": start, "end": end} for start, end in locations[:10])
                    found += 1
            after = batch[-1]["id"]
            if found >= limit or len(batch) < 100:
                truncated |= found > limit or len(batch) == 100
                break
        else:
            truncated = True
    return list(dict(hits).items()), matched, spans, truncated
