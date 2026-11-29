from __future__ import annotations

import copy
import json
import math
import re
import threading
import time
from typing import Any

from .models import IndexJob, Publication, stable_id


class ConflictError(ValueError):
    pass


class MissingError(LookupError):
    pass


def merge_item(old: dict | None, new: dict) -> dict:
    result = dict(new)
    if old:
        for key in ("evidence_ids", "aliases", "types"):
            if key in result:
                result[key] = list(dict.fromkeys([*old.get(key, []), *result[key]]))
        if "complete" in result:
            result["complete"] = old.get("complete", False) and result["complete"]
    return result


class MemoryStore:
    """Reference storage with the same fencing and publication contract as Neo4j."""

    def __init__(self, clock=time.time):
        self.records: dict[tuple[str, str], dict] = {}
        self.items: dict[tuple[str, str, str], dict] = {}
        self.active: dict[str, str] = {}
        self.clock = clock
        self.lock = threading.RLock()

    def initialize(self):
        pass

    def put(self, kind: str, id_: str, data: dict):
        with self.lock:
            self.records.setdefault((kind, id_), copy.deepcopy(data))

    def get(self, kind: str, id_: str) -> dict:
        with self.lock:
            value = self.records.get((kind, id_))
            if value is None:
                raise MissingError(f"Unknown {kind}: {id_}")
            return copy.deepcopy(value)

    def pending_jobs(self) -> list[str]:
        with self.lock:
            return [id_ for (kind, id_), data in self.records.items() if kind == "job" and (data["state"] == "pending" or data["state"] == "running" and data["lease_until"] < self.clock())][:10]

    def claim(self, id_: str, seconds: int = 300) -> IndexJob | None:
        with self.lock:
            data = self.get("job", id_)
            if data["state"] not in ("pending", "running") or data["state"] == "running" and data["lease_until"] >= self.clock():
                return None
            data.update(state="running", epoch=data["epoch"] + 1, lease_until=self.clock() + seconds)
            self.records["job", id_] = data
            return IndexJob.model_validate(data)

    def _guard(self, id_: str, epoch: int):
        job = self.records["job", id_]
        if job["state"] != "running" or job["epoch"] != epoch or job["lease_until"] < self.clock():
            raise ConflictError("Index job lease is no longer owned")

    def checkpoint(self, job: IndexJob, seconds: int = 300):
        with self.lock:
            self._guard(job.id, job.epoch)
            job.lease_until = self.clock() + seconds
            self.records["job", job.id] = job.model_dump()

    def renew(self, job: IndexJob, seconds: int = 300):
        with self.lock:
            self._guard(job.id, job.epoch)
            self.records["job", job.id]["lease_until"] = self.clock() + seconds

    def transition(self, id_: str, state: str):
        with self.lock:
            data = self.get("job", id_)
            if state == "pending" and data["state"] not in ("failed", "cancelled"):
                raise ConflictError("Only failed or cancelled jobs can be retried")
            if state == "cancelled" and data["state"] == "succeeded":
                raise ConflictError("Completed jobs cannot be cancelled")
            data.update(state=state, error=None, epoch=data["epoch"] + 1)
            self.records["job", id_] = data

    def write_items(self, job: IndexJob, kind: str, items: list[dict]):
        with self.lock:
            self._guard(job.id, job.epoch)
            for item in items:
                key = (job.id, kind, item["id"])
                self.items[key] = copy.deepcopy(merge_item(self.items.get(key), item))

    def list_items(self, snapshot: str, kind: str, *, ids=None, owner=None, subject=None, object_id=None, after="", limit=1000) -> list[dict]:
        with self.lock:
            result = [copy.deepcopy(value) for (snap, type_, id_), value in self.items.items() if snap == snapshot and type_ == kind and id_ > after and (ids is None or id_ in ids) and (owner is None or value.get("owner_id") == owner) and (subject is None or value.get("subject") == subject) and (object_id is None or value.get("object", {}).get("kind") == "resource" and value["object"]["value"] == object_id)]
            return sorted(result, key=lambda item: item["id"])[:limit]

    def count(self, snapshot: str, kind: str) -> int:
        return sum(snap == snapshot and type_ == kind for snap, type_, _ in self.items)

    def find_resources(self, snapshot, question, names, release, limit=1001):
        values = [item for (snap, kind, _), item in self.items.items() if snap == snapshot and kind == "resource" and (release is None or item.get("release") == release or item.get("authority") == "ontology") and (item["name"] in names or len(item["name"]) > 2 and item["name"].lower() in question.lower())]
        return sorted(copy.deepcopy(values), key=lambda item: item["id"])[:limit]

    def search(self, snapshot: str, text: str, limit: int, allowed_sources=None) -> list[tuple[str, float]]:
        terms = set(re.findall(r"\w+", text.casefold()))
        values = [(item["id"], sum(word in set(re.findall(r"\w+", item["text"].casefold())) for word in terms)) for (snap, kind, _), item in self.items.items() if snap == snapshot and kind == "block"]
        return sorted(((id_, float(score)) for id_, score in values if score and (allowed_sources is None or self.items[snapshot, "block", id_]["source_id"] in allowed_sources)), key=lambda pair: (-pair[1], pair[0]))[:limit]

    def exact_candidates(self, snapshot: str, text: str, after: str, limit: int) -> list[dict]:
        return [item for item in self.list_items(snapshot, "block", after=after, limit=len(self.items) + 1) if text.casefold() in item["text"].casefold()][:limit]

    def vector_search(self, snapshot: str, vector: list[float], limit: int) -> list[tuple[str, float]]:
        values = []
        for (snap, kind, id_), item in self.items.items():
            stored = item.get("embedding", [])
            if snap == snapshot and kind == "block" and stored and len(stored) == len(vector):
                denom = math.sqrt(sum(x*x for x in stored) * sum(x*x for x in vector))
                if denom:
                    values.append((id_, sum(x*y for x, y in zip(stored, vector)) / denom))
        return sorted(values, key=lambda pair: (-pair[1], pair[0]))[:limit]

    def prepare_indexes(self, job: IndexJob):
        pass

    def publish(self, publication: Publication, expected: str | None):
        with self.lock:
            if self.active.get(publication.corpus_id) != expected:
                raise ConflictError("Active publication changed")
            if self.get("job", publication.id)["state"] != "succeeded":
                raise ConflictError("Index job is not complete")
            self.put("publication", publication.id, publication.model_dump())
            self.active[publication.corpus_id] = publication.id

    def active_snapshot(self, corpus: str) -> str:
        if corpus not in self.active:
            raise MissingError("Corpus has no active publication")
        return self.active[corpus]


class Neo4jStore:
    """Isolated record and search projections for ontologyRag."""

    def __init__(self, connection):
        self.connection = connection

    def query(self, statement, params=None):
        return self.connection.execute_query(statement, params or {}, timeout_seconds=60)

    def initialize(self):
        for label in ("ORRecord", "ORItem", "ORCorpus", "ORKeyword"):
            self.query(f"CREATE CONSTRAINT {label.lower()}_key IF NOT EXISTS FOR (n:{label}) REQUIRE n.key IS UNIQUE")
        for name, properties in [("or_item_scope", "n.snapshot, n.kind, n.id"), ("or_item_owner", "n.snapshot, n.kind, n.owner"), ("or_item_subject", "n.snapshot, n.kind, n.subject"), ("or_item_object", "n.snapshot, n.kind, n.objectId")]:
            self.query(f"CREATE INDEX {name} IF NOT EXISTS FOR (n:ORItem) ON ({properties})")

    def put(self, kind: str, id_: str, data: dict):
        self.query("MERGE (n:ORRecord {key:$key}) ON CREATE SET n.kind=$kind, n.id=$id, n.payload=$payload, n.state=$state, n.epoch=0, n.lease=0", {"key": kind+":"+id_, "kind": kind, "id": id_, "payload": json.dumps(data, ensure_ascii=False), "state": data.get("state", "")})

    @staticmethod
    def _record(row):
        data = json.loads(row["payload"])
        if "state" in data:
            data.update(state=row["state"], epoch=row["epoch"], lease_until=row["lease"])
            if row["state"] in {"pending", "cancelled"}:
                data["error"] = None
        return data

    def get(self, kind: str, id_: str) -> dict:
        rows = self.query("MATCH (n:ORRecord {key:$key}) RETURN n.payload AS payload, n.state AS state, n.epoch AS epoch, n.lease AS lease", {"key": kind+":"+id_})
        if not rows:
            raise MissingError(f"Unknown {kind}: {id_}")
        return self._record(rows[0])

    def pending_jobs(self) -> list[str]:
        return [row["id"] for row in self.query("MATCH (n:ORRecord {kind:'job'}) WHERE n.state='pending' OR (n.state='running' AND n.lease < timestamp()/1000.0) RETURN n.id AS id ORDER BY id LIMIT 10")]

    def claim(self, id_: str, seconds: int = 300) -> IndexJob | None:
        rows = self.query("MATCH (n:ORRecord {key:$key}) SET n.mutex=coalesce(n.mutex,0)+1 WITH n WHERE n.state='pending' OR (n.state='running' AND n.lease < timestamp()/1000.0) SET n.state='running', n.epoch=n.epoch+1, n.lease=timestamp()/1000.0+$seconds RETURN n.payload AS payload, n.state AS state, n.epoch AS epoch, n.lease AS lease", {"key": "job:"+id_, "seconds": seconds})
        return IndexJob.model_validate(self._record(rows[0])) if rows else None

    @staticmethod
    def _guard_query():
        return "MATCH (j:ORRecord {key:$job}) SET j.mutex=coalesce(j.mutex,0)+1 WITH j WHERE j.state='running' AND j.epoch=$epoch AND j.lease >= timestamp()/1000.0 "

    def checkpoint(self, job: IndexJob, seconds: int = 300):
        rows = self.query(self._guard_query()+"SET j.payload=$payload, j.state=$state, j.lease=timestamp()/1000.0+$seconds RETURN j.lease AS lease", {"job": "job:"+job.id, "epoch": job.epoch, "payload": job.model_dump_json(), "state": job.state, "seconds": seconds})
        if not rows:
            raise ConflictError("Index job lease is no longer owned")
        job.lease_until = rows[0]["lease"]

    def renew(self, job: IndexJob, seconds: int = 300):
        rows = self.query(self._guard_query()+"SET j.lease=timestamp()/1000.0+$seconds RETURN j.lease AS lease", {"job": "job:"+job.id, "epoch": job.epoch, "seconds": seconds})
        if not rows:
            raise ConflictError("Index job lease is no longer owned")

    def transition(self, id_: str, state: str):
        allowed = ["failed", "cancelled"] if state == "pending" else ["pending", "running", "failed", "cancelled"]
        rows = self.query("MATCH (j:ORRecord {key:$key}) SET j.mutex=coalesce(j.mutex,0)+1 WITH j WHERE j.state IN $allowed SET j.state=$state, j.epoch=j.epoch+1 RETURN j.id AS id", {"key": "job:"+id_, "allowed": allowed, "state": state})
        if not rows:
            raise ConflictError("Job cannot transition to " + state)

    def write_items(self, job: IndexJob, kind: str, items: list[dict]):
        if not items:
            return
        previous = {item["id"]: item for item in self.list_items(job.id, kind, ids=[item["id"] for item in items], limit=len(items))}
        values = []
        for item in items:
            item = merge_item(previous.get(item["id"]), item)
            values.append({"key": job.id+":"+kind+":"+item["id"], "id": item["id"], "payload": json.dumps(item, ensure_ascii=False), "text": item.get("text", ""), "name": item.get("name", ""), "owner": item.get("owner_id"), "subject": item.get("subject"), "objectId": item.get("object", {}).get("value") if item.get("object", {}).get("kind") == "resource" else None, "embedding": item.get("embedding", [])})
            values[-1].update(release=item.get("release"), authority=item.get("authority"), sourceId=item.get("source_id"))
            values[-1]["keywords"] = [{"key": stable_id("keyword", job.id, word), "value": word} for word in sorted(set(re.findall(r"\w+", item.get("text", "").lower())))] if kind == "block" else []
        label = self._label(job.id) if kind == "block" else "ORGraphItem"
        rows = self.query(self._guard_query()+f"UNWIND $items AS item MERGE (n:ORItem {{key:item.key}}) SET n:{label}, n.id=item.id, n.snapshot=$snapshot, n.kind=$kind, n.payload=item.payload, n.text=item.text, n.name=item.name, n.owner=item.owner, n.subject=item.subject, n.objectId=item.objectId, n.embedding=item.embedding, n.release=item.release, n.authority=item.authority, n.sourceId=item.sourceId FOREACH (word IN item.keywords | MERGE (k:ORKeyword {{key:word.key}}) ON CREATE SET k.snapshot=$snapshot, k.value=word.value MERGE (k)-[:OCCURS_IN]->(n)) RETURN count(n) AS count", {"job": "job:"+job.id, "epoch": job.epoch, "snapshot": job.id, "kind": kind, "items": values})
        if not rows or rows[0]["count"] != len(values):
            raise ConflictError("Index job lease is no longer owned")

    def list_items(self, snapshot: str, kind: str, *, ids=None, owner=None, subject=None, object_id=None, after="", limit=1000) -> list[dict]:
        conditions = ["n.id > $after"]
        params = {"snapshot": snapshot, "kind": kind, "after": after, "limit": limit}
        for name, value in [("owner", owner), ("subject", subject), ("objectId", object_id)]:
            if value is not None:
                conditions.append(f"n.{name}=${name}")
                params[name] = value
        if ids is not None:
            conditions.append("n.id IN $ids")
            params["ids"] = list(ids)
        rows = self.query("MATCH (n:ORItem {snapshot:$snapshot, kind:$kind}) WHERE " + " AND ".join(conditions) + " RETURN n.payload AS payload ORDER BY n.id LIMIT $limit", params)
        return [json.loads(row["payload"]) for row in rows]

    def count(self, snapshot: str, kind: str) -> int:
        return self.query("MATCH (n:ORItem {snapshot:$snapshot, kind:$kind}) RETURN count(n) AS count", {"snapshot": snapshot, "kind": kind})[0]["count"]

    def find_resources(self, snapshot, question, names, release, limit=1001):
        rows = self.query("MATCH (n:ORItem {snapshot:$snapshot, kind:'resource'}) WHERE ($release IS NULL OR n.release=$release OR n.authority='ontology') AND (n.name IN $names OR (size(n.name)>2 AND toLower($question) CONTAINS toLower(n.name))) RETURN n.payload AS payload ORDER BY n.id LIMIT $limit", {"snapshot": snapshot, "question": question, "names": names, "release": release, "limit": limit})
        return [json.loads(row["payload"]) for row in rows]

    @staticmethod
    def _label(snapshot):
        return "ORS_" + stable_id("s", snapshot)[2:26]

    def prepare_indexes(self, job: IndexJob):
        label = self._label(job.id)
        name = label.lower()
        self.query(f"CREATE FULLTEXT INDEX {name}_text IF NOT EXISTS FOR (n:{label}) ON EACH [n.text] OPTIONS {{indexConfig: {{`fulltext.analyzer`: 'standard-no-stop-words', `fulltext.eventually_consistent`: false}}}}")
        self.query("CALL db.awaitIndex($name, 300)", {"name": name+"_text"})
        if job.embedding_dimensions:
            dimension = int(job.embedding_dimensions)
            self.query(f"CREATE VECTOR INDEX {name}_vector IF NOT EXISTS FOR (n:{label}) ON (n.embedding) OPTIONS {{indexConfig: {{`vector.dimensions`: {dimension}, `vector.similarity_function`: 'cosine'}}}}")
            self.query("CALL db.awaitIndex($name, 300)", {"name": name+"_vector"})

    def search(self, snapshot: str, text: str, limit: int, allowed_sources=None) -> list[tuple[str, float]]:
        words = re.findall(r"\w+", text, re.UNICODE)[:40]
        if not words:
            return []
        query = " OR ".join('"'+word+'"' for word in words)
        rows = self.query("CALL db.index.fulltext.queryNodes($index, $query) YIELD node, score WHERE $sources IS NULL OR node.sourceId IN $sources RETURN node.id AS id, score ORDER BY score DESC, id LIMIT $limit", {"index": self._label(snapshot).lower()+"_text", "query": query, "limit": limit, "sources": list(allowed_sources) if allowed_sources is not None else None})
        return [(row["id"], row["score"]) for row in rows]

    def exact_candidates(self, snapshot: str, text: str, after: str, limit: int) -> list[dict]:
        if re.fullmatch(r"\w+", text):
            rows = self.query("MATCH (k:ORKeyword {key:$key})-[:OCCURS_IN]->(n:ORItem) WHERE n.id > $after RETURN n.payload AS payload ORDER BY n.id LIMIT $limit", {"key": stable_id("keyword", snapshot, text.lower()), "after": after, "limit": limit})
            return [json.loads(row["payload"]) for row in rows]
        rows = self.query("MATCH (n:ORItem {snapshot:$snapshot, kind:'block'}) WHERE n.id > $after AND toLower(n.text) CONTAINS toLower($text) RETURN n.payload AS payload ORDER BY n.id LIMIT $limit", {"snapshot": snapshot, "text": text, "after": after, "limit": limit})
        return [json.loads(row["payload"]) for row in rows]

    def vector_search(self, snapshot: str, vector: list[float], limit: int) -> list[tuple[str, float]]:
        rows = self.query("CALL db.index.vector.queryNodes($index, $limit, $vector) YIELD node, score RETURN node.id AS id, score", {"index": self._label(snapshot).lower()+"_vector", "limit": limit, "vector": vector})
        return [(row["id"], row["score"]) for row in rows]

    def publish(self, publication: Publication, expected: str | None):
        rows = self.query("MATCH (j:ORRecord {key:$job, state:'succeeded'}) MERGE (c:ORCorpus {key:$corpus}) SET c.mutex=coalesce(c.mutex,0)+1 WITH c WHERE (c.active IS NULL AND $expected IS NULL) OR c.active=$expected MERGE (p:ORRecord {key:$key}) ON CREATE SET p.id=$snapshot, p.kind='publication', p.payload=$payload SET c.active=$snapshot RETURN c.active AS id", {"job": "job:"+publication.id, "corpus": publication.corpus_id, "expected": expected, "key": "publication:"+publication.id, "snapshot": publication.id, "payload": publication.model_dump_json()})
        if not rows:
            raise ConflictError("Publication changed or index job is incomplete")

    def active_snapshot(self, corpus: str) -> str:
        rows = self.query("MATCH (c:ORCorpus {key:$corpus}) WHERE c.active IS NOT NULL RETURN c.active AS id", {"corpus": corpus})
        if not rows:
            raise MissingError("Corpus has no active publication")
        return rows[0]["id"]
