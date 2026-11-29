"""Shared metric computation and result I/O for the WikiNER NER benchmarks."""
import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from nerBenchmark.wikiNerLoader import WikiNerExample, loadWikiNerSubset

RESULTS_DIR = Path(__file__).parent / "results"

_COARSE_TYPES = {"PER", "ORG", "LOC", "MISC"}


def normalizeText(text: str) -> str:
    text = text.lower()
    text = re.sub(r"^(the|a|an)\s+", "", text)
    text = re.sub(r"[^\w\s]", "", text)
    return " ".join(text.split())


def benchmarkExtractor(
        name: str,
        extractor,
        examples: List[WikiNerExample],
        collectPredictions: bool = False,
) -> Dict:
    tp = fp = fn = 0
    typeMatches = 0
    typeComparable = 0  # only true positives where the extractor's scheme is directly comparable to PER/ORG/LOC/MISC
    predictions: Optional[List[Dict]] = [] if collectPredictions else None
    startTime = time.perf_counter()
    for example in examples:
        goldByKey = {normalizeText(e.text): e.entityType for e in example.goldEntities if normalizeText(e.text)}
        predicted = extractor.extract(example.sentence)
        predByKey = {normalizeText(p.name): p.entityType for p in predicted if normalizeText(p.name)}
        goldKeys = set(goldByKey)
        predKeys = set(predByKey)
        tp += len(goldKeys & predKeys)
        fp += len(predKeys - goldKeys)
        fn += len(goldKeys - predKeys)
        for key in goldKeys & predKeys:
            if predByKey[key] in _COARSE_TYPES:
                typeComparable += 1
                if predByKey[key] == goldByKey[key]:
                    typeMatches += 1
        if predictions is not None:
            predictions.append({
                "sentence": example.sentence,
                "gold": [{"text": e.text, "type": e.entityType} for e in example.goldEntities],
                "predicted": [{"name": p.name, "type": p.entityType, "description": p.description} for p in predicted],
            })
    elapsed = time.perf_counter() - startTime
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    typeAccuracy = typeMatches / typeComparable if typeComparable else None
    result = {
        "extractor": name,
        "examples": len(examples),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "typeAccuracyOnMatchedMentions": typeAccuracy,
        "secondsTotal": elapsed,
        "secondsPerExample": elapsed / len(examples) if examples else 0.0,
    }
    if predictions is not None:
        result["predictions"] = predictions
    return result


def runBenchmark(
        extractors: Dict[str, object],
        amount: int,
        split: str,
        collectPredictions: bool = False,
) -> List[Dict]:
    examples = loadWikiNerSubset(amount=amount, split=split)
    print(f"Loaded {len(examples)} WikiNER examples (split={split})")
    results = []
    for name, extractor in extractors.items():
        print(f"Benchmarking {name} ...")
        result = benchmarkExtractor(name, extractor, examples, collectPredictions=collectPredictions)
        print(f"  precision={result['precision']:.4f} recall={result['recall']:.4f} f1={result['f1']:.4f}")
        results.append(result)
    return results


def writeResults(results: List[Dict], amount: int, split: str, prefix: str = "wikiner_ner") -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    filePath = RESULTS_DIR / f"results_{prefix}_{split}_n{amount}_{timestamp}.json"
    filePath.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return filePath
