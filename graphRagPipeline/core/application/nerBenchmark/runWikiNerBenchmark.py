"""Benchmarks core NER extractors against a subset of the English WikiNER dataset.

Run from `application/` (same convention as `test/steps/ner/BenchNerPerformance.py`),
e.g.:
    python nerBenchmark/runWikiNerBenchmark.py --amount 200 --split test
Edit the `extractors` dict in `__main__` to choose which core classes to compare;
each is wrapped in `WikiNerCoarseAdapter`, which maps its native `entityType`
(objects.EntityType) down to WikiNER's PER/ORG/LOC/MISC gold scheme.
For the ontology-constrained typed extractors, use `runTypedOntologyBenchmark.py`
instead - they need an LLM client and a different (class-lineage) coarse mapping.
"""
import argparse

from nerBenchmark.metrics import runBenchmark, writeResults
from nerBenchmark.wikiNerTypeMapping import WikiNerCoarseAdapter
from steps.tripletExtraction.namedEntityRecognition.BertNerExtractor import (
    BERT_BASE_NER,
    BERT_LARGE_NER,
    BertEntityExtractor,
    distilbert_NER,
)
from steps.tripletExtraction.namedEntityRecognition.GlinerExtractor import (
    GLINER_LARGE,
    GLINER_MEDIUM,
    GLINER_XLARGE,
    GlinerEntityExtractor,
)
from steps.tripletExtraction.namedEntityRecognition.SpaceyExtractor import (
    SPACEY_LARGE,
    SPACEY_MED,
    SPACEY_OTHER,
    SPACEY_SMALL,
    SpaceyEntityExtractor,
)


def parseArgs() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark core NER extractors against a WikiNER subset.")
    parser.add_argument("--amount", type=int, default=200, help="Number of WikiNER sentences to load (x); <= 0 loads the full split")
    parser.add_argument("--split", type=str, default="test", choices=["train", "test"])
    return parser.parse_args()


if __name__ == "__main__":
    args = parseArgs()

    # Pick any core extractor classes/model variants to compare here.
    extractors = {
        "bert-base": WikiNerCoarseAdapter(BertEntityExtractor(BERT_BASE_NER)),
        "gliner-medium": WikiNerCoarseAdapter(GlinerEntityExtractor(GLINER_MEDIUM)),
        "spacy-md": WikiNerCoarseAdapter(SpaceyEntityExtractor(SPACEY_MED)),
    }

    benchmarkResults = runBenchmark(extractors=extractors, amount=args.amount, split=args.split)
    outputPath = writeResults(benchmarkResults, amount=args.amount, split=args.split, prefix="wikiner_ner")
    print(f"Results written to {outputPath}")
