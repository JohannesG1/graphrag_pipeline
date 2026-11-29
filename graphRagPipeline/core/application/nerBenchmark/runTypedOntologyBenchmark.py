"""Benchmarks the ontology-constrained typed extractors (single-step and two-step)
against a subset of the English WikiNER dataset.

Both `OntologyGraphCreator` and `TwoStepOntologyGraphCreator` call an LLM per
sentence (with gleaning/repair on top) and are therefore far slower and costlier
than the local NER models in `runWikiNerBenchmark.py`. Keep --amount small (a few
dozen) for a first pass. Requires the usual core LLM_* environment variables
(see application/README.md) to be set before running.

WikiNER's gold labels only distinguish PER/ORG/LOC/MISC, so the Heavy Ontology's
56 fine-grained classes are collapsed to that scheme via their class lineage
(see `typedOntologyAdapter.toCoarseType`) purely for scoring against this gold
standard - it does not reflect the ontology's actual type granularity. Run with
--dump-predictions to also write each extractor's raw entity + fine-grained
ontology_types per sentence, for manual inspection of the fine typing itself.

Run from `application/`:
    python nerBenchmark/runTypedOntologyBenchmark.py --amount 30 --split test
"""
import argparse

from Indexing_onthologie.extraction import OntologyGraphCreator
from Indexing_onthologie.ontology_refined import HEAVY_REFINED_ONTOLOGY
from indexingTyped.twoStepTypedIndexing import TwoStepOntologyGraphCreator
from lightRag.llm import create_light_rag_chat_client
from nerBenchmark.metrics import runBenchmark, writeResults
from nerBenchmark.typedOntologyAdapter import TypedOntologyExtractorAdapter




if __name__ == "__main__":

    client = create_light_rag_chat_client()
    ontology = HEAVY_REFINED_ONTOLOGY

    # Both variants are compared paired, matching how they are run elsewhere in the project.
    extractors = {
        "ontology-single-step": TypedOntologyExtractorAdapter(
            OntologyGraphCreator(client, ontology=ontology), ontology
        ),
        "ontology-two-step-cot": TypedOntologyExtractorAdapter(
            TwoStepOntologyGraphCreator(client, ontology=ontology, use_chain_of_thought=True), ontology
        ),
        "ontology-two-step": TypedOntologyExtractorAdapter(
            TwoStepOntologyGraphCreator(client, ontology=ontology, use_chain_of_thought=False), ontology
        ),
    }
    amount = 100
    split= "test"
    benchmarkResults = runBenchmark(
        extractors=extractors,
        amount=amount,
        split="test",
        collectPredictions=True,
    )
    outputPath = writeResults(benchmarkResults, amount=amount, split=split, prefix="wikiner_typed_ontology")
    print(f"Results written to {outputPath}")
