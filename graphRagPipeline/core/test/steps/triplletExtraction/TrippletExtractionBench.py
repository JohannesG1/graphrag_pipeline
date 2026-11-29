from pathlib import Path
import time
import dspy

from llm import get_llm_provider
from objects import TextChunk
from steps.chunking import Chunker
from steps.tripletExtraction.LlmTrippletExtraction import SingleStepExtractEntitiesAndRelations
from steps.tripletExtraction.SingleStepExtract import SingleStepExtractor
from EntityRelationExtraction import EntityRelationService, getEntityRelationServiceWithExtractor
from steps.tripletExtraction.TrippletExtraction import ExtractTripletsSingleStep, MultiStepExtractor, \
    ExtractTripletsSingleStepLLM
from steps.tripletExtraction.namedEntityRecognition.SpaceyExtractor import SPACEY_LARGE, SpaceyEntityExtractor
from steps.tripletExtraction.namedEntityRecognition.extraction import NerEntityLlmExtractorWithDescription
from steps.tripletExtraction.relationExtraction.relationsExtractor import RelationExtractor
from datasets import load_dataset
import re
# Load the dataset# Replace your current load_dataset line with this:
ds = load_dataset("Babelscape/rebel-dataset", trust_remote_code=True)


def run_benchmark(name: str, extractor, dataset_subset, verbose = False) -> None:
    """
    Evaluates a given extractor pipeline against a subset of the dataset.
    Calculates execution time, entities found, relations mapped, and gold entities detected.
    """
    print(f"{'=' * 50}")
    print(f"🚀 Starting Benchmark: {name}")
    print(f"{'=' * 50}")

    start_time = time.time()

    # Tracking metrics
    total_entities_extracted = 0
    total_relations_extracted = 0
    total_gold_entities = 0
    total_detected_gold_entities = 0
    failed_documents = 0

    for i, row in enumerate(dataset_subset):
        try:
            inputString = row['context']
            gold_triplets = extract_triplet_parts(row['triplets'])
            if verbose:
                print("*" * 40)

            # 1. Track Gold Entities
            gold_entities = set()
            for gold in gold_triplets:
                gold_entities.add(gold['subject'])
                gold_entities.add(gold['object'])
                if verbose:
                    print(f"GOLD: subject {gold['subject']}; predicate {gold['relation']}; object {gold['object']}")

            total_gold_entities += len(gold_entities)

            # 2. Extract Relations
            foundRelations, entities = extractor.extract(TextChunk(text=inputString, document="", chunkNr=1, embedding=None))

            # 3. Track Extracted Entities
            extracted_entities = set()
            if len(foundRelations) != 0:
                total_relations_extracted += len(foundRelations)

                for rel in foundRelations:
                    extracted_entities.add(rel.subject)
                    extracted_entities.add(rel.object)
                    if verbose:
                        print(f"EXTRACTED: subject: {rel.subject}; predicate {rel.predicate}; object {rel.object}")

                total_entities_extracted += len(extracted_entities)
            else:
                failed_documents += 1

            # 4. Calculate Detected Gold Entities (Intersection)
            # This checks how many items in the gold_entities set also exist in the extracted_entities set
            detected_gold = gold_entities.intersection(extracted_entities)
            total_detected_gold_entities += len(detected_gold)

        except Exception as e:
            if verbose:
                print(f"⚠️ Error processing document {row['id']}: {e}")
            failed_documents += 1

    end_time = time.time()
    duration = end_time - start_time
    successful_docs = len(dataset_subset) - failed_documents

    # Calculate Recall metric safely
    entity_recall = (total_detected_gold_entities / total_gold_entities * 100) if total_gold_entities > 0 else 0

    print(f"\n📊 Results for {name}:")
    print(f"  - Total Time:             {duration:.2f} seconds")
    print(f"  - Time / Document:        {(duration / successful_docs if successful_docs else 0):.2f} seconds")
    print(f"  - Total Gold Entities:    {total_gold_entities}")
    print(f"  - Extracted Entities:     {total_entities_extracted}")

    print(f"  - Detected Gold Entities: {total_detected_gold_entities} ({entity_recall:.1f}% Recall)")
    print(f"  - Relations Extracted:    {total_relations_extracted}")
    print(f"  - Failed Extractions:     {failed_documents}")
    print("\n")

def main() -> None:
    # 1. Initialize all Extractors

    twoStepExtractor = MultiStepExtractor(
        entityExtractor=SpaceyEntityExtractor(model=SPACEY_LARGE),
        relationExtractor=RelationExtractor()
    )

    twoStepExtractorDoubleLLM = MultiStepExtractor(
        entityExtractor=NerEntityLlmExtractorWithDescription(),
        relationExtractor=RelationExtractor()
    )

    singleStep = ExtractTripletsSingleStep(
        extractor=SingleStepExtractor()
    )

    llmSingleStep = ExtractTripletsSingleStepLLM(
        extractor=SingleStepExtractEntitiesAndRelations()
    )

    NUM_SAMPLES = 5
    benchmark_subset = ds['train'].select(range(NUM_SAMPLES))
    print(f"Loaded {NUM_SAMPLES} samples from Babelscape/rebel-dataset for benchmarking.\n")

    run_benchmark(
        name="Single Step extractor",
        extractor=llmSingleStep,
        dataset_subset=benchmark_subset,
        verbose=True
    )

    run_benchmark(
        verbose=True,
        name="Two Step (SpaCy NER + LLM Relation)",
        extractor=twoStepExtractor,
        dataset_subset=benchmark_subset
    )

    run_benchmark(
        name="Single Step extractor",
        extractor=singleStep,
        dataset_subset=benchmark_subset
    )


    run_benchmark(
        verbose=True,
        name="Two Step (LLM NER + LLM Relation)",
        extractor=twoStepExtractorDoubleLLM,
        dataset_subset=benchmark_subset
    )


def extract_triplet_parts(raw_text):
    """
    Extracts all triplets from a REBEL dataset string, handling chained relations.
    """
    triplets = []

    # Split by <triplet> to get blocks for each unique subject
    blocks = raw_text.split("<triplet>")

    for block in blocks:
        block = block.strip()
        if not block or "<subj>" not in block:
            continue

        # The text before the first <subj> is our main subject
        subject_part, rest = block.split("<subj>", 1)
        current_subject = subject_part.strip()

        # The rest of the string contains one or more "object <obj> relation" pairs
        # separated by <subj> tags.
        pairs = rest.split("<subj>")

        for pair in pairs:
            if "<obj>" in pair:
                obj_part, rel_part = pair.split("<obj>", 1)
                triplets.append({
                    "subject": current_subject,
                    "object": obj_part.strip(),
                    "relation": rel_part.strip()
                })

    return triplets

if __name__ == "__main__":
    t = '<triplet> Manuel A. Roxas <subj> Philippine president <obj> position held'
    print(extract_triplet_parts(t))

    dspy.configure(lm=get_llm_provider().create_dspy_lm())
    main()
