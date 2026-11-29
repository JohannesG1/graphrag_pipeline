from pathlib import Path
import dspy
import tracemalloc
from memory_profiler import memory_usage
import time

from llm import get_llm_provider
from steps.tripletExtraction.namedEntityRecognition.BertNerExtractor import BertEntityExtractor, BERT_BASE_NER, BERT_LARGE_NER, \
    distilbert_NER
from steps.tripletExtraction.namedEntityRecognition.SpaceyExtractor import SpaceyEntityExtractor, SPACEY_SMALL, SPACEY_MED, SPACEY_LARGE, \
    SPACEY_OTHER
from steps.tripletExtraction.namedEntityRecognition.GlinerExtractor import GlinerEntityExtractor, GLINER_LARGE, GLINER_MEDIUM, \
    GLINER_XLARGE


def load_markdown_files(data_directory: Path) -> list[str]:
    """Reads all .md files in the given directory and returns a list of their contents."""
    texts = []
    if not data_directory.exists():
        print(f"Error: Directory {data_directory} not found.")
        return texts

    for file_path in data_directory.glob("*.md"):
        with open(file_path, "r", encoding="utf-8") as f:
            texts.append(f.read())

    return texts


class BenchMdFilesSpeed:

    def __init__(self, data_directory: Path):
        self.texts = load_markdown_files(data_directory)
        self.num_files = len(self.texts)

    def bench(self, model: str, nrOfFiles: int, extractor):
        tracemalloc.start()
        baseline_mem = memory_usage(-1, interval=0.1, timeout=0.1)[0]
        print(f"Testing {model}...")
        totalEntities = 0
        start_time = time.perf_counter()
        print(f"--> {model} Results:")

        for i, text in enumerate(self.texts):

            peak_mem_mb, entities = memory_usage(
                (extractor.extract, (text,)),
                interval=0.005,
                max_usage=True,
                retval=True
            )
            actual_extraction_memory = peak_mem_mb - baseline_mem
            print(f"--> TRUE EXTRACTION COST (Delta): {actual_extraction_memory:.2f} MB")
            totalEntities += len(entities)
            print(f"  Processed {i + 1}/{nrOfFiles} files...")
            if nrOfFiles == i + 1:
                break
        end_time = time.perf_counter()
        total_time = end_time - start_time
        avg_time = total_time / nrOfFiles
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        print(f"    Total time: {total_time:.4f} seconds")
        print(f"    Avg per file: {avg_time:.4f} seconds")
        print(f"    Total Entities {totalEntities} found")
        print(f"Current memory usage: {current / 10 ** 6:.4f} MB")
        print(f"Peak memory usage during extraction: {peak / 10 ** 6:.4f} MB")
        print(f"Extraction Time: {end_time - start_time:.4f} seconds")
        print("#"*40)


def main() -> None:
    current_dir = Path(__file__).parent
    data_dir = current_dir / "data"
    bench = BenchMdFilesSpeed(data_directory=data_dir)

    extractors = {
        "spacey small": SpaceyEntityExtractor(model=SPACEY_SMALL),
        "spacey med": SpaceyEntityExtractor(model=SPACEY_MED),
        "spacey large": SpaceyEntityExtractor(model=SPACEY_LARGE),
        "spacey other":SpaceyEntityExtractor(model=SPACEY_OTHER),
        "SpaCy": SpaceyEntityExtractor(model=SPACEY_SMALL),
        "BERT_BASE": BertEntityExtractor(BERT_BASE_NER),
        "BERT_LARGE": BertEntityExtractor(BERT_LARGE_NER),
        "BERT_DESTIL": BertEntityExtractor(distilbert_NER),
        "GLiNER_LARGE": GlinerEntityExtractor(GLINER_LARGE), #max 384
        "GLiNER_MEDIUM": GlinerEntityExtractor(GLINER_MEDIUM),
        "GLINER_XLARGE": GlinerEntityExtractor(GLINER_XLARGE), # max 1024
    }
    for name, extractor in extractors.items():

        bench.bench(extractor=extractor, model=name, nrOfFiles=1)

if __name__ == "__main__":
    dspy.configure(lm=get_llm_provider().create_dspy_lm())
    main()
