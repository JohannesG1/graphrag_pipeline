from pathlib import Path
import time
import dspy
from llm import get_llm_provider
from objects import Document
from steps.chunking import Chunker
from steps.tripletExtraction.LlmTrippletExtraction import SingleStepExtractEntitiesAndRelations
from steps.tripletExtraction.SingleStepExtract import SingleStepExtractor
from EntityRelationExtraction import EntityRelationService, getEntityRelationServiceWithExtractor
from steps.tripletExtraction.TrippletExtraction import ExtractTripletsSingleStep, MultiStepExtractor, \
    ExtractTripletsSingleStepLLM
from steps.tripletExtraction.namedEntityRecognition.SpaceyExtractor import SPACEY_LARGE, SpaceyEntityExtractor
from steps.tripletExtraction.namedEntityRecognition.extraction import NerEntityLlmExtractorWithDescription
from steps.tripletExtraction.relationExtraction.relationsExtractor import RelationExtractor


def load_markdown_files(data_directory: Path, files: int = 1) -> list[str]:
    """Reads all .md files in the given directory and returns a list of their contents."""
    texts = []
    loaded = 0
    if not data_directory.exists():
        print(f"Error: Directory {data_directory} not found.")
        return texts
    # for file_path in data_directory.glob("*.txt"):
    #     with open(file_path, "r", encoding="utf-8") as f:
    #         print(file_path)
    #         texts.append(f.read())
    #         loaded += 1
    #         if files == loaded:
    #             break
    for file_path in data_directory.glob("*.md"):
        with open(file_path, "r", encoding="utf-8") as f:
            print(file_path)
            texts.append(f.read())
            loaded += 1
            if files == loaded:
                break
    return texts


def bench (chunker, files, extractor):
    svc = getEntityRelationServiceWithExtractor(extractor=extractor)
    for file in files:
        start_time = time.perf_counter()
        chunks = chunker.chunkTextAndCreateEmbedding(text=file, documentName="aaaa")
        graph = svc.extractTripplets(chunks=chunks, document=Document(text=file, name="aaa"))
        totalRelation = 0
        for entity in graph.entities:
            totalRelation += len(entity.relations)
        print(len(graph.entities), totalRelation)
        # print(graph.entities)
        end_time = time.perf_counter()
        total_time = end_time - start_time
        print(f"    Total time: {total_time:.4f} seconds")
        print("#"*40)

def main() -> None:
    extractor = SingleStepExtractor()
    llmSingle = SingleStepExtractEntitiesAndRelations()

    llmSingleWithDesc = SingleStepExtractEntitiesAndRelations(description=True)

    llmSingleStep = ExtractTripletsSingleStepLLM(extractor=llmSingle)


    llmSingleStepWithDesc = ExtractTripletsSingleStepLLM(extractor=llmSingleWithDesc)


    singleStep = ExtractTripletsSingleStep(extractor=extractor)

    twoStepExtractor = MultiStepExtractor(entityExtractor=SpaceyEntityExtractor(model=SPACEY_LARGE), relationExtractor=RelationExtractor())

    twoStepExtractorDoubleLLM = MultiStepExtractor(entityExtractor=NerEntityLlmExtractorWithDescription(),
                                                   relationExtractor=RelationExtractor())

    current_dir = Path(__file__).parent
    data_dir = current_dir / "data"
    chunker = Chunker(embeddingsService=None, size=400)
    files = load_markdown_files(data_directory=data_dir, files=1)

    print("single step with llm WITH Description")
    bench(chunker, files, llmSingleStepWithDesc)

    print("single step with llm")
    bench(chunker, files, llmSingleStep)

    print("two steps, spacey, llm")
    bench(chunker, files, twoStepExtractor)

    print("single step special model")
    bench(chunker, files, singleStep)

    print("two steps, llm, llm")
    bench(chunker, files, twoStepExtractorDoubleLLM)

if __name__ == "__main__":
    dspy.configure(lm=get_llm_provider().create_dspy_lm())
    main()
