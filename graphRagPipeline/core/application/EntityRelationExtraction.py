from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List
from objects import Entity, TextChunk, FoundEntitiesAndRelationsInChunk
from steps.tripletExtraction.TrippletExtraction import TripletExtraction, MultiStepExtractor
import time

from steps.tripletExtraction.namedEntityRecognition.extraction import NerEntityLlmExtractorWithDescription
from steps.tripletExtraction.relationExtraction.relationsExtractor import RelationExtractor


class EntityRelationService:

    def __init__(self, extractor: TripletExtraction):
        self.extractor = extractor

    def extractTripplets(self, chunks: List[TextChunk]) -> List[
        FoundEntitiesAndRelationsInChunk]:
        foundEntitiesAndRelationsInChunks = self._getEntitiesAndRelationsForChunk(chunks=chunks)
        return foundEntitiesAndRelationsInChunks

    def extractTrippletsForChunk(self, chunk: TextChunk) -> FoundEntitiesAndRelationsInChunk:
        foundEntitiesAndRelationsInChunks = self._getEntitiesAndRelationsForChunk(chunks=[chunk])
        if len(foundEntitiesAndRelationsInChunks) == 0:
            return FoundEntitiesAndRelationsInChunk(entities=[], textChunk=chunk, relations=[])
        return foundEntitiesAndRelationsInChunks[0]

    def _handle(self, chunk: TextChunk) -> FoundEntitiesAndRelationsInChunk:
        try:
            relations, textEntities = self.extractor.extract(chunk)
            result = FoundEntitiesAndRelationsInChunk(entities=textEntities, relations=relations, textChunk=chunk)
            return result
        except Exception as e:
            print(e)
            return FoundEntitiesAndRelationsInChunk(entities=[], relations=[], textChunk=chunk)

    def _getEntitiesAndRelationsForChunk(self, chunks: List[TextChunk]) -> List[FoundEntitiesAndRelationsInChunk]:
        results = []
        total = len(chunks)
        print(f"started handling {len(chunks)} chunks")
        start_time = time.perf_counter()

        with ThreadPoolExecutor(max_workers=30) as executor:
            future_to_chunk = {
                executor.submit(self._handle, chunk) for chunk in chunks
            }
            for i, future in enumerate(as_completed(future_to_chunk), start=1):
                results.append(future.result())
                print(f"\rProcessed {i}/{total} chunks ({(i / total) * 100:.1f}%)", end="", flush=True)

        end_time = time.perf_counter()
        total_time = end_time - start_time
        print(f"Total time: {total_time:.4f} seconds")
        return results


def getEntityRelationServiceWithExtractor(extractor: TripletExtraction) -> EntityRelationService:
    return EntityRelationService(extractor=extractor)


def get_EntityRelationService() -> EntityRelationService:
    extract = MultiStepExtractor(entityExtractor=NerEntityLlmExtractorWithDescription(), relationExtractor=RelationExtractor())
    # extract = ExtractTripletsSingleStepLLM(extractor=SingleStepExtractEntitiesAndRelations(description=True))
    return EntityRelationService(extractor=extract)
