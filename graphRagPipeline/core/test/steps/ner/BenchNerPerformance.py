from typing import List
import re
from datasets import load_dataset
from nltk.tokenize.treebank import TreebankWordDetokenizer
import time
import tracemalloc
from steps.tripletExtraction.namedEntityRecognition.BertNerExtractor import BertEntityExtractor, BERT_BASE_NER, BERT_LARGE_NER, \
    distilbert_NER
from steps.tripletExtraction.namedEntityRecognition.GlinerExtractor import GlinerEntityExtractor, GLINER_LARGE, GLINER_MEDIUM, \
    GLINER_XLARGE
from steps.tripletExtraction.namedEntityRecognition.SpaceyExtractor import SpaceyEntityExtractor, SPACEY_SMALL, SPACEY_MED, SPACEY_LARGE, \
    SPACEY_OTHER
import dspy

from llm import get_llm_provider
from steps.tripletExtraction.namedEntityRecognition import NerEntityLlmExtractor


def get_true_entities(tokens, tag_ids, detok) -> List[str]:
    entities: List[str] = []
    current: List[str] = []

    for token, tag_id in zip(tokens, tag_ids):
        if tag_id == 0:  # O
            if current:
                entities.append(detok.detokenize(current))
                current = []
        elif tag_id in {1, 3, 5, 7}:
            if current:
                entities.append(detok.detokenize(current))
            current = [token]
        else:
            current.append(token)

    if current:
        entities.append(detok.detokenize(current))

    return entities


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r'^(the|a|an)\s+', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    text = " ".join(text.split())
    return text

class Bench :
    def __init__(self):
        self.ds = load_dataset("Babelscape/wikineural", split="test_en")
        self.detok = TreebankWordDetokenizer()

    def bench(self, extractor, amount: int = 0):
        if amount > 0:
            usedDs = self.ds.select(range(amount))
        else:
            usedDs = self.ds
        tp = 0
        fp = 0
        fn = 0
        num_inferences = len(usedDs)
        print(f"Starting benchmark on {num_inferences} items...")
        start_time = time.perf_counter()
        tracemalloc.start()
        for row in usedDs:
            sentence = self.detok.detokenize(row["tokens"])
            gold_entities = get_true_entities(row["tokens"], row["ner_tags"], self.detok)
            predicted_entities = extractor.extract(sentence)
            gold_set = {normalize_text(entity) for entity in gold_entities}
            pred_set = {normalize_text(entity.name) for entity in predicted_entities}
            tp += len(gold_set & pred_set)
            fp += len(pred_set - gold_set)
            fn += len(gold_set - pred_set)
        end_time = time.perf_counter()
        total_time = end_time - start_time
        avg_time_per_inference = total_time / num_inferences if num_inferences > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        print("Metrics:")
        print(f"TP: {tp}")
        print(f"FP: {fp}")
        print(f"FN: {fn}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1: {f1:.4f}")
        print("Performance:")
        print(f"Total Time: {total_time:.4f} seconds")
        print(f"Avg Time per Inference: {avg_time_per_inference:.4f} seconds")
        print(f"Current memory usage: {current / 10 ** 6:.4f} MB")
        print(f"Peak memory usage during extraction: {peak / 10 ** 6:.4f} MB")
        print("#" * 30)

if __name__ == "__main__":
    dspy.configure(lm=get_llm_provider().create_dspy_lm())
    amount = 100
    glinerLarge = GlinerEntityExtractor(GLINER_LARGE)
    glinerMedium = GlinerEntityExtractor(GLINER_MEDIUM)
    glinerxlarge = GlinerEntityExtractor(GLINER_XLARGE)
    spaceysmall = SpaceyEntityExtractor(model=SPACEY_SMALL)
    spaceyMed =   SpaceyEntityExtractor(model=SPACEY_MED)
    spaceyLarge = SpaceyEntityExtractor(model=SPACEY_LARGE)
    spaceyOther = SpaceyEntityExtractor(model=SPACEY_OTHER)
    llmExtractor = NerEntityLlmExtractor()
    bertExtractor = BertEntityExtractor(BERT_BASE_NER)
    bertExtractorLarge = BertEntityExtractor(BERT_LARGE_NER)
    bertExtractorDistilled = BertEntityExtractor(distilbert_NER)

    bench = Bench()
    print("LLM gpt oss 120b")
    bench.bench(extractor=llmExtractor, amount=amount)
    print("Gliner Medium")
    bench.bench(extractor=glinerMedium, amount=amount)
    print("Gliner Large")
    bench.bench(extractor=glinerLarge, amount=amount)
    print("Gliner X-Large")
    bench.bench(extractor=glinerxlarge, amount=amount)
    print("Bert Base")
    bench.bench(extractor=bertExtractor, amount=amount)
    print("Bert Large")
    bench.bench(extractor=bertExtractorLarge, amount=amount)
    print("Bert Distilled")
    bench.bench(extractor=bertExtractorDistilled, amount=amount)
    print("spacey small")
    bench.bench(extractor=spaceysmall, amount=amount)
    print("spacey med")
    bench.bench(extractor=spaceyMed, amount=amount)
    print("spacey large")
    bench.bench(extractor=spaceyLarge, amount=amount)
    print("spacey other")
    bench.bench(extractor=spaceyOther, amount=amount)

